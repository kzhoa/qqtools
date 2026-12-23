"""Private notification policy, credentials, and resolution store.

Owns ``LOCAL:70 NOTIFICATION_POLICY`` at ``<runtime_root>/notifications/policy.lock``.
Pure ``storage/`` + ``kernel/`` with zero ``machine/``, ``project/``, ``projections/``,
``agent/``, or ``app/cli/`` imports.
"""

from __future__ import annotations

import math
import os
import re
import secrets
import stat
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ...kernel import ConflictError, format_utc_seconds, is_valid_utc_timestamp
from ...storage import (
    AlreadyExistsError,
    DurableStore,
    InvalidFileTypeError,
    LockHierarchy,
    LockKey,
    RecordSizeError,
    StrictJsonError,
    ensure_lock_file,
    open_directory_nofollow,
    require_mapping_exact_keys,
)

POLICY_SCHEMA_VERSION = 1
CREDENTIAL_SCHEMA_VERSION = 1
RETENTION_SCHEMA_VERSION = 1
RETENTION_FILENAME = "retention.json"
MAX_RETENTION_BYTES = 4_194_304
_MIN_TIMEOUT_SECONDS, _MAX_TIMEOUT_SECONDS = 0.5, 30.0
_MAX_POLICY_BYTES, _MAX_CREDENTIAL_BYTES = 65_536, 65_536
_WEBHOOK_PATH_PREFIX = "/open-apis/bot/v2/hook/"
_CREDENTIAL_ID_RE = re.compile(r"[a-f0-9]{32}", re.ASCII)
_PROJECT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", re.ASCII)
_ENV_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*", re.ASCII)
_POLICY_FIELDS = frozenset({"schema_version", "revision", "override"})
_CREDENTIAL_FIELDS = frozenset({"schema_version", "credential_id", "created_at", "webhook"})
_RETENTION_FIELDS = frozenset({"schema_version", "last_cleanup_at", "cursor", "credentials"})
_RETENTION_ENTRY_FIELDS = frozenset({"ever_referenced", "unreferenced_since"})
_OVERRIDE_FIELDS = frozenset({"enabled", "timeout_seconds", "destination", "events", "include_failure_tail"})
_VALID_EVENT_SCOPES = frozenset({"all", "failed", "group"})
_DEST_COMMON = frozenset({"provider", "source", "signing"})
_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "destination": None,
    "timeout_seconds": 5,
    "events": "all",
    "include_failure_tail": False,
}
_DEFAULT_STORE = DurableStore()
_DEFAULT_LOCKS = LockHierarchy()


class LocalNotificationPolicyLockRank(IntEnum):
    """Local lock rank owned exclusively by ``app/notifications/store.py``."""

    NOTIFICATION_POLICY = 70


class NotificationPolicyBusyError(RuntimeError):
    """A nonblocking private policy transaction could not acquire ``policy.lock``."""


class NotificationResolutionError(ValueError):
    """Notification delivery configuration or credentials are unavailable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def normalize_runtime_root(runtime_root: Path) -> Path:
    if not isinstance(runtime_root, Path):
        raise ValueError("runtime_root must be a pathlib.Path.")
    expanded = runtime_root.expanduser()
    if "\x00" in os.fspath(expanded):
        raise ValueError("runtime_root is invalid.")
    return Path(os.path.abspath(expanded))


def _validate_runtime_root(root: Path, *, missing_ok: bool) -> bool:
    try:
        st = os.lstat(root)
    except FileNotFoundError:
        if missing_ok:
            return False
        raise ValueError("runtime_root must be an existing directory.") from None
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid():
        raise ValueError("runtime_root must be a directory owned by the current user.")
    return True


def _validate_credential_id(credential_id: str) -> str:
    if not isinstance(credential_id, str) or _CREDENTIAL_ID_RE.fullmatch(credential_id) is None:
        raise ValueError("credential_id must be 32 lowercase UUID hex characters.")
    return credential_id


def _scope_path(root: Path, scope: str, project_id: str | None) -> Path:
    if scope == "global":
        if project_id is not None:
            raise ValueError("project_id must be omitted for global notification policy.")
        return root / "notifications" / "policy-global.json"
    if scope != "project" or not isinstance(project_id, str) or _PROJECT_ID_RE.fullmatch(project_id) is None:
        raise ValueError("scope must be 'global' or 'project' with a safe project_id.")
    return root / "notifications" / f"policy-project-{project_id}.json"


def policy_path(runtime_root: Path, scope: str, project_id: str | None = None) -> Path:
    """Return the private storage path for a global policy or project override."""
    return _scope_path(normalize_runtime_root(runtime_root), scope, project_id)


def credential_path(runtime_root: Path, credential_id: str) -> Path:
    """Return the private storage path for one canonical credential ID."""
    return (
        normalize_runtime_root(runtime_root)
        / "notifications"
        / "credentials"
        / f"{_validate_credential_id(credential_id)}.json"
    )


def policy_lock_path(runtime_root: Path) -> Path:
    """Return the ``LOCAL:70`` lock file path ``<runtime_root>/notifications/policy.lock``."""
    return normalize_runtime_root(runtime_root) / "notifications" / "policy.lock"


def validate_webhook(webhook: str) -> str:
    """Validate a canonical Feishu HTTPS bot URL with no credentials, query, or fragment."""
    if not isinstance(webhook, str) or not webhook or webhook != webhook.strip():
        raise ValueError("webhook must be a valid Feishu bot URL.")
    if any(ch.isspace() or ord(ch) < 0x20 for ch in webhook) or "?" in webhook or "#" in webhook:
        raise ValueError("webhook must be a valid Feishu bot URL.")
    try:
        if len(webhook.encode("utf-8")) > _MAX_CREDENTIAL_BYTES - 256:
            raise ValueError("webhook exceeds the supported credential size.")
        parsed = urlsplit(webhook)
    except (UnicodeEncodeError, ValueError):
        raise ValueError("webhook must be a valid Feishu bot URL.") from None
    if (
        parsed.scheme != "https"
        or parsed.netloc != "open.feishu.cn"
        or parsed.hostname != "open.feishu.cn"
        or parsed.username is not None
        or parsed.password is not None
        or not parsed.path.startswith(_WEBHOOK_PATH_PREFIX)
    ):
        raise ValueError("webhook must use the canonical Feishu HTTPS bot URL.")
    token = parsed.path[len(_WEBHOOK_PATH_PREFIX) :]
    if not token or "/" in token:
        raise ValueError("webhook must contain a non-empty bot token.")
    return webhook


def redact_webhook(webhook: str | None) -> str:
    """Return a diagnostic-safe redacted webhook string."""
    if not isinstance(webhook, str) or not webhook:
        return "(none)"
    try:
        parsed = urlsplit(webhook)
    except ValueError:
        return "(redacted)"
    if parsed.scheme == "https" and parsed.hostname and parsed.path.startswith(_WEBHOOK_PATH_PREFIX):
        return f"https://{parsed.hostname}{_WEBHOOK_PATH_PREFIX}***"
    return "(redacted)"


def _validate_destination(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("provider") != "feishu":
        raise ValueError("destination must be a feishu object.")
    source = value.get("source")
    if source == "private_file" and set(value) == (_DEST_COMMON | {"credential_id"}):
        _validate_credential_id(value["credential_id"])
    elif source == "env" and set(value) == (_DEST_COMMON | {"webhook_env"}):
        if not isinstance(value["webhook_env"], str) or _ENV_NAME_RE.fullmatch(value["webhook_env"]) is None:
            raise ValueError("destination.webhook_env must be a valid environment variable name.")
    else:
        raise ValueError("destination must have valid source and exact fields.")
    signing = value["signing"]
    if signing == "unsigned":
        norm_signing: str | dict[str, str] = "unsigned"
    elif (
        isinstance(signing, dict)
        and set(signing) == {"env"}
        and isinstance(signing["env"], str)
        and _ENV_NAME_RE.fullmatch(signing["env"])
    ):
        norm_signing = {"env": signing["env"]}
    else:
        raise ValueError("destination.signing must be 'unsigned' or {'env': <VAR>}.")
    return {**value, "signing": norm_signing}


def validate_override(override: dict[str, Any]) -> dict[str, Any]:
    """Validate and return a sparse canonical notification policy override."""
    if not isinstance(override, dict) or (set(override) - _OVERRIDE_FIELDS):
        raise ValueError("notification override must be an object with known fields.")
    result: dict[str, Any] = {}
    for flag in ("enabled", "include_failure_tail"):
        if flag in override:
            if type(override[flag]) is not bool:
                raise ValueError(f"notification override.{flag} must be boolean.")
            result[flag] = override[flag]
    if "timeout_seconds" in override:
        timeout = override["timeout_seconds"]
        if type(timeout) not in (int, float) or (type(timeout) is float and not math.isfinite(timeout)):
            raise ValueError("notification override.timeout_seconds must be a finite number.")
        if not _MIN_TIMEOUT_SECONDS <= timeout <= _MAX_TIMEOUT_SECONDS:
            raise ValueError("notification override.timeout_seconds must be between 0.5 and 30 seconds.")
        result["timeout_seconds"] = timeout
    if "destination" in override:
        result["destination"] = _validate_destination(override["destination"])
    if "events" in override:
        if not isinstance(override["events"], str) or override["events"] not in _VALID_EVENT_SCOPES:
            raise ValueError("notification override.events must be one of: all, failed, group.")
        result["events"] = override["events"]
    return result


def _default_record() -> dict[str, Any]:
    return {"schema_version": POLICY_SCHEMA_VERSION, "revision": 0, "override": None}


def _policy_lock_key(path: Path) -> LockKey:
    return LockKey(domain="local", rank=int(LocalNotificationPolicyLockRank.NOTIFICATION_POLICY), path=path)


@contextmanager
def policy_guard(
    runtime_root: Path, *, blocking: bool = True, store: DurableStore | None = None, locks: LockHierarchy | None = None
) -> Iterator[None]:
    """Ensure private ``0o700`` storage and acquire ``LOCAL:70`` ``policy.lock`` exclusively."""
    root = normalize_runtime_root(runtime_root)
    _validate_runtime_root(root, missing_ok=False)
    notif_dir = root / "notifications"
    (store or _DEFAULT_STORE).ensure_directory(notif_dir, private=True, sync_parent=True)
    lock_path = ensure_lock_file(notif_dir / "policy.lock", private=True)
    with (locks or _DEFAULT_LOCKS).exclusive(_policy_lock_key(lock_path), blocking=blocking, create=False) as acq:
        if not acq.acquired:
            raise NotificationPolicyBusyError("Notification policy is busy; retry after the current update.")
        yield


@contextmanager
def policy_read_guard(runtime_root: Path, *, locks: LockHierarchy | None = None) -> Iterator[bool]:
    """Acquire ``LOCAL:70`` in shared mode without creating files (safe under ``read_only_guard``).

    Yields ``True`` only when ``notifications/`` exists and the shared lock was acquired.
    Yields ``False`` when ``notifications/`` or ``policy.lock`` is absent/unacquired.
    """
    root = normalize_runtime_root(runtime_root)
    if not _validate_runtime_root(root, missing_ok=True):
        yield False
        return
    try:
        with open_directory_nofollow(root / "notifications", require_private=True):
            pass
    except FileNotFoundError:
        yield False
        return
    with (locks or _DEFAULT_LOCKS).shared(
        _policy_lock_key(root / "notifications" / "policy.lock"), blocking=True, create=False
    ) as acq:
        yield acq.acquired


def _finite_ts(val: Any) -> float:
    if type(val) not in (int, float) or not math.isfinite(float(val)) or float(val) < 0:
        raise ValueError("retention timestamp is invalid.")
    return float(val)


def read_retention_unlocked(notif_fd: int, store: DurableStore | None = None) -> dict[str, Any]:
    """Load and validate ``retention.json`` while caller holds ``LOCAL:70``."""
    try:
        raw = (store or _DEFAULT_STORE).read_json_limited_at(
            notif_fd, RETENTION_FILENAME, max_bytes=MAX_RETENTION_BYTES, record_type="ret", require_private=True
        )
    except FileNotFoundError:
        return {"schema_version": RETENTION_SCHEMA_VERSION, "last_cleanup_at": None, "cursor": None, "credentials": {}}
    require_mapping_exact_keys(raw, _RETENTION_FIELDS, record_type="ret")
    ver, cur, cmap = raw["schema_version"], raw["cursor"], raw["credentials"]
    if type(ver) is not int or ver != RETENTION_SCHEMA_VERSION or not isinstance(cmap, dict):
        raise ValueError("invalid retention metadata.")
    if cur is not None and (not isinstance(cur, str) or _CREDENTIAL_ID_RE.fullmatch(cur) is None):
        raise ValueError("invalid retention cursor.")
    creds: dict[str, dict[str, Any]] = {}
    for cid, rec in cmap.items():
        if not isinstance(cid, str) or _CREDENTIAL_ID_RE.fullmatch(cid) is None:
            raise ValueError("invalid retention credential id.")
        require_mapping_exact_keys(rec, _RETENTION_ENTRY_FIELDS, record_type="ret_entry")
        since = None if rec["unreferenced_since"] is None else _finite_ts(rec["unreferenced_since"])
        if type(rec["ever_referenced"]) is not bool or (not rec["ever_referenced"] and since is not None):
            raise ValueError("invalid retention reference state.")
        creds[cid] = {"ever_referenced": rec["ever_referenced"], "unreferenced_since": since}
    last_at = None if raw["last_cleanup_at"] is None else _finite_ts(raw["last_cleanup_at"])
    return {"schema_version": RETENTION_SCHEMA_VERSION, "last_cleanup_at": last_at, "cursor": cur, "credentials": creds}


def record_credential_reference_unlocked(
    runtime_root: Path, credential_id: str, *, store: DurableStore | None = None
) -> None:
    """Validate and durably mark ``credential_id`` as ever-referenced while holding ``LOCAL:70``."""
    root, active = normalize_runtime_root(runtime_root), store or _DEFAULT_STORE
    _validate_credential_id(credential_id)
    read_webhook(root, credential_id, store=active)
    with open_directory_nofollow(root / "notifications", require_private=True) as notif_fd:
        ret = read_retention_unlocked(notif_fd, active)
        ret["credentials"][credential_id] = {"ever_referenced": True, "unreferenced_since": None}
        active.atomic_replace_json(
            root / "notifications" / RETENTION_FILENAME, ret, max_bytes=MAX_RETENTION_BYTES, private=True
        )


def load_policy_unlocked(
    runtime_root: Path, scope: str, project_id: str | None = None, *, store: DurableStore | None = None
) -> dict[str, Any]:
    """Load one private policy record while holding ``policy_guard`` (or read guard)."""
    root = normalize_runtime_root(runtime_root)
    path = _scope_path(root, scope, project_id)
    if not _validate_runtime_root(root, missing_ok=True):
        return _default_record()
    try:
        with open_directory_nofollow(root / "notifications", require_private=True) as notif_fd:
            raw = (store or _DEFAULT_STORE).read_json_limited_at(
                notif_fd,
                path.name,
                max_bytes=_MAX_POLICY_BYTES,
                record_type="notification_policy",
                require_private=True,
            )
    except FileNotFoundError:
        return _default_record()
    except (StrictJsonError, RecordSizeError, InvalidFileTypeError) as exc:
        raise ValueError("notification policy record is invalid or unsafe.") from exc
    if (
        set(raw) != _POLICY_FIELDS
        or type(raw["schema_version"]) is not int
        or raw["schema_version"] != POLICY_SCHEMA_VERSION
        or type(raw["revision"]) is not int
        or raw["revision"] < 0
    ):
        raise ValueError("notification policy record is malformed.")
    override = None if raw["override"] is None else validate_override(raw["override"])
    return {"schema_version": POLICY_SCHEMA_VERSION, "revision": raw["revision"], "override": override}


def _policy_file_exists(path: Path) -> bool:
    try:
        os.lstat(path)
        return True
    except FileNotFoundError:
        return False


def load_policy(
    runtime_root: Path,
    scope: str,
    project_id: str | None = None,
    *,
    store: DurableStore | None = None,
    locks: LockHierarchy | None = None,
) -> dict[str, Any]:
    """Load a strict policy record, returning defaults only when absent."""
    root = normalize_runtime_root(runtime_root)
    target = _scope_path(root, scope, project_id)
    with policy_read_guard(root, locks=locks) as present:
        if present:
            return load_policy_unlocked(root, scope, project_id, store=store)
        if _policy_file_exists(target):
            raise NotificationResolutionError("missing_policy_lock", "Notification policy exists without policy.lock.")
        return _default_record()


def replace_policy_unlocked(
    runtime_root: Path,
    scope: str,
    expected_revision: int,
    override: dict[str, Any] | None,
    project_id: str | None = None,
    *,
    store: DurableStore | None = None,
) -> dict[str, Any]:
    """CAS-replace one private policy while ``policy_guard(runtime_root)`` is held."""
    root = normalize_runtime_root(runtime_root)
    path = _scope_path(root, scope, project_id)
    if type(expected_revision) is not int or expected_revision < 0:
        raise ValueError("expected_revision must be a nonnegative integer.")
    candidate = None if override is None else validate_override(override)
    _validate_runtime_root(root, missing_ok=False)
    active_store = store or _DEFAULT_STORE
    actual = load_policy_unlocked(root, scope, project_id, store=active_store)["revision"]
    if actual != expected_revision:
        raise ConflictError(
            "notification_policy_cas_conflict",
            f"Notification policy revision conflict: expected {expected_revision}, got {actual}.",
        )
    dest = None if candidate is None else candidate.get("destination")
    if isinstance(dest, dict) and dest.get("source") == "private_file":
        record_credential_reference_unlocked(root, dest["credential_id"], store=active_store)
    updated = {"schema_version": POLICY_SCHEMA_VERSION, "revision": expected_revision + 1, "override": candidate}
    active_store.atomic_replace_json(path, updated, max_bytes=_MAX_POLICY_BYTES, private=True)
    return updated


def replace_policy(
    runtime_root: Path,
    scope: str,
    expected_revision: int,
    override: dict[str, Any] | None,
    project_id: str | None = None,
    *,
    store: DurableStore | None = None,
    locks: LockHierarchy | None = None,
) -> dict[str, Any]:
    """Acquire ``LOCAL:70`` and CAS-replace one policy record."""
    root = normalize_runtime_root(runtime_root)
    _scope_path(root, scope, project_id)
    if type(expected_revision) is not int or expected_revision < 0:
        raise ValueError("expected_revision must be a nonnegative integer.")
    if override is not None:
        validate_override(override)
    _validate_runtime_root(root, missing_ok=False)
    with policy_guard(root, store=store, locks=locks):
        return replace_policy_unlocked(root, scope, expected_revision, override, project_id, store=store)


def stage_webhook(runtime_root: Path, webhook: str, *, store: DurableStore | None = None) -> str:
    """Durably stage a validated webhook in a ``0o600`` immutable credential file."""
    validated_webhook = validate_webhook(webhook)
    root = normalize_runtime_root(runtime_root)
    _validate_runtime_root(root, missing_ok=False)
    active_store = store or _DEFAULT_STORE
    notif_dir = root / "notifications"
    creds_dir = notif_dir / "credentials"
    active_store.ensure_directory(notif_dir, private=True, sync_parent=True)
    active_store.ensure_directory(creds_dir, private=True, sync_parent=True)
    for _ in range(32):
        cred_id = secrets.token_hex(16)
        payload = {
            "schema_version": CREDENTIAL_SCHEMA_VERSION,
            "credential_id": cred_id,
            "created_at": format_utc_seconds(datetime.now(timezone.utc)),
            "webhook": validated_webhook,
        }
        try:
            active_store.create_if_absent_json(
                creds_dir / f"{cred_id}.json", payload, max_bytes=_MAX_CREDENTIAL_BYTES, private=True
            )
        except AlreadyExistsError:
            continue
        return cred_id
    raise FileExistsError("could not allocate a unique notification credential ID.")


def read_webhook(runtime_root: Path, credential_id: str, *, store: DurableStore | None = None) -> str:
    """Read and validate one ``0o600`` credential record via ``O_NOFOLLOW`` descriptors."""
    root = normalize_runtime_root(runtime_root)
    identifier = _validate_credential_id(credential_id)
    _validate_runtime_root(root, missing_ok=False)
    with open_directory_nofollow(root / "notifications", require_private=True):
        pass
    with open_directory_nofollow(root / "notifications" / "credentials", require_private=True) as creds_fd:
        try:
            record = (store or _DEFAULT_STORE).read_json_limited_at(
                creds_fd,
                f"{identifier}.json",
                max_bytes=_MAX_CREDENTIAL_BYTES,
                record_type="notification_credential",
                require_private=True,
            )
        except (StrictJsonError, RecordSizeError, InvalidFileTypeError) as exc:
            raise ValueError("credential record is invalid.") from exc
    if (
        set(record) != _CREDENTIAL_FIELDS
        or type(record["schema_version"]) is not int
        or record["schema_version"] != CREDENTIAL_SCHEMA_VERSION
        or record["credential_id"] != identifier
        or not is_valid_utc_timestamp(record["created_at"])
        or not isinstance(record["webhook"], str)
    ):
        raise ValueError("credential record is invalid.")
    return validate_webhook(record["webhook"])


def _resolve_policy_unlocked(
    root: Path, project_id: str | None, *, store: DurableStore | None = None
) -> dict[str, Any]:
    global_rec = load_policy_unlocked(root, "global", store=store)
    proj_rec = None if project_id is None else load_policy_unlocked(root, "project", project_id, store=store)
    g_ov = global_rec["override"] or {}
    p_ov = {} if proj_rec is None else (proj_rec["override"] or {})
    effective: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for key, default in _DEFAULTS.items():
        if proj_rec is not None and key in p_ov:
            val, src = p_ov[key], "project"
        elif key in g_ov:
            val, src = g_ov[key], "global"
        else:
            val, src = default, "default"
        effective[key] = deepcopy(val) if key == "destination" else val
        provenance[key] = src
    return {
        **effective,
        "provenance": provenance,
        "global_revision": global_rec["revision"],
        "project_revision": None if proj_rec is None else proj_rec["revision"],
    }


def _default_resolved_policy(project_id: str | None) -> dict[str, Any]:
    return {
        **deepcopy(_DEFAULTS),
        "provenance": {key: "default" for key in _DEFAULTS},
        "global_revision": 0,
        "project_revision": None if project_id is None else 0,
    }


def resolve_policy(
    runtime_root: Path,
    project_id: str | None = None,
    *,
    store: DurableStore | None = None,
    locks: LockHierarchy | None = None,
) -> dict[str, Any]:
    """Resolve effective policy metadata without reading secrets (safe under ``read_only_guard``)."""
    root = normalize_runtime_root(runtime_root)
    proj_path = None if project_id is None else _scope_path(root, "project", project_id)
    with policy_read_guard(root, locks=locks) as present:
        if present:
            return _resolve_policy_unlocked(root, project_id, store=store)
        if _policy_file_exists(_scope_path(root, "global", None)) or (
            proj_path is not None and _policy_file_exists(proj_path)
        ):
            raise NotificationResolutionError("missing_policy_lock", "Notification policy exists without policy.lock.")
        return _default_resolved_policy(project_id)


def _resolve_delivery_unlocked(
    root: Path, policy: Mapping[str, Any], environ: Mapping[str, str], *, store: DurableStore | None = None
) -> dict[str, Any]:
    if not policy["enabled"]:
        raise NotificationResolutionError("disabled", "Notifications are disabled by the effective policy.")
    dest = policy["destination"]
    if not isinstance(dest, Mapping):
        raise NotificationResolutionError(
            "missing_destination", "Notifications are enabled but no destination is configured."
        )
    source = dest.get("source")
    if source == "private_file":
        try:
            webhook = read_webhook(root, dest["credential_id"], store=store)
        except (OSError, KeyError, TypeError, ValueError):
            raise NotificationResolutionError(
                "private_webhook_unavailable", "Private webhook is unavailable."
            ) from None
    elif source == "env":
        env_name = dest.get("webhook_env")
        raw = environ.get(env_name) if isinstance(env_name, str) and env_name else None
        if not isinstance(raw, str) or not raw:
            raise NotificationResolutionError("missing_webhook_env", f"Webhook env {env_name!r} is missing or empty.")
        try:
            webhook = validate_webhook(raw)
        except ValueError:
            raise NotificationResolutionError("invalid_config", "Configured webhook URL is invalid.") from None
    else:
        raise NotificationResolutionError("invalid_config", "Unsupported notification destination source.")
    signing = dest.get("signing")
    if signing == "unsigned":
        secret: str | None = None
    elif isinstance(signing, Mapping) and isinstance(signing.get("env"), str) and signing["env"]:
        secret = environ.get(signing["env"])
        if not isinstance(secret, str) or not secret:
            raise NotificationResolutionError(
                "missing_secret_env", f"Signing env {signing['env']!r} is missing or empty."
            )
    else:
        raise NotificationResolutionError("invalid_config", "Configured notification signing mode is invalid.")
    return {
        "webhook": webhook,
        "secret": secret,
        "timeout_seconds": policy["timeout_seconds"],
        "events": policy["events"],
        "include_failure_tail": policy["include_failure_tail"],
        "provenance": policy["provenance"],
        "global_revision": policy["global_revision"],
        "project_revision": policy["project_revision"],
    }


def resolve_delivery(
    runtime_root: Path,
    project_id: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    store: DurableStore | None = None,
    locks: LockHierarchy | None = None,
) -> dict[str, Any]:
    """Resolve a delivery credential snapshot under ``LOCAL:70`` with zero network I/O."""
    root = normalize_runtime_root(runtime_root)
    current_environ = os.environ if environ is None else environ
    with policy_guard(root, store=store, locks=locks):
        return _resolve_delivery_unlocked(
            root, _resolve_policy_unlocked(root, project_id, store=store), current_environ, store=store
        )


__all__ = (
    "CREDENTIAL_SCHEMA_VERSION",
    "LocalNotificationPolicyLockRank",
    "MAX_RETENTION_BYTES",
    "NotificationPolicyBusyError",
    "NotificationResolutionError",
    "POLICY_SCHEMA_VERSION",
    "RETENTION_FILENAME",
    "RETENTION_SCHEMA_VERSION",
    "credential_path",
    "load_policy",
    "load_policy_unlocked",
    "normalize_runtime_root",
    "policy_guard",
    "policy_lock_path",
    "policy_path",
    "policy_read_guard",
    "read_retention_unlocked",
    "read_webhook",
    "record_credential_reference_unlocked",
    "redact_webhook",
    "replace_policy",
    "replace_policy_unlocked",
    "resolve_delivery",
    "resolve_policy",
    "stage_webhook",
    "validate_override",
    "validate_webhook",
)
