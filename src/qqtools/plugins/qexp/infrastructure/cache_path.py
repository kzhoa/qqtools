"""Pure local-filesystem detection and unified observation cache path resolution."""

from __future__ import annotations

import hashlib
import os
import posixpath
import re
import stat
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

LOCAL_FS_TYPES: frozenset[str] = frozenset(
    {
        "tmpfs",
        "ext4",
        "ext3",
        "ext2",
        "xfs",
        "btrfs",
        "zfs",
        "f2fs",
        "overlay",
        "ramfs",
    }
)

_MOUNTINFO_PATH = Path("/proc/self/mountinfo")
_OCTAL_ESCAPE_RE = re.compile(r"\\([0-7]{3})")


def _project_id_from_shared_root(shared_root: Path) -> str:
    return hashlib.sha256(str(shared_root).encode()).hexdigest()[:16]


def _unescape_mountinfo_token(raw: str) -> str:
    return _OCTAL_ESCAPE_RE.sub(lambda match: chr(int(match.group(1), 8)), raw)


def _normalize_mount_parts(mount_point: str) -> tuple[str, ...] | None:
    if not mount_point.startswith("/"):
        return None
    collapsed = "/" + mount_point.lstrip("/") if mount_point.startswith("//") else mount_point
    normalized = posixpath.normpath(collapsed)
    if normalized.startswith("//"):
        normalized = "/" + normalized.lstrip("/")
    return PurePosixPath(normalized).parts


def _parse_mountinfo(mountinfo_text: str) -> list[tuple[tuple[str, ...], str]]:
    entries: list[tuple[tuple[str, ...], str]] = []
    for raw_line in mountinfo_text.splitlines():
        line = raw_line.strip()
        if not line or " - " not in line:
            continue
        left, right = line.split(" - ", 1)
        left_fields = left.split()
        if len(left_fields) < 5:
            continue
        right_fields = right.split()
        if not right_fields:
            continue
        mount_point = _unescape_mountinfo_token(left_fields[4])
        mount_parts = _normalize_mount_parts(mount_point)
        if mount_parts is None:
            continue
        entries.append((mount_parts, right_fields[0]))
    return entries


def is_local_fs(path: str | os.PathLike[str], mountinfo_text: str | None = None) -> bool:
    """Return whether `path` resides on a whitelisted local filesystem.

    Parses Linux `/proc/self/mountinfo` (or `mountinfo_text` when provided) by
    splitting on `" - "` before reading `fstype`, unescaping octal sequences in
    mount points, and performing path-component-wise longest-prefix matching
    (picking the last entry when multiple mounts stack on the same mount point).
    Unknown filesystem types or unreadable mountinfo fail closed as `False`.
    """
    if mountinfo_text is None:
        try:
            mountinfo_text = _MOUNTINFO_PATH.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False

    try:
        resolved = os.path.realpath(path)
    except (OSError, ValueError):
        return False

    target_parts = _normalize_mount_parts(resolved)
    if target_parts is None:
        return False

    best_len = -1
    best_fstype: str | None = None
    for mount_parts, fstype in _parse_mountinfo(mountinfo_text):
        mount_len = len(mount_parts)
        if mount_len <= len(target_parts) and target_parts[:mount_len] == mount_parts:
            if mount_len >= best_len:
                best_len = mount_len
                best_fstype = fstype

    return best_fstype in LOCAL_FS_TYPES


def ensure_secure_dir(path: Path, *, enforce_private_mode: bool = False) -> Path:
    """Ensure `path` is a real directory owned by the current UID (never a symlink)."""
    uid = os.getuid()
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISDIR(info.st_mode):
            raise PermissionError(f"Observation cache path is not a directory: {path}")
        if info.st_uid != uid:
            raise PermissionError(f"Observation cache directory {path} is not owned by uid {uid}.")
        if enforce_private_mode and (info.st_mode & 0o077) != 0:
            os.fchmod(fd, 0o700)
            info = os.fstat(fd)
            if (info.st_mode & 0o077) != 0:
                raise PermissionError(f"Observation cache directory {path} has unsafe permissions.")
    finally:
        os.close(fd)
    return path


def _is_trusted_readonly_dir(path: Path, uid: int) -> bool:
    """Verify an existing directory is not a symlink and is owned by `uid`, or is absent."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and info.st_uid == uid


def _resolve_root_candidate(
    base_dir: Path,
    pid: str,
    *,
    uid: int,
    read_only: bool,
    mountinfo_text: str | None,
) -> Path | None:
    base_abs = Path(os.path.abspath(base_dir.expanduser()))
    cache_dir = base_abs / "observation-cache"
    if read_only:
        if not _is_trusted_readonly_dir(cache_dir, uid):
            return None
        if not is_local_fs(cache_dir, mountinfo_text=mountinfo_text):
            return None
        return cache_dir / f"{pid}.sqlite3"

    try:
        base_abs.mkdir(parents=True, exist_ok=True)
        if not is_local_fs(base_abs, mountinfo_text=mountinfo_text):
            return None
        secured = ensure_secure_dir(cache_dir, enforce_private_mode=True)
        if not is_local_fs(secured, mountinfo_text=mountinfo_text):
            return None
    except OSError:
        return None
    return secured / f"{pid}.sqlite3"


def _resolve_xdg_candidate(
    xdg_dir: Path,
    pid: str,
    *,
    uid: int,
    read_only: bool,
    mountinfo_text: str | None,
) -> Path | None:
    xdg_abs = Path(os.path.abspath(xdg_dir.expanduser()))
    try:
        xdg_info = os.lstat(xdg_abs)
    except OSError:
        return None
    if not stat.S_ISDIR(xdg_info.st_mode):
        return None
    if xdg_info.st_uid != uid:
        return None
    if stat.S_IMODE(xdg_info.st_mode) != 0o700:
        return None
    if not is_local_fs(xdg_abs, mountinfo_text=mountinfo_text):
        return None

    app_dir = xdg_abs / "qqtools-qexp"
    cache_dir = app_dir / "observation-cache"
    if read_only:
        if not _is_trusted_readonly_dir(app_dir, uid):
            return None
        if not _is_trusted_readonly_dir(cache_dir, uid):
            return None
        if not is_local_fs(cache_dir, mountinfo_text=mountinfo_text):
            return None
        return cache_dir / f"{pid}.sqlite3"

    try:
        secured_app = ensure_secure_dir(app_dir, enforce_private_mode=True)
        secured_cache = ensure_secure_dir(secured_app / "observation-cache", enforce_private_mode=True)
        if not is_local_fs(secured_cache, mountinfo_text=mountinfo_text):
            return None
    except OSError:
        return None
    return secured_cache / f"{pid}.sqlite3"


_TMP_ROOT = Path("/tmp")


def _resolve_tmp_candidate(
    pid: str,
    *,
    uid: int,
    read_only: bool,
    mountinfo_text: str | None,
) -> Path | None:
    tmp_root = _TMP_ROOT
    tmp_base = tmp_root / f"qqtools-qexp-{uid}"
    cache_dir = tmp_base / "observation-cache"
    if read_only:
        if not _is_trusted_readonly_dir(tmp_base, uid):
            return None
        if not _is_trusted_readonly_dir(cache_dir, uid):
            return None
        if not is_local_fs(cache_dir, mountinfo_text=mountinfo_text):
            return None
        return cache_dir / f"{pid}.sqlite3"

    probe = tmp_base if os.path.lexists(tmp_base) else tmp_root
    if not is_local_fs(probe, mountinfo_text=mountinfo_text):
        return None
    try:
        secured_base = ensure_secure_dir(tmp_base, enforce_private_mode=True)
        secured_cache = ensure_secure_dir(secured_base / "observation-cache", enforce_private_mode=True)
        if not is_local_fs(secured_cache, mountinfo_text=mountinfo_text):
            return None
    except OSError:
        return None
    return secured_cache / f"{pid}.sqlite3"


def _coerce_path_input(value: object) -> Path | None:
    if isinstance(value, Path):
        text = str(value).strip()
        return Path(text) if text else None
    if isinstance(value, str):
        text = value.strip()
        return Path(text) if text else None
    return None


def iter_cache_db_candidates(
    cfg: object | None = None,
    *,
    project_id_value: str | None = None,
    runtime_root: str | os.PathLike[str] | None = None,
    cache_root: str | os.PathLike[str] | None = None,
    read_only: bool = False,
    mountinfo_text: str | None = None,
) -> Iterator[Path]:
    """Lazily yield verified local SQLite cache DB candidate paths in priority order."""
    if project_id_value:
        pid = project_id_value
    else:
        shared_root = getattr(cfg, "shared_root", None) if cfg is not None else None
        if not isinstance(shared_root, Path):
            raise ValueError("iter_cache_db_candidates requires project_id_value or cfg.shared_root.")
        pid = _project_id_from_shared_root(shared_root)

    effective_runtime = _coerce_path_input(
        runtime_root if runtime_root is not None else (getattr(cfg, "runtime_root", None) if cfg is not None else None)
    )
    effective_cache_root = (
        _coerce_path_input(cache_root)
        or (_coerce_path_input(getattr(cfg, "cache_root", None)) if cfg is not None else None)
        or _coerce_path_input(os.environ.get("QEXP_CACHE_ROOT"))
    )

    uid = os.getuid()
    seen: set[Path] = set()

    def _emit_if_new(candidate: Path | None) -> Path | None:
        if candidate is not None and candidate not in seen:
            seen.add(candidate)
            return candidate
        return None

    if effective_runtime is not None:
        candidate = _emit_if_new(
            _resolve_root_candidate(
                effective_runtime,
                pid,
                uid=uid,
                read_only=read_only,
                mountinfo_text=mountinfo_text,
            )
        )
        if candidate is not None:
            yield candidate

    if effective_cache_root is not None:
        candidate = _emit_if_new(
            _resolve_root_candidate(
                effective_cache_root,
                pid,
                uid=uid,
                read_only=read_only,
                mountinfo_text=mountinfo_text,
            )
        )
        if candidate is not None:
            yield candidate

    raw_xdg = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if raw_xdg:
        candidate = _emit_if_new(
            _resolve_xdg_candidate(
                Path(raw_xdg),
                pid,
                uid=uid,
                read_only=read_only,
                mountinfo_text=mountinfo_text,
            )
        )
        if candidate is not None:
            yield candidate

    candidate = _emit_if_new(
        _resolve_tmp_candidate(
            pid,
            uid=uid,
            read_only=read_only,
            mountinfo_text=mountinfo_text,
        )
    )
    if candidate is not None:
        yield candidate


def resolve_cache_db_candidates(
    cfg: object | None = None,
    *,
    project_id_value: str | None = None,
    runtime_root: str | os.PathLike[str] | None = None,
    cache_root: str | os.PathLike[str] | None = None,
    read_only: bool = False,
    mountinfo_text: str | None = None,
) -> list[Path]:
    """Return verified local SQLite cache DB candidate paths in priority order."""
    return list(
        iter_cache_db_candidates(
            cfg,
            project_id_value=project_id_value,
            runtime_root=runtime_root,
            cache_root=cache_root,
            read_only=read_only,
            mountinfo_text=mountinfo_text,
        )
    )


def resolve_cache_db_path(
    cfg: object | None = None,
    *,
    project_id_value: str | None = None,
    runtime_root: str | os.PathLike[str] | None = None,
    cache_root: str | os.PathLike[str] | None = None,
    read_only: bool = False,
    mountinfo_text: str | None = None,
) -> Path | None:
    """Resolve the highest-priority verified local SQLite WAL cache path, or None."""
    return next(
        iter_cache_db_candidates(
            cfg,
            project_id_value=project_id_value,
            runtime_root=runtime_root,
            cache_root=cache_root,
            read_only=read_only,
            mountinfo_text=mountinfo_text,
        ),
        None,
    )


__all__ = [
    "LOCAL_FS_TYPES",
    "ensure_secure_dir",
    "is_local_fs",
    "iter_cache_db_candidates",
    "resolve_cache_db_candidates",
    "resolve_cache_db_path",
]
