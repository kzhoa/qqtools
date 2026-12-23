"""Package identity anchor for ``qexp`` (safe across package moves)."""

from __future__ import annotations

if not __package__:
    raise RuntimeError("_pkg.py must be imported as part of a package")

PACKAGE_ROOT: str = __package__


def module_path(subpath: str) -> str:
    """Return the fully qualified module path for ``subpath`` under ``PACKAGE_ROOT``."""
    if not isinstance(subpath, str):
        raise ValueError(f"subpath must be a str, got {type(subpath).__name__}")
    if not subpath or any(ch.isspace() for ch in subpath):
        raise ValueError(f"invalid module subpath: {subpath!r}")
    normalized = subpath.lstrip(".")
    if not normalized or normalized.endswith("."):
        raise ValueError(f"invalid module subpath: {subpath!r}")
    parts = normalized.split(".")
    if not all(part.isidentifier() for part in parts):
        raise ValueError(f"invalid module subpath: {subpath!r}")
    return f"{PACKAGE_ROOT}.{normalized}"


__all__ = ("PACKAGE_ROOT", "module_path")
