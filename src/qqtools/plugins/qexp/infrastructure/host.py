"""Host identity accessors."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

_MAX_HOST_ID_BYTES = 256


def host_instance_id(*, read_bytes_fn: Callable[[Path, int], bytes] | None = None) -> str:
    """Return a host-local token that is not copied with the machine runtime."""
    for path in (Path("/etc/machine-id"), Path("/var/lib/dbus/machine-id")):
        try:
            if read_bytes_fn is not None:
                raw = read_bytes_fn(path, _MAX_HOST_ID_BYTES)
            else:
                with path.open("rb") as handle:
                    raw = handle.read(_MAX_HOST_ID_BYTES + 1)
        except (OSError, ValueError):
            continue
        if len(raw) > _MAX_HOST_ID_BYTES:
            continue
        try:
            value = raw.decode("utf-8").strip()
        except UnicodeDecodeError:
            continue
        if value:
            return value
    raise RuntimeError("qexp cannot verify host identity; machine-id is unavailable.")
