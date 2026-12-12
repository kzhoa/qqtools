"""Host identity accessors."""

from pathlib import Path

_MAX_HOST_ID_BYTES = 256


def host_instance_id() -> str:
    """Return a host-local token that is not copied with the machine runtime."""
    for path in (Path("/etc/machine-id"), Path("/var/lib/dbus/machine-id")):
        try:
            with path.open("rb") as handle:
                raw = handle.read(_MAX_HOST_ID_BYTES + 1)
        except OSError:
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
