"""Initialize and verify the Project's upgrade protocol manifest."""

from __future__ import annotations

from ...config_types import RootConfig
from ..paths import shared_paths
from ..protocol_compatibility import manifest_schema_digest, matches_terminal_manifest_schema
from ..records import utc_now
from ..store import atomic_replace, read_json

UPGRADE_JOURNAL_CAPABILITY = "upgrade-journal-v1"
UPGRADE_JOURNAL_METADATA_PROTOCOL = "metadata:upgrade-journal-v1"
_MANIFEST_NAME = "protocol-manifest.json"
_SOURCE_PROTOCOL = "schema-6"
_TERMINAL_METADATA = {
    "version": 1,
    "capability": UPGRADE_JOURNAL_CAPABILITY,
    "source_protocol": _SOURCE_PROTOCOL,
    "target_protocol": UPGRADE_JOURNAL_METADATA_PROTOCOL,
    "protocol": UPGRADE_JOURNAL_METADATA_PROTOCOL,
}


def initialize_upgrade_journal_manifest(cfg: RootConfig) -> None:
    """Install coordinator metadata for a newly created Project."""
    paths = shared_paths(cfg.shared_root)
    path = paths["upgrade"] / _MANIFEST_NAME
    if not path.exists():
        schema = read_json(paths["schema"] / "version.json")
        atomic_replace(
            path,
            {
                "upgrade_protocol_manifest": {
                    **_TERMINAL_METADATA,
                    "schema_digest": manifest_schema_digest(schema),
                    "created_at": utc_now(),
                }
            },
        )


def upgrade_journal_manifest_ready(cfg: RootConfig) -> bool:
    """Verify terminal manifest metadata without opening migration work."""
    paths = shared_paths(cfg.shared_root)
    try:
        manifest = read_json(paths["upgrade"] / _MANIFEST_NAME)["upgrade_protocol_manifest"]
        schema = read_json(paths["schema"] / "version.json")
        protocol = schema["schema"].get("protocol")
    except FileNotFoundError:
        return False
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
    if not isinstance(protocol, str) or not protocol:
        protocol = _SOURCE_PROTOCOL
    return (
        isinstance(manifest, dict)
        and all(manifest.get(key) == value for key, value in _TERMINAL_METADATA.items())
        and protocol == _SOURCE_PROTOCOL
        and matches_terminal_manifest_schema(schema, manifest.get("schema_digest"))
    )
