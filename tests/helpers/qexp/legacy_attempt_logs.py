"""Construct the pre-1.3.35 persistent layout for bridge migration tests."""

from qqtools.plugins.qexp.runtime.protocol_compatibility import STANDARD_ATTEMPT_LOGS_CAPABILITY
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json


def restore_pre_bridge_log_layout(cfg):
    schema_dir = cfg.shared_root / "schema"
    schema = read_json(schema_dir / "version.json")
    schema["schema"]["required_capabilities"].remove(STANDARD_ATTEMPT_LOGS_CAPABILITY)
    atomic_replace(schema_dir / "version.json", schema)
    for name in ("attempt-log-generation.json", "attempt-log-readiness.json", "attempt-log-enrollment.json"):
        (schema_dir / name).unlink()
