"""Shared Project format contract."""

from datetime import datetime
from pathlib import Path

PROJECT_FORMAT_VERSION = 7


class UnsupportedFormatError(RuntimeError):
    def __init__(self, detected: object):
        super().__init__(
            f"Unsupported qexp schema {detected!r}; expected schema {PROJECT_FORMAT_VERSION}. "
            "Complete the qqtools 1.3.35 bridge and the 1.4.0 offline migration "
            "(docs/spec/qexp_upgrade_guide.md)."
        )


def validate_project_schema(schema: object) -> None:
    if not isinstance(schema, dict):
        raise UnsupportedFormatError(None)
    version = schema.get("version")
    if type(version) is not int or version != PROJECT_FORMAT_VERSION:
        raise UnsupportedFormatError(version)
    if (
        set(schema) - {"name", "version", "minimum_reader_version", "created_at", "required_capabilities"}
        or schema.get("name") != "qexp-runtime"
        or type(schema.get("minimum_reader_version")) is not int
        or schema["minimum_reader_version"] != PROJECT_FORMAT_VERSION
        or schema.get("required_capabilities", []) != []
        or not isinstance(schema.get("created_at"), str)
    ):
        raise UnsupportedFormatError(schema)
    try:
        if datetime.fromisoformat(schema["created_at"]).utcoffset() is None:
            raise ValueError
    except (ValueError, OverflowError) as exc:
        raise UnsupportedFormatError(schema) from exc


def validate_machine_document(document: object, path: Path) -> None:
    machine = document.get("machine") if isinstance(document, dict) else None
    if not isinstance(machine, dict) or machine.get("agent_runtime") != "machine":
        raise UnsupportedFormatError(f"machine record at {path}")
