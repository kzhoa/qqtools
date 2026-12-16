"""Shared Project format contract."""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any

from .paths import shared_paths
from .store import read_json, read_json_limited

PROJECT_FORMAT_VERSION = 7
TASK_EVENTS_CAPABILITY = "task-events-v2"
# QQTOOLS-COMPAT-0039: accepted only by the coordinated upgrade, never by ordinary writers.
LEGACY_TASK_EVENTS_CAPABILITY = "task-events-v1"
# QQTOOLS-COMPAT-0037: Dual-protocol ranked-queue-v1 opt-in capability & activation fence.
RANKED_QUEUE_CAPABILITY = "ranked-queue-v1"
RANKED_QUEUE_ACTIVATING_FENCE = "ranked-queue-activating-v1"
SUPPORTED_REQUIRED_CAPABILITIES = frozenset({TASK_EVENTS_CAPABILITY, RANKED_QUEUE_CAPABILITY})


def is_supported_required_capabilities(value: object) -> bool:
    """Return whether `required_capabilities` is a valid, supported capability list."""
    return (
        isinstance(value, list)
        and len(value) == len(SUPPORTED_REQUIRED_CAPABILITIES)
        and all(isinstance(item, str) for item in value)
        and set(value) == SUPPORTED_REQUIRED_CAPABILITIES
    )


def _format_unsupported_message(detected: object, message: str | None = None) -> str:
    if message is not None:
        return message
    if isinstance(detected, dict):
        caps = detected.get("required_capabilities")
        if isinstance(caps, list):
            if (
                TASK_EVENTS_CAPABILITY not in caps
                and all(
                    item in (LEGACY_TASK_EVENTS_CAPABILITY, RANKED_QUEUE_CAPABILITY, RANKED_QUEUE_ACTIVATING_FENCE)
                    for item in caps
                )
                and RANKED_QUEUE_ACTIVATING_FENCE not in caps
            ):
                return (
                    f"Project requires {TASK_EVENTS_CAPABILITY!r} before {RANKED_QUEUE_CAPABILITY!r} admission. "
                    "Stop all agents and run `qexp admin upgrade advance --enable-task-events-v2` on every machine."
                )
            if RANKED_QUEUE_ACTIVATING_FENCE in caps:
                if RANKED_QUEUE_CAPABILITY in caps:
                    return (
                        "Contradictory qexp Project capabilities: both "
                        f"{RANKED_QUEUE_ACTIVATING_FENCE!r} and {RANKED_QUEUE_CAPABILITY!r} are set."
                    )
                return (
                    f"Project is currently activating {RANKED_QUEUE_CAPABILITY!r} "
                    f"(fence {RANKED_QUEUE_ACTIVATING_FENCE!r} is active); ordinary readers/writers are fenced. "
                    "Complete recovery via `qexp admin upgrade advance --project PATH --enable-ranked-queue`."
                )
            unsupported = [
                item for item in caps if not isinstance(item, str) or item not in SUPPORTED_REQUIRED_CAPABILITIES
            ]
            if unsupported:
                return (
                    f"Unsupported qexp Project required_capabilities {unsupported!r}. "
                    f"This binary expected schema {PROJECT_FORMAT_VERSION} "
                    f"with supported capabilities {sorted(SUPPORTED_REQUIRED_CAPABILITIES)!r}. "
                    "Upgrade qqtools on this machine before accessing this Project."
                )
            if RANKED_QUEUE_CAPABILITY not in caps:
                return (
                    f"qexp Project requires capability {RANKED_QUEUE_CAPABILITY!r} "
                    f"(found required_capabilities={caps!r}); ordinary readers/writers cannot access un-activated "
                    "cursor_v1 Projects. Wait for automatic peer activation or run "
                    "`qexp admin upgrade advance --project PATH --enable-ranked-queue`."
                )
    return (
        f"Unsupported qexp schema {detected!r}; expected schema {PROJECT_FORMAT_VERSION}. "
        "Wait for automatic peer activation or run "
        "`qexp admin upgrade advance --project PATH --enable-ranked-queue`."
    )


class UnsupportedFormatError(RuntimeError):
    def __init__(self, detected: object, *, message: str | None = None):
        self.detected = detected
        super().__init__(_format_unsupported_message(detected, message=message))


def project_id(shared_root: Path) -> str:
    """Return the deterministic 16-hex identifier derived from the shared root path."""
    return hashlib.sha256(str(shared_root).encode()).hexdigest()[:16]


def schema_version_path(cfg: object) -> Path:
    return shared_paths(cfg.shared_root)["schema"] / "version.json"


def _schema_version(value: dict[str, Any]) -> int | None:
    schema = value.get("schema")
    if not isinstance(schema, dict) or schema.get("version") is None:
        raise UnsupportedFormatError(None)
    return schema["version"]


def read_schema_version(cfg: object) -> int | None:
    path = schema_version_path(cfg)
    if not path.exists():
        return None
    return _schema_version(read_json(path))


def read_project_schema(cfg: object) -> dict[str, Any]:
    """Read raw schema dict from schema/version.json with bounded I/O."""
    try:
        schema = read_json_limited(
            schema_version_path(cfg),
            max_bytes=65536,
            record_type="Project schema",
        ).get("schema")
    except FileNotFoundError as exc:
        raise UnsupportedFormatError(None) from exc
    except (ValueError, RuntimeError) as exc:
        raise UnsupportedFormatError(f"unreadable schema: {exc}") from exc
    if not isinstance(schema, dict):
        raise UnsupportedFormatError(None)
    return schema


def read_project_required_capabilities(cfg: object) -> frozenset[str]:
    """Return the validated required_capabilities set for an admitted Project."""
    schema = read_project_schema(cfg)
    validate_project_schema(schema)
    return frozenset(schema.get("required_capabilities", []))


def is_ranked_queue_project(cfg: object) -> bool:
    """Return True iff the Project is an admitted ranked-queue-v1 Project."""
    try:
        return RANKED_QUEUE_CAPABILITY in read_project_required_capabilities(cfg)
    except UnsupportedFormatError:
        return False


def is_ranked_queue_activating(cfg: object) -> bool:
    """Return True iff the Project currently carries the ranked-queue-activating-v1 fence."""
    try:
        schema = read_project_schema(cfg)
    except UnsupportedFormatError:
        return False
    caps = schema.get("required_capabilities", [])
    return isinstance(caps, list) and RANKED_QUEUE_ACTIVATING_FENCE in caps


def project_scheduling_model(cfg: object) -> str:
    """Return 'ranked_queue_v1' or 'cursor_v1' after validating the Project schema."""
    caps = read_project_required_capabilities(cfg)
    return "ranked_queue_v1" if RANKED_QUEUE_CAPABILITY in caps else "cursor_v1"


def validate_project_schema_for_activation(schema: object) -> str:
    """Validate schema/version.json for exclusive activation/recovery.

    Returns one of:
      - 'legacy': neither ranked-queue capability nor activating fence
      - 'activating': ranked-queue-activating-v1 fence present (without ranked-queue-v1)
      - 'ranked': ranked-queue-v1 capability present (without activating fence)
    Raises UnsupportedFormatError for contradictory or unsupported capability sets.
    """
    if not isinstance(schema, dict):
        raise UnsupportedFormatError(None)
    version = schema.get("version")
    if type(version) is not int or version != PROJECT_FORMAT_VERSION:
        raise UnsupportedFormatError(version)
    caps = schema.get("required_capabilities", [])
    if (
        set(schema) - {"name", "version", "minimum_reader_version", "created_at", "required_capabilities"}
        or schema.get("name") != "qexp-runtime"
        or type(schema.get("minimum_reader_version")) is not int
        or schema["minimum_reader_version"] != PROJECT_FORMAT_VERSION
        or not isinstance(caps, list)
        or not all(isinstance(item, str) for item in caps)
        or len(set(caps)) != len(caps)
        or (TASK_EVENTS_CAPABILITY in caps and LEGACY_TASK_EVENTS_CAPABILITY in caps)
        or not isinstance(schema.get("created_at"), str)
    ):
        raise UnsupportedFormatError(schema)
    try:
        if datetime.fromisoformat(schema["created_at"]).utcoffset() is None:
            raise ValueError
    except (ValueError, OverflowError) as exc:
        raise UnsupportedFormatError(schema) from exc
    has_activating = RANKED_QUEUE_ACTIVATING_FENCE in caps
    has_ranked = RANKED_QUEUE_CAPABILITY in caps
    if has_activating and has_ranked:
        raise UnsupportedFormatError(schema)
    allowed = SUPPORTED_REQUIRED_CAPABILITIES | {RANKED_QUEUE_ACTIVATING_FENCE, LEGACY_TASK_EVENTS_CAPABILITY}
    if not set(caps) <= allowed:
        raise UnsupportedFormatError(schema)
    if has_activating:
        return "activating"
    if has_ranked:
        return "ranked"
    return "legacy"


def validate_ranked_activation_schema(schema: dict[str, Any]) -> str:
    """QQTOOLS-COMPAT-0039: automatic ranked activation cannot authorize observation cutover."""
    state = validate_project_schema_for_activation(schema)
    if TASK_EVENTS_CAPABILITY not in schema.get("required_capabilities", []):
        raise UnsupportedFormatError(
            schema,
            message="Stop all agents and run `qexp admin upgrade advance --enable-task-events-v2` before ranked activation.",
        )
    return state


def validate_project_format(cfg: object) -> dict[str, Any]:
    schema = read_project_schema(cfg)
    validate_project_schema(schema)
    return schema


def classify_project_activation_state(cfg: object) -> str:
    """Read and classify schema/version.json for exclusive activation/recovery."""
    return validate_ranked_activation_schema(read_project_schema(cfg))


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
        or not is_supported_required_capabilities(schema.get("required_capabilities", []))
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
