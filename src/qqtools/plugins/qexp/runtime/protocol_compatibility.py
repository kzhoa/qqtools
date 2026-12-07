"""Compatibility interpretation for existing qexp authority protocols.

This module owns policy only: it performs no storage mutation or lock acquisition.
Callers read durable evidence under their existing fences. Projection state cannot
lower the floor derived from schema and namespace activation records.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

COMPACT_TASK_ID_CAPABILITY = "compact_task_id_v1"
TASK_ID_MIGRATION_FENCE = "task_id_v140_migrating"
DASHBOARD_CAPABILITY = "task_observation_dashboard_v1"
DASHBOARD_MIGRATION_FENCE = "task_observation_dashboard_migrating"
STANDARD_ATTEMPT_LOGS_CAPABILITY = "standard-attempt-logs-v1"
CPU_LANE_CAPABILITY = "cpu-lane-v1"
TASK_DEPENDENCIES_CAPABILITY = "task-dependencies-v1"
TASK_DEPENDENCIES_V2_CAPABILITY = "task-dependencies-v2"
GROUP_READY_MEMBERS_CAPABILITY = "group-ready-members-v1"
LOCAL_RECOVERY_CAPABILITY = "local-recovery-v1"
GROUP_AUTHORITY_CAPABILITY = "group-authority-v2"
GROUP_SERVICE_CAPABILITY = "group-service-v1"
GROUP_WORKING_SET_CAPABILITY = "group-working-set-v1"
IDLE_JOB_ACTIVATION_WRITERS_CAPABILITY = "idle-job-activation-writers-v1"
READY_WRITER_CAPABILITY = "ready-v1"
CURRENT_READY_WRITER_CAPABILITY = "ready-v2"
OBSERVATION_CAPABILITY = "task-observation-v1"
SUBMISSION_GROUP_PUBLICATION_CAPABILITY = "submission-group-publication-v1"
REGISTRATION_REPLACEMENT_CAPABILITY = "registration-replacement-v1"
SUPPORTED_READY_WRITERS = frozenset({READY_WRITER_CAPABILITY, CURRENT_READY_WRITER_CAPABILITY})
SUPPORTED_REQUIRED_CAPABILITIES = frozenset(
    {
        COMPACT_TASK_ID_CAPABILITY,
        DASHBOARD_CAPABILITY,
        CPU_LANE_CAPABILITY,
        STANDARD_ATTEMPT_LOGS_CAPABILITY,
        TASK_DEPENDENCIES_CAPABILITY,
        TASK_DEPENDENCIES_V2_CAPABILITY,
        GROUP_READY_MEMBERS_CAPABILITY,
        LOCAL_RECOVERY_CAPABILITY,
        GROUP_AUTHORITY_CAPABILITY,
        GROUP_SERVICE_CAPABILITY,
        GROUP_WORKING_SET_CAPABILITY,
        IDLE_JOB_ACTIVATION_WRITERS_CAPABILITY,
        OBSERVATION_CAPABILITY,
        SUBMISSION_GROUP_PUBLICATION_CAPABILITY,
        REGISTRATION_REPLACEMENT_CAPABILITY,
    }
)


def minimum_ready_writer(schema: dict[str, Any], *, has_group_cutover: bool) -> str:
    """Resolve the monotonic writer floor from authoritative activation evidence."""
    if (
        CURRENT_READY_WRITER_CAPABILITY in schema.get("writer_capabilities", [])
        or GROUP_AUTHORITY_CAPABILITY in schema.get("required_capabilities", [])
        or has_group_cutover
    ):
        return CURRENT_READY_WRITER_CAPABILITY
    return READY_WRITER_CAPABILITY


def snapshot_digest(value: object) -> str:
    """Fingerprint an exact observed record for audit and repair freshness."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def manifest_schema_digest(schema: dict[str, Any]) -> str:
    """Fingerprint base schema without independently fenced recovery extensions.

    Audit evidence and repair plans still fingerprint the full version record.
    The terminal metadata manifest accepts only these named later capabilities.
    """
    record = schema.get("schema")
    if not isinstance(record, dict):
        return snapshot_digest(schema)
    record = dict(record)
    capabilities = record.get("required_capabilities")
    if isinstance(capabilities, list):
        record["required_capabilities"] = [
            item
            for item in capabilities
            if item
            not in {
                COMPACT_TASK_ID_CAPABILITY,
                DASHBOARD_CAPABILITY,
                STANDARD_ATTEMPT_LOGS_CAPABILITY,
                LOCAL_RECOVERY_CAPABILITY,
                GROUP_AUTHORITY_CAPABILITY,
                GROUP_SERVICE_CAPABILITY,
                GROUP_WORKING_SET_CAPABILITY,
                IDLE_JOB_ACTIVATION_WRITERS_CAPABILITY,
                OBSERVATION_CAPABILITY,
                SUBMISSION_GROUP_PUBLICATION_CAPABILITY,
                REGISTRATION_REPLACEMENT_CAPABILITY,
                TASK_DEPENDENCIES_V2_CAPABILITY,
            }
        ]
    writers = record.get("writer_capabilities")
    if isinstance(writers, list):
        record["writer_capabilities"] = [item for item in writers if item != CURRENT_READY_WRITER_CAPABILITY]
    return snapshot_digest({**schema, "schema": record})


def matches_terminal_manifest_schema(schema: dict[str, Any], fingerprint: object) -> bool:
    """Recognize current metadata and the exact released bootstrap ordering."""
    return fingerprint == manifest_schema_digest(schema) or matches_released_bootstrap_schema(schema, fingerprint)


def matches_released_bootstrap_schema(schema: dict[str, Any], fingerprint: object) -> bool:
    """Recognize the released initializer before its later ready-v1 bootstrap."""
    record = schema.get("schema")
    if not isinstance(record, dict):
        return False
    writers = record.get("writer_capabilities")
    if not isinstance(writers, list) or [item for item in writers if item != CURRENT_READY_WRITER_CAPABILITY] != [
        READY_WRITER_CAPABILITY
    ]:
        return False
    original = {key: value for key, value in record.items() if key != "writer_capabilities"}
    return fingerprint == manifest_schema_digest({**schema, "schema": original})


def _version_tuple(value: object) -> tuple[int, ...] | None:
    if not isinstance(value, str):
        return None
    pieces = value.split(".")
    if not pieces or any(not piece.isdecimal() for piece in pieces):
        return None
    return tuple(int(piece) for piece in pieces)


def meets_writer_floor(value: object, minimum: str) -> bool:
    candidate = _version_tuple(value)
    floor = _version_tuple(minimum)
    return candidate is not None and floor is not None and candidate >= floor
