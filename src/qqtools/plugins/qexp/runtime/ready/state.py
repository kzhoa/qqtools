"""Durable ready-index state, initialization, and writer compatibility gates."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

from ..locks import exclusive
from ..paths import ready_state_path, shared_paths
from ..records import utc_now
from ..store import atomic_replace, check_mutation_fence, read_json
from .diagnostics import (
    MAX_REASONS,
    InvalidReasonList,
    ReadyDiagnostic,
    diagnostic,
    exception_fields,
    safe_reason_view,
    serialize_reason,
)

READY_WRITER_CAPABILITY = "ready-v2"
CURRENT_READY_WRITER_CAPABILITY = READY_WRITER_CAPABILITY
SUPPORTED_READY_WRITERS = frozenset({READY_WRITER_CAPABILITY})

READY_PROTOCOL_VERSION = 1
ReadyIndexState = Literal["absent", "building", "active", "degraded"]
_LOGGER = logging.getLogger(__name__)


class ReadyWriterError(RuntimeError):
    """The persisted ready state disallows this writer."""


def ensure_ready_layout(cfg: object) -> None:
    """Create the additive ready layout without activating ready-only scheduling."""
    paths = shared_paths(cfg.shared_root)
    for name in (
        "ready",
        "ready_home",
        "ready_shared",
        "ready_catalogs",
        "ready_reservations",
        "ready_cursors",
        "ready_builds",
        "ready_locks",
        "ready_primary",
    ):
        if not paths[name].exists():
            check_mutation_fence(paths[name])
            paths[name].mkdir(parents=True, exist_ok=True)
    path = ready_state_path(cfg.shared_root)
    if not path.exists():
        atomic_replace(
            path,
            {
                "ready_index": {
                    "schema_version": READY_PROTOCOL_VERSION,
                    "state": "absent",
                    "writer_capability": None,
                    "revision": 0,
                    "build": None,
                    "updated_at": utc_now(),
                    "degraded_reasons": [],
                }
            },
        )


def _activate_empty_ready_index(cfg: object, build_id: str) -> None:
    """Activate a new root's provably empty ready projection."""
    from .protocol import PRIMARY_READY_PROTOCOL_VERSION, projection_state_path

    paths = shared_paths(cfg.shared_root)
    if any(paths["tasks"].iterdir()):
        raise RuntimeError("empty ready projection activation requires a root without Tasks.")
    routes = paths["ready_primary"] / "routes"
    if not routes.exists():
        check_mutation_fence(routes)
        routes.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        projection_state_path(cfg),
        {
            "primary_ready_index": {
                "schema_version": PRIMARY_READY_PROTOCOL_VERSION,
                "state": "active",
                "completed_build_id": build_id,
                "updated_at": utc_now(),
            }
        },
    )
    path = ready_state_path(cfg.shared_root)
    value, record = read_state_record(cfg)
    record.update(
        {
            "state": "active",
            "writer_capability": CURRENT_READY_WRITER_CAPABILITY,
            "build": {
                "build_id": build_id,
                "phase": "completed",
                "is_repair": False,
                "watermark": {
                    "page_count": 0,
                    "task_count": 0,
                    "captured_at": utc_now(),
                    "is_complete": True,
                },
                "cursor": {"page": 0, "offset": 0},
                "audit_cursor": {"page": 0, "offset": 0},
                "primary_cursor": {"page": 0, "offset": 0},
                "processed": 0,
                "repaired": 0,
                "stale_removed": 0,
                "started_at": utc_now(),
                "completed_at": utc_now(),
            },
        }
    )
    commit_state_under_lock(path, value, record)


def read_ready_index_state(cfg: object) -> ReadyIndexState:
    """Return the scheduling gate for this project's ready projection."""
    path = ready_state_path(cfg.shared_root)
    try:
        path.stat()
    except FileNotFoundError:
        return "absent"
    except OSError:
        return "degraded"
    try:
        record = read_json(path)["ready_index"]
        current_state = record["state"]
        if record["schema_version"] != READY_PROTOCOL_VERSION:
            return "degraded"
        if current_state not in {"absent", "building", "active", "degraded"}:
            return "degraded"
        if current_state in {"building", "active"} and record.get("writer_capability") not in SUPPORTED_READY_WRITERS:
            return "degraded"
        if not isinstance(record.get("degraded_reasons"), list) or not all(
            isinstance(reason, str) for reason in record["degraded_reasons"]
        ):
            return "degraded"
        return current_state
    except (KeyError, OSError, TypeError, ValueError):
        return "degraded"


def state_lock_path(cfg: object) -> Path:
    """Return the ready-index state lock path without acquiring it."""
    return shared_paths(cfg.shared_root)["ready_locks"] / "state.lock"


def read_state_record(cfg: object) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read and validate the ready-index state record without acquiring its lock."""
    value = read_json(ready_state_path(cfg.shared_root))
    record = value.get("ready_index") if isinstance(value, dict) else None
    if not isinstance(record, dict) or not isinstance(record.get("writer_capability"), (str, type(None))):
        raise ValueError("ready index state is malformed.")
    if type(record.get("schema_version")) is not int or record["schema_version"] != READY_PROTOCOL_VERSION:
        raise ValueError("ready index state schema is unsupported.")
    if record.get("state") not in {"absent", "building", "active", "degraded"}:
        raise ValueError("ready index state is invalid.")
    if not {"writer_capability", "revision", "build", "degraded_reasons"}.issubset(record):
        raise ValueError("ready index state is incomplete.")
    if not isinstance(record["degraded_reasons"], list) or not all(
        isinstance(reason, str) for reason in record["degraded_reasons"]
    ):
        raise InvalidReasonList("ready index degraded reasons are invalid.")
    if type(record["revision"]) is not int or record["revision"] < 0:
        raise ValueError("ready index revision is invalid.")
    return value, record


def read_ready_index_status(cfg: object) -> dict[str, Any]:
    """Return the durable build, cursor, watermark, and degradation status."""
    try:
        _value, record = read_state_record(cfg)
        result = dict(record)
        result["degraded_reasons"] = safe_reason_view(record["degraded_reasons"])
        return result
    except (AttributeError, FileNotFoundError, KeyError, OSError, TypeError, ValueError) as exc:
        return _invalid_status(exc)


def _invalid_status(exc: BaseException) -> dict[str, Any]:
    fields = {
        "stage": "reason_list" if isinstance(exc, InvalidReasonList) else "state_record",
        **exception_fields(exc),
    }
    reason = serialize_reason(_UnobservedConfig(), "ready_state_invalid", diagnostic("state_invalid", **fields))
    return {
        "schema_version": READY_PROTOCOL_VERSION,
        "state": "degraded",
        "writer_capability": None,
        "revision": 0,
        "build": None,
        "degraded_reasons": [reason],
        "updated_at": None,
    }


class _UnobservedConfig:
    machine_name = "unobserved"
    reader_version = "unobserved"


def commit_state_under_lock(path: Path, value: dict[str, Any], record: dict[str, Any]) -> None:
    """Commit a state record while the caller holds the ready state lock."""
    record["revision"] += 1
    record["updated_at"] = utc_now()
    atomic_replace(path, value)


def assert_ready_writer_compatible(
    cfg: object,
    writer_capability: str | None = CURRENT_READY_WRITER_CAPABILITY,
    *,
    require_schema_gate: bool = True,
    allow_absent: bool = False,
) -> None:
    """Validate the root writer fence and the current ready-index writer."""
    from ..locks import is_schema_writer_lock_held
    from ..project_format import validate_project_format

    if writer_capability == CURRENT_READY_WRITER_CAPABILITY and not allow_absent and is_schema_writer_lock_held(cfg):
        return
    if require_schema_gate:
        validate_project_format(cfg)
    try:
        _value, record = read_state_record(cfg)
    except FileNotFoundError as exc:
        raise ReadyWriterError("ready-v2 writer floor has no ready state; Task mutation is disabled.") from exc
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ReadyWriterError("ready index state is invalid; Task mutation is disabled.") from exc
    required = record.get("writer_capability")
    if record["state"] == "absent":
        if allow_absent and (required is None or required == CURRENT_READY_WRITER_CAPABILITY):
            if writer_capability != CURRENT_READY_WRITER_CAPABILITY:
                raise ReadyWriterError(
                    f"Project requires writer capability {CURRENT_READY_WRITER_CAPABILITY!r}. "
                    f"{ready_state_path(cfg.shared_root)} declares {required!r}; writer declared {writer_capability!r}."
                )
            return
        raise ReadyWriterError("ready-v2 writer floor has no ready state; Task mutation is disabled.")
    if writer_capability != CURRENT_READY_WRITER_CAPABILITY or required != CURRENT_READY_WRITER_CAPABILITY:
        raise ReadyWriterError(
            f"Project requires writer capability {CURRENT_READY_WRITER_CAPABILITY!r}. {ready_state_path(cfg.shared_root)} "
            f"declares {required!r}; writer declared {writer_capability!r}."
        )


def mark_ready_index_degraded(cfg: object, reason: ReadyDiagnostic) -> None:
    """Fail closed after detecting a corrupt active projection."""
    if not isinstance(reason, ReadyDiagnostic):
        raise TypeError("ready-index degradation requires a typed diagnostic")
    path = ready_state_path(cfg.shared_root)
    descriptor = None
    try:
        from ..maintenance_outbox import activate_work, prepare_target_work

        descriptor = prepare_target_work(
            cfg,
            kind="ready_index",
            target_id="project",
            phase="damage_repair",
            cursor={"mode": "build"},
        )
    except (AttributeError, FileNotFoundError, KeyError, OSError, TypeError, ValueError):
        descriptor = None
    try:
        with exclusive(state_lock_path(cfg)):
            value, record = read_state_record(cfg)
            degrade_state_record(record, reason, cfg=cfg)
            commit_state_under_lock(path, value, record)
    except (AttributeError, FileNotFoundError, KeyError, OSError, TypeError, ValueError):
        return
    if descriptor is not None:
        try:
            from ..maintenance_outbox import activate_work, update_work

            descriptor = update_work(
                cfg,
                kind="ready_index",
                target_id="project",
                work_generation=descriptor["identity"]["work_generation"],
                state="pending",
                phase="damage_repair",
                cursor={"mode": "build"},
                meaningful_progress=True,
                publish_activation=False,
            )
            activate_work(cfg, descriptor)
        except (AttributeError, FileNotFoundError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            # The ready gate remains the safety boundary when activation is
            # unavailable; the descriptor remains durable for recovery.
            return


def degrade_state_record(record: dict[str, Any], reason: ReadyDiagnostic, *, cfg: object) -> None:
    """Set a state record to degraded without writing it."""
    if not isinstance(reason, ReadyDiagnostic):
        raise TypeError("ready-index degradation requires a typed diagnostic")
    reasons = record.get("degraded_reasons", [])
    if not isinstance(reasons, list) or not all(isinstance(item, str) for item in reasons):
        raise ValueError("ready index degraded reasons are invalid.")
    encoded_reason = serialize_reason(cfg, _prefix_for(reason), reason)
    if encoded_reason in reasons:
        pass
    elif len(reasons) < MAX_REASONS:
        reasons.append(encoded_reason)
    else:
        _LOGGER.warning("reason_limit_reached omitted_count=1")
    record["state"] = "degraded"
    record["degraded_reasons"] = reasons


def _prefix_for(reason: ReadyDiagnostic) -> str:
    from .diagnostics import _PREFIX_REASONS

    for prefix, codes in _PREFIX_REASONS.items():
        if reason.reason_code in codes:
            return prefix
    raise ValueError(f"no ready diagnostic prefix for {reason.reason_code!r}")
