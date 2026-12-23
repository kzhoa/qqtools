"""Pure shared internal primitives and constants for ``qqtools.plugins.qexp.project``.

100% pure L1 internal helper module: zero ``os`` / filesystem I/O, zero lock ranks,
and zero stateful project imports so both Tier 0–3C modules and Tier 3D-0
``_group_control_types`` can import it safely.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Final, NoReturn

from .. import kernel
from .events import ProjectReasonCode, project_reason

CAS_ENVELOPE_OVERHEAD_BYTES: Final[int] = 384
DECISION_INDEX_PAGE_MAX_BYTES: Final[int] = 16_384
DECISION_INDEX_KIND: Final[str] = "tx_decisions_index_page"
MAX_PLAN_RETRIES: Final[int] = 3
ACTOR_KEYS: Final[frozenset[str]] = frozenset({"principal", "machine_name", "runtime_id"})
PAGES_REF_RE: Final[re.Pattern[str]] = re.compile(r"^pages/[A-Za-z0-9._-]+\Z", re.ASCII)
TASK_PAGE_ENVELOPE_KEYS: Final[frozenset[str]] = frozenset(
    {"schema_format", "kind", "task_id", "page_index", "prev_page", "items"}
)
TASK_PAGE_PREV_KEYS: Final[frozenset[str]] = frozenset({"page_ref", "page_index", "digest"})


def empty_mapping() -> Mapping[str, Any]:
    """Return an empty immutable mapping for dataclass default factories."""
    return MappingProxyType({})


def fail_closed(
    code: str,
    message: str,
    reason: ProjectReasonCode = ProjectReasonCode.INVARIANT_VIOLATION,
) -> NoReturn:
    """Raise ``FailClosedError`` tagged with a ``project`` reason reference."""
    raise kernel.FailClosedError(code, message, reason=project_reason(reason))


def require_type(
    name: str,
    value: object,
    expected: type[Any],
    *,
    optional: bool = False,
) -> None:
    """Strictly check exact runtime type (no subclass coercion)."""
    if optional and value is None:
        return
    if type(value) is not expected:
        raise kernel.ValidationError(
            f"invalid_{name}",
            f"{name} must be {expected.__name__}, got {type(value).__name__}.",
        )


def normalize_utc_pair(value: datetime | str | None, name: str = "updated_at") -> tuple[datetime, str]:
    """Parse and normalize a strict UTC ``datetime`` or ISO-8601 UTC string into ``(datetime, str)``."""
    if value is None:
        dt = datetime.now(timezone.utc).replace(microsecond=0)
        return dt, kernel.format_utc_seconds(dt)
    if type(value) is datetime and value.tzinfo is timezone.utc:
        dt = value.replace(microsecond=0)
        return dt, kernel.format_utc_seconds(dt)
    if type(value) is str and kernel.is_valid_utc_timestamp(value):
        return kernel.parse_utc_strict(value), value
    raise kernel.ValidationError(
        f"invalid_{name}",
        f"{name} must be strict UTC datetime or ISO-8601 str, got {value!r}.",
    )


def normalize_utc(value: datetime | str | None, name: str = "updated_at") -> str:
    """Normalize a strict UTC ``datetime``, ISO-8601 UTC string, or ``None`` to an ISO-8601 UTC string."""
    if type(value) is str and kernel.is_valid_utc_timestamp(value):
        return value
    return normalize_utc_pair(value, name)[1]


def freeze_json(value: object, name: str, *, sort_keys: bool = True) -> Any:
    """Recursively freeze a strict JSON-compatible value into immutable containers."""
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise kernel.ValidationError(f"invalid_{name}", f"{name} keys must be strings.")
        items = sorted(value.items()) if sort_keys else value.items()
        return MappingProxyType({key: freeze_json(item, f"{name}.{key}", sort_keys=sort_keys) for key, item in items})
    if type(value) in (list, tuple):
        return tuple(freeze_json(item, f"{name}[]", sort_keys=sort_keys) for item in value)
    raise kernel.ValidationError(f"invalid_{name}", f"{name} contains non-JSON value: {type(value).__name__}.")


def thaw_json(value: object) -> Any:
    """Recursively thaw frozen JSON containers back into plain ``dict`` / ``list`` objects."""
    if isinstance(value, Mapping):
        return {key: thaw_json(item) for key, item in value.items()}
    if type(value) is tuple:
        return [thaw_json(item) for item in value]
    return value


__all__ = (
    "ACTOR_KEYS",
    "CAS_ENVELOPE_OVERHEAD_BYTES",
    "DECISION_INDEX_KIND",
    "DECISION_INDEX_PAGE_MAX_BYTES",
    "MAX_PLAN_RETRIES",
    "PAGES_REF_RE",
    "TASK_PAGE_ENVELOPE_KEYS",
    "TASK_PAGE_PREV_KEYS",
    "empty_mapping",
    "fail_closed",
    "freeze_json",
    "normalize_utc",
    "normalize_utc_pair",
    "require_type",
    "thaw_json",
)
