"""Domain error hierarchy and namespaced reason references for qexp kernel."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

_REASON_NS_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,31}\Z", re.ASCII)
_REASON_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}\Z", re.ASCII)


class AuthorityDomain(StrEnum):
    """Four mutually distinct authority domains in the qexp architecture."""

    MACHINE = "M"
    WORK = "W"
    EXECUTION = "E"
    GOVERNANCE = "G"


@dataclass(frozen=True, slots=True)
class ReasonRef:
    """Namespaced structured reason carrier (replaces any closed global reason enum)."""

    namespace: str
    code: str

    def __post_init__(self) -> None:
        if type(self.namespace) is not str or _REASON_NS_RE.fullmatch(self.namespace) is None:
            raise ValidationError("invalid_reason_namespace", f"Invalid ReasonRef.namespace: {self.namespace!r}")
        if type(self.code) is not str or _REASON_CODE_RE.fullmatch(self.code) is None:
            raise ValidationError("invalid_reason_code", f"Invalid ReasonRef.code: {self.code!r}")

    @property
    def qualified(self) -> str:
        """Return canonical ``<namespace>:<code>`` representation."""
        return f"{self.namespace}:{self.code}"


class QexpError(Exception):
    """Base exception for all qexp domain errors (no CLI exit codes or display copy)."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        domain: AuthorityDomain | None = None,
        reason: ReasonRef | None = None,
        retryable: bool = False,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.domain = domain
        self.reason = reason
        self.retryable = retryable
        self.details: Mapping[str, object] = (
            MappingProxyType(dict(details)) if details is not None else MappingProxyType({})
        )


class ValidationError(QexpError, ValueError):
    """Format, type, range, non-finite float, or bool-as-int contract violation."""


class InvariantViolationError(QexpError):
    """Illegal state edge, fence regression, budget overrun, or contract contradiction."""


class ConflictError(QexpError):
    """CAS contention loss, idempotency semantic conflict, or gather slot conflict."""


class AuthorityStaleError(QexpError):
    """Stale fencing token, expired lease, or mismatched epoch/generation."""


class BudgetExhaustedError(QexpError):
    """Hard WorkBudget ceiling reached."""


class FailClosedError(QexpError):
    """Unverified coverage, unqualified mount, unhealthy clock, or unverifiable launch."""


__all__ = (
    "AuthorityDomain",
    "AuthorityStaleError",
    "BudgetExhaustedError",
    "ConflictError",
    "FailClosedError",
    "InvariantViolationError",
    "QexpError",
    "ReasonRef",
    "ValidationError",
)
