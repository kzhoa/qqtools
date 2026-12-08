"""Explicit user-facing error types for qexp CLI adapter boundaries."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RemediationStep:
    """One concrete recovery action at the CLI boundary."""

    summary: str
    command: str
    safe_auto: bool = False


class CliUsageError(Exception):
    """A user-supplied invocation value is invalid."""

    def __init__(self, message: str, *, code: str = "invalid_argument", remediation: tuple[RemediationStep, ...] = ()):
        super().__init__(message)
        self.code = code
        self.remediation = remediation


class CliOperationalError(Exception):
    """A recognized environmental failure prevented an operation."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "operational_failure",
        next_action: str | None = None,
        cause: str | None = None,
        remediation: tuple[RemediationStep, ...] = (),
    ) -> None:
        super().__init__(message)
        self.code = code
        self.next_action = next_action
        self.cause = cause
        self.remediation = tuple(remediation)


@dataclass(frozen=True, slots=True)
class UserFacingError:
    """One format-independent classification emitted at the CLI boundary."""

    code: str
    message: str
    exit_code: int
    next_action: str | None = None
    cause: str | None = None
    remediation: tuple[RemediationStep, ...] = ()


def classify_cli_error(error: BaseException) -> UserFacingError | None:
    """Classify only explicitly translated CLI errors."""
    if isinstance(error, CliUsageError):
        return UserFacingError(error.code, str(error), 2, remediation=error.remediation)
    if isinstance(error, CliOperationalError):
        return UserFacingError(error.code, str(error), 1, error.next_action, error.cause, error.remediation)
    return None


__all__ = ["CliOperationalError", "CliUsageError", "RemediationStep", "UserFacingError", "classify_cli_error"]
