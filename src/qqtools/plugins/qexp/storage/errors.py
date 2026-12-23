"""Storage exception hierarchy and exact failure-stage classifications."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

AtomicReplaceStage = Literal["pre_replace", "replace_unknown", "post_replace"]
AtomicReplaceOutcome = Literal["not_replaced", "replacement_unknown", "durability_unknown"]

StrictJsonErrorReason = Literal[
    "invalid_utf8",
    "syntax_error",
    "duplicate_key",
    "non_finite_number",
    "max_depth_exceeded",
    "not_json_object",
    "bool_as_int",
    "invalid_number_type",
    "invalid_object_keys",
    "invalid_field_type",
]

_STAGE_TO_OUTCOME: dict[AtomicReplaceStage, AtomicReplaceOutcome] = {
    "pre_replace": "not_replaced",
    "replace_unknown": "replacement_unknown",
    "post_replace": "durability_unknown",
}


class StorageError(Exception):
    """Base exception for all ``storage/`` subsystem failures."""


class StorageConfigurationError(StorageError):
    """Invalid storage or mount configuration (for example, ``EXDEV`` or non-Linux)."""


class MutationFenceError(StorageError):
    """A write/delete was blocked by an active ``MutationFence``."""


class ReadOnlyViolationError(StorageError):
    """A mutating operation was attempted under ``read_only_guard``."""


class IoBoundaryViolationError(StorageError):
    """A read, scan, lock, or write violated ``forbid_root_io_guard``."""

    def __init__(self, path: Path, reason: str, message: str | None = None) -> None:
        self.path: Path = Path(path)
        self.reason: str = reason
        detail = message if message is not None else f"I/O boundary violation for {self.path}: {reason}"
        super().__init__(detail)


class RecordSizeError(StorageError):
    """Encoded or raw record bytes exceeded ``limit_bytes``."""

    def __init__(
        self,
        record_type: str,
        actual_bytes: int,
        limit_bytes: int,
        message: str | None = None,
    ) -> None:
        self.record_type: str = record_type
        self.actual_bytes: int = actual_bytes
        self.limit_bytes: int = limit_bytes
        detail = (
            message
            if message is not None
            else f"{record_type} exceeds size limit: {actual_bytes} > {limit_bytes} bytes"
        )
        super().__init__(detail)


class StrictJsonError(StorageError):
    """Strict JSON decode, encode, or numeric-type validation failure."""

    def __init__(
        self,
        reason: StrictJsonErrorReason,
        record_type: str,
        message: str | None = None,
    ) -> None:
        self.reason: StrictJsonErrorReason = reason
        self.record_type: str = record_type
        detail = message if message is not None else f"{record_type}: strict JSON error ({reason})"
        super().__init__(detail)


class SymlinkRejectedError(StorageError):
    """A symlink was encountered where ``O_NOFOLLOW`` or scanning forbids symlinks."""


class InvalidFileTypeError(StorageError):
    """An entry failed regular-file, directory, ownership, mode, or link-count checks."""


class AlreadyExistsError(StorageError):
    """An exclusive creation target already existed on disk (``EEXIST``)."""


class LockOrderViolationError(StorageError):
    """A lock acquisition violated domain isolation, rank ordering, or non-reentrancy."""


class LockFileReplacedError(StorageError):
    """A lock file's ``(st_dev, st_ino)`` changed after acquiring ``flock``."""


class CellDurabilityError(StorageError):
    """Standalone durability verification (``ensure_file_and_parent_durable``) failed."""


class CausalVerificationIndeterminateError(StorageError):
    """A CAS causal-chain verifier encountered indeterminate I/O state."""


class BlobCorruptionError(StorageError):
    """A content-addressed blob failed SHA-256 verification."""


class JournalCorruptionError(StorageError):
    """A framed journal segment failed framing, CRC32, or floor-integrity checks."""


class OsProbeError(StorageError):
    """An OS identity, namespace, or process-control probe failed or returned invalid data."""


class MountQualificationError(StorageError):
    """A mount qualification probe encountered a protocol or synchronization error."""


class AtomicReplaceError(OSError):
    """Three-stage classification wrapper for atomic file replacement failures."""

    def __init__(
        self,
        stage: AtomicReplaceStage,
        original_exception: OSError,
        message: str | None = None,
    ) -> None:
        if stage not in _STAGE_TO_OUTCOME:
            raise ValueError(f"invalid AtomicReplaceStage: {stage!r}")
        self.stage: AtomicReplaceStage = stage
        self.outcome: AtomicReplaceOutcome = _STAGE_TO_OUTCOME[stage]
        self.original_exception: OSError = original_exception
        detail = (
            message
            if message is not None
            else f"atomic replace failed at {stage} ({self.outcome}): {original_exception}"
        )
        if original_exception.errno is not None:
            super().__init__(
                original_exception.errno,
                detail,
                original_exception.filename,
                None,
                original_exception.filename2,
            )
        else:
            super().__init__(detail)


__all__ = (
    "AlreadyExistsError",
    "AtomicReplaceError",
    "AtomicReplaceOutcome",
    "AtomicReplaceStage",
    "BlobCorruptionError",
    "CausalVerificationIndeterminateError",
    "CellDurabilityError",
    "InvalidFileTypeError",
    "IoBoundaryViolationError",
    "JournalCorruptionError",
    "LockFileReplacedError",
    "LockOrderViolationError",
    "MountQualificationError",
    "MutationFenceError",
    "OsProbeError",
    "ReadOnlyViolationError",
    "RecordSizeError",
    "StorageConfigurationError",
    "StorageError",
    "StrictJsonError",
    "StrictJsonErrorReason",
    "SymlinkRejectedError",
)
