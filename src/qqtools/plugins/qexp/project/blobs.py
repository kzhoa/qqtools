"""Content-addressed immutable JSON blob store with closed-audit GC safety.

Delegates physical storage, canonical JSON encoding, ``EEXIST`` ``os.utime`` refresh,
and inode-checked unlinking to ``storage.BlobStore`` and ``storage.DurableStore``.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, Final, Literal

from ..kernel import Digest, FailClosedError, ReasonRef, ValidationError, is_valid_utc_timestamp, require_strict_int
from ..storage import (
    BlobCorruptionError,
    BlobRef,
    BlobStore,
    DirectoryStamp,
    DurableStore,
    InvalidFileTypeError,
    MutationFence,
    RecordSizeError,
    StrictJsonError,
    SymlinkRejectedError,
    canonical_json_digest,
    check_io_boundary,
    directory_stamp,
    fenced_mutations,
    open_directory_nofollow,
)
from .events import ProjectReasonCode, project_reason
from .layout import BLOB_MAX_BYTES, ProjectLayout
from .locks import ProjectLockManager

MAX_BLOB_BYTES: Final[int] = BLOB_MAX_BYTES
_BLOB_REF_RE: Final[re.Pattern[str]] = re.compile(r"^blobs/([0-9a-f]{64})\.json\Z", re.ASCII)

BlobGcStatus = Literal["deleted", "refused", "already_missing"]


def format_blob_ref(digest: Digest | str) -> str:
    """Return canonical relative reference ``blobs/<64hex>.json`` for ``digest``."""
    checked = digest if type(digest) is Digest else Digest(digest)
    return f"blobs/{checked.value}.json"


def parse_blob_ref(blob_ref: str | Digest) -> Digest:
    """Validate and extract the SHA-256 ``Digest`` from ``blobs/<64hex>.json`` or ``Digest``."""
    if type(blob_ref) is Digest:
        return blob_ref
    if type(blob_ref) is not str:
        raise ValidationError("invalid_blob_ref", f"blob_ref must be str or Digest, got {type(blob_ref).__name__}.")
    if "\x00" in blob_ref or ".." in blob_ref:
        raise ValidationError("invalid_blob_ref", f"Unsafe blob reference rejected: {blob_ref!r}.")
    match = _BLOB_REF_RE.fullmatch(blob_ref)
    if match is None:
        raise ValidationError("invalid_blob_ref", f"Expected 'blobs/<64hex>.json', got {blob_ref!r}.")
    return Digest(match.group(1))


def _coerce_expected_stat(expected_stat: tuple[int, int, int] | os.stat_result) -> tuple[int, int, int]:
    if isinstance(expected_stat, os.stat_result):
        return (expected_stat.st_dev, expected_stat.st_ino, expected_stat.st_ctime_ns)
    if type(expected_stat) is tuple and len(expected_stat) == 3:
        dev, ino, ctime_ns = expected_stat
        return (
            require_strict_int(dev, "expected_stat.dev", min_value=0),
            require_strict_int(ino, "expected_stat.ino", min_value=0),
            require_strict_int(ctime_ns, "expected_stat.ctime_ns", min_value=0),
        )
    raise ValidationError(
        "invalid_expected_stat",
        "expected_stat must be os.stat_result or (dev, ino, ctime_ns) tuple.",
    )


@dataclass(frozen=True, slots=True)
class ClosedAuditProof:
    """Evidence captured by a closed audit proving target digests were unreferenced."""

    audit_id: str
    captured_at: str
    submissions_dir_stamp: DirectoryStamp
    unreferenced_digests: frozenset[Digest]

    def __post_init__(self) -> None:
        if type(self.audit_id) is not str or not self.audit_id:
            raise ValidationError("invalid_audit_id", "audit_id must be a non-empty str.")
        if not is_valid_utc_timestamp(self.captured_at):
            raise ValidationError("invalid_captured_at", f"captured_at must be strict UTC: {self.captured_at!r}.")
        if type(self.submissions_dir_stamp) is not DirectoryStamp:
            raise ValidationError(
                "invalid_submissions_dir_stamp",
                "submissions_dir_stamp must be a DirectoryStamp.",
            )
        if type(self.unreferenced_digests) is not frozenset or any(
            type(item) is not Digest for item in self.unreferenced_digests
        ):
            raise ValidationError(
                "invalid_unreferenced_digests",
                "unreferenced_digests must be a frozenset of Digest.",
            )


@dataclass(frozen=True, slots=True)
class BlobGcOutcome:
    """Result returned by ``ProjectBlobStore.gc_unreferenced_blob``."""

    status: BlobGcStatus
    blob_ref: str
    reason: ReasonRef | None = None


class ProjectBlobStore:
    """Shared ``blobs/<sha256>.json`` store capped at 1 MiB with lock-serialized GC."""

    def __init__(
        self,
        layout: ProjectLayout,
        *,
        storage: DurableStore,
        locks: ProjectLockManager | None = None,
    ) -> None:
        if type(layout) is not ProjectLayout:
            raise ValidationError("invalid_layout", f"layout must be ProjectLayout, got {type(layout).__name__}.")
        if not isinstance(storage, DurableStore):
            raise ValidationError("invalid_storage", f"storage must be DurableStore, got {type(storage).__name__}.")
        self._layout: ProjectLayout = layout
        self._storage: DurableStore = storage
        self._locks: ProjectLockManager = locks if locks is not None else ProjectLockManager(layout)
        self._blobs: BlobStore = BlobStore(
            layout.blobs_dir,
            staging_dir=layout.tmp_dir,
            max_bytes=MAX_BLOB_BYTES,
        )

    def _is_schema_held(self) -> str | None:
        canonical = self._locks.schema_key().canonical_path
        for held_key, mode in self._locks.held_locks():
            if held_key.domain == "shared" and held_key.canonical_path == canonical:
                return mode
        return None

    def put_json(
        self,
        payload: Mapping[str, Any],
        *,
        mutation_fence: MutationFence | None = None,
    ) -> BlobRef:
        """Persist canonical JSON under ``SCHEMA(10, SH)`` (refreshes ``utime`` on ``EEXIST``)."""
        if not isinstance(payload, Mapping):
            raise ValidationError("invalid_blob_payload", f"payload must be a Mapping, got {type(payload).__name__}.")
        schema_key = self._locks.schema_key()
        with fenced_mutations(mutation_fence), ExitStack() as stack:
            if self._is_schema_held() is None:
                acq = stack.enter_context(self._locks.shared(schema_key, create=False))
                if not acq.acquired:
                    raise FailClosedError(
                        "schema_lock_unavailable",
                        f"Cannot acquire shared schema lock ({acq.reason}): {schema_key.path}",
                        reason=project_reason(ProjectReasonCode.LOCK_CONTENDED),
                    )
            self._storage.ensure_directory(self._layout.tmp_dir, mode=0o755)
            return self._blobs.put_json(payload)

    def read_json(
        self,
        blob_ref: str | Digest,
        *,
        expected_digest: Digest | None = None,
    ) -> Mapping[str, Any]:
        """Read and verify a JSON blob under ``read_only_guard()`` (zero writes or lock creation)."""
        digest = parse_blob_ref(blob_ref)
        if expected_digest is not None:
            if type(expected_digest) is not Digest:
                raise ValidationError(
                    "invalid_expected_digest",
                    f"expected_digest must be Digest or None, got {type(expected_digest).__name__}.",
                )
            if expected_digest != digest:
                raise FailClosedError(
                    "blob_digest_mismatch",
                    f"Blob ref digest {digest.value} does not match expected {expected_digest.value}.",
                    reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
                )
        try:
            decoded = self._blobs.get_json(digest.value)
        except (BlobCorruptionError, StrictJsonError, RecordSizeError) as exc:
            raise FailClosedError(
                "blob_corrupt_or_mismatch",
                f"Blob {format_blob_ref(digest)} failed integrity validation: {exc}",
                reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
            ) from exc
        if Digest(canonical_json_digest(decoded)) != digest:
            raise FailClosedError(
                "blob_digest_mismatch",
                f"Blob {format_blob_ref(digest)} decoded payload digest does not match filename.",
                reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
            )
        return decoded

    def stat_blob(self, blob_ref: str | Digest) -> os.stat_result | None:
        """Read-only ``os.lstat`` via anchored ``dir_fd`` for closed-audit evidence capture."""
        digest = parse_blob_ref(blob_ref)
        blob_path = self._layout.blob_file(digest)
        check_io_boundary(blob_path)
        try:
            with open_directory_nofollow(self._layout.blobs_dir) as dir_fd:
                try:
                    st = os.lstat(blob_path.name, dir_fd=dir_fd)
                except FileNotFoundError:
                    return None
        except FileNotFoundError:
            return None
        if stat.S_ISLNK(st.st_mode):
            raise SymlinkRejectedError(f"symlink rejected for blob: {blob_path}")
        if not stat.S_ISREG(st.st_mode):
            raise InvalidFileTypeError(f"blob target is not a regular file: {blob_path}")
        return st

    def _refuse(self, blob_ref: str) -> BlobGcOutcome:
        return BlobGcOutcome(
            status="refused",
            blob_ref=blob_ref,
            reason=project_reason(ProjectReasonCode.BLOB_GC_REFUSED),
        )

    def gc_unreferenced_blob(
        self,
        blob_ref: str | Digest,
        *,
        audit_proof: ClosedAuditProof,
        expected_stat: tuple[int, int, int] | os.stat_result,
        expected_submissions_dir_stamp: DirectoryStamp,
        mutation_fence: MutationFence | None = None,
    ) -> BlobGcOutcome:
        """Delete an unreferenced blob under ``SCHEMA(10, EX)`` after re-verifying closed-audit evidence."""
        digest = parse_blob_ref(blob_ref)
        ref_str = format_blob_ref(digest)
        if type(audit_proof) is not ClosedAuditProof:
            raise ValidationError("invalid_audit_proof", "audit_proof must be ClosedAuditProof.")
        if type(expected_submissions_dir_stamp) is not DirectoryStamp:
            raise ValidationError(
                "invalid_submissions_dir_stamp",
                "expected_submissions_dir_stamp must be DirectoryStamp.",
            )
        exp_stat = _coerce_expected_stat(expected_stat)
        schema_key = self._locks.schema_key()
        with fenced_mutations(mutation_fence), ExitStack() as stack:
            if self._is_schema_held() is None:
                acq = stack.enter_context(self._locks.exclusive(schema_key, create=False))
                if not acq.acquired:
                    raise FailClosedError(
                        "schema_lock_unavailable",
                        f"Cannot acquire exclusive schema lock ({acq.reason}): {schema_key.path}",
                        reason=project_reason(ProjectReasonCode.LOCK_CONTENDED),
                    )
            else:
                self._locks.assert_held(schema_key, min_mode="exclusive")
            if digest not in audit_proof.unreferenced_digests:
                return self._refuse(ref_str)
            if audit_proof.submissions_dir_stamp != expected_submissions_dir_stamp:
                return self._refuse(ref_str)
            try:
                current_sub_stamp = directory_stamp(self._layout.submissions_dir)
            except FileNotFoundError:
                return self._refuse(ref_str)
            if current_sub_stamp != expected_submissions_dir_stamp:
                return self._refuse(ref_str)
            current_stat = self.stat_blob(digest)
            if current_stat is None:
                return BlobGcOutcome(status="already_missing", blob_ref=ref_str)
            actual_tuple = (current_stat.st_dev, current_stat.st_ino, current_stat.st_ctime_ns)
            if actual_tuple != exp_stat:
                return self._refuse(ref_str)
            deleted = self._storage.unlink_if_same_inode(
                self._layout.blob_file(digest),
                exp_stat[0],
                exp_stat[1],
                sync_parent=True,
            )
            return BlobGcOutcome(status="deleted" if deleted else "already_missing", blob_ref=ref_str)


__all__ = (
    "MAX_BLOB_BYTES",
    "BlobGcOutcome",
    "BlobGcStatus",
    "ClosedAuditProof",
    "ProjectBlobStore",
    "format_blob_ref",
    "parse_blob_ref",
)
