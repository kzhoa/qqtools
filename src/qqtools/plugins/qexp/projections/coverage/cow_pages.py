"""Immutable Copy-on-Write sorted page, 2-level directory, and manifest storage."""

from __future__ import annotations

import os
import re
import secrets
from bisect import bisect_left
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

from ... import kernel
from ... import storage as _storage
from .vector import ProjectionDomain, ProjectionReasonCode, ProjectionUnavailableError

COW_PAGE_SCHEMA_VERSION: Final[int] = 1
COW_PAGE_MAX_BYTES: Final[int] = 57_344
COW_MANIFEST_MAX_BYTES: Final[int] = 65_536
COW_INLINE_PAGE_DIR_LIMIT: Final[int] = 128

_REL_PATH_RE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*\Z", re.ASCII)
COW_CANDIDATE_GEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z", re.ASCII)
COW_CANDIDATE_CURSOR_MAX_BYTES: Final[int] = 512
COW_CANDIDATE_KEY_MAX_BYTES: Final[int] = 512
COW_CANDIDATE_CHECKPOINT_REFS: Final[int] = COW_INLINE_PAGE_DIR_LIMIT
_COW_DIR_NODE_HEADER_RESERVE: Final[int] = 1_024
COW_CANDIDATE_META_KEYS: Final[frozenset[str]] = frozenset(
    (
        "candidate_gen",
        "source_evidence_digest",
        "source_scope_rev",
        "target_rev",
        "page_refs_chain_digest",
        "page_count",
        "entry_count",
    )
)
_ZERO_DIGEST: Final[str] = "0" * 64
_VALID_DOMAINS: Final[frozenset[str]] = frozenset({"ready", "observation", "dependency"})
_VALID_INDEX_MODES: Final[frozenset[str]] = frozenset({"inline", "two_level"})
_ID_FIELDS = ("schema_version", "project_id", "domain", "scope_key", "incarnation")
_COMMON_KEYS = frozenset((*_ID_FIELDS, "min_key", "max_key", "entry_count", "content_digest"))
_PAGE_REF_KEYS = frozenset(("page_path", "page_rev", "min_key", "max_key", "entry_count", "content_digest"))


def effective_remaining_bytes(budget: kernel.WorkBudget) -> int:
    """Return remaining byte allowance bounded by ``budget`` and all ancestor budgets."""
    cur: kernel.WorkBudget | None = budget
    rem = budget.policy.bytes_limit
    while cur is not None:
        snap = cur.snapshot()
        rem = min(rem, cur.policy.bytes_limit - (snap.bytes_consumed + snap.bytes_reserved))
        cur = cur._parent
    return max(0, rem)


def effective_remaining_ops(budget: kernel.WorkBudget) -> int:
    """Return remaining operation allowance bounded by ``budget`` and all ancestor budgets."""
    cur: kernel.WorkBudget | None = budget
    rem = budget.policy.operations_limit
    while cur is not None:
        snap = cur.snapshot()
        rem = min(rem, cur.policy.operations_limit - (snap.operations_consumed + snap.operations_reserved))
        cur = cur._parent
    return max(0, rem)


def _bounded_file_bytes(path: Path, cap: int = COW_PAGE_MAX_BYTES) -> int:
    try:
        return min(cap, max(1, os.stat(path).st_size))
    except OSError:
        return cap


_PAGE_KEYS = _COMMON_KEYS | {"page_rev", "page_index", "entries"}
_DIR_KEYS = _COMMON_KEYS | {"dir_rev", "dir_index", "page_refs"}
_DIR_REF_KEYS = frozenset(("dir_path", "dir_rev", "min_key", "max_key", "entry_count", "page_count", "content_digest"))
_MANIFEST_KEYS = frozenset((*_ID_FIELDS, "rev", "page_index_mode", "page_refs", "page_dir_refs", "content_digest"))
_CANDIDATE_STATE_KEYS = frozenset(
    (
        "candidate_gen",
        "incarnation",
        "target_rev",
        "pages_written",
        "entries_written",
        "source_evidence_digest",
        "source_scope_rev",
        "page_refs_chain_digest",
        "last_max_key",
        "dirs_written",
        "pages_checkpointed",
        "dir_refs_chain_digest",
        "scan_cursor",
        "manifest_path",
        "manifest_digest",
    )
)
_READ_ERRORS = (_storage.RecordSizeError, _storage.SymlinkRejectedError, _storage.InvalidFileTypeError, OSError)


def _budget_exhausted(budget: kernel.WorkBudget, message: str) -> ProjectionUnavailableError:
    reason = budget.snapshot().exhaustion_reason
    suffix = "" if reason is None else f" ({reason.value})"
    return ProjectionUnavailableError(
        "cow_budget_exhausted",
        f"{message}{suffix}.",
        reason=ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
    )


def _reserve_budget(
    budget: kernel.WorkBudget | None,
    *,
    max_operations: int = 1,
    max_bytes: int = 0,
    context: str,
) -> kernel.BudgetReservation | None:
    if budget is None:
        return None
    reservation = budget.reserve(max_operations=max_operations, max_bytes=max_bytes)
    if reservation is None:
        raise _budget_exhausted(budget, f"Budget exhausted before {context}")
    return reservation


def _validate_candidate_gen(candidate_gen: object) -> str:
    if type(candidate_gen) is not str or COW_CANDIDATE_GEN_RE.fullmatch(candidate_gen) is None or ".." in candidate_gen:
        raise kernel.ValidationError("invalid_candidate_gen", f"Invalid candidate generation: {candidate_gen!r}.")
    return candidate_gen


def candidate_dir_rel(candidate_gen: str) -> str:
    """Return the invisible relative staging root for ``candidate_gen``."""
    return f"candidates/{_validate_candidate_gen(candidate_gen)}"


def candidate_page_rel(candidate_gen: str, page_index: int, page_rev: int) -> str:
    """Return the deterministic relative path for a staged candidate CoW page."""
    kernel.require_strict_int(page_index, "page_index", min_value=0)
    kernel.require_strict_int(page_rev, "page_rev", min_value=0)
    return f"{candidate_dir_rel(candidate_gen)}/pages/p{page_index:04d}.r{page_rev:010d}.json"


def candidate_manifest_rel(candidate_gen: str, rev: int) -> str:
    """Return the deterministic relative path for a finalized candidate CoW manifest."""
    kernel.require_strict_int(rev, "rev", min_value=0)
    return f"{candidate_dir_rel(candidate_gen)}/manifests/m{rev:010d}.json"


def candidate_dir_node_rel(candidate_gen: str, dir_index: int, rev: int) -> str:
    """Return the deterministic relative path for a checkpointed candidate CoW dir node."""
    kernel.require_strict_int(dir_index, "dir_index", min_value=0)
    kernel.require_strict_int(rev, "rev", min_value=0)
    return f"{candidate_dir_rel(candidate_gen)}/dirs/d{dir_index:04d}.r{rev:010d}.json"


def candidate_dir_index_rel(candidate_gen: str, dir_count: int) -> str:
    """Return the deterministic relative path for a cumulative candidate dir-index checkpoint."""
    kernel.require_strict_int(dir_count, "dir_count", min_value=1)
    return f"{candidate_dir_rel(candidate_gen)}/dir_index.{dir_count:06d}.json"


def _candidate_dir_index_ext_rel(candidate_gen: str, dir_count: int, pages_checkpointed: int) -> str:
    """Return the immutable relative path for an extended tail-node dir-index checkpoint."""
    kernel.require_strict_int(dir_count, "dir_count", min_value=1)
    kernel.require_strict_int(pages_checkpointed, "pages_checkpointed", min_value=1)
    return f"{candidate_dir_rel(candidate_gen)}/dir_index.{dir_count:06d}.p{pages_checkpointed:06d}.json"


def _candidate_dir_node_ext_rel(candidate_gen: str, dir_index: int, end_page: int, rev: int) -> str:
    """Return the immutable relative path for an extended tail CoW dir node."""
    kernel.require_strict_int(dir_index, "dir_index", min_value=0)
    kernel.require_strict_int(end_page, "end_page", min_value=1)
    kernel.require_strict_int(rev, "rev", min_value=0)
    return f"{candidate_dir_rel(candidate_gen)}/dirs/d{dir_index:04d}.p{end_page:06d}.r{rev:010d}.json"


_STD_DIR_NODE_RE = re.compile(
    r"^candidates/[A-Za-z0-9][A-Za-z0-9._-]{0,63}/dirs/d([0-9]{4,})(?:\.p([0-9]{6,}))?\.r[0-9]{10,}\.json\Z",
    re.ASCII,
)


def _encode_dir_index_entry(dref: CowDirRef, *, candidate_gen: str, target_rev: int) -> list[Any] | dict[str, Any]:
    m = _STD_DIR_NODE_RE.fullmatch(dref.dir_path)
    if m is not None and dref.dir_rev == target_rev:
        dir_idx = int(m.group(1))
        end_page_str = m.group(2)
        if end_page_str is None:
            if dref.dir_path == candidate_dir_node_rel(candidate_gen, dir_idx, target_rev):
                return [
                    dir_idx,
                    _thaw(dref.min_key),
                    _thaw(dref.max_key),
                    dref.entry_count,
                    dref.page_count,
                    dref.content_digest.value,
                ]
        else:
            end_page = int(end_page_str)
            if dref.dir_path == _candidate_dir_node_ext_rel(candidate_gen, dir_idx, end_page, target_rev):
                return [
                    dir_idx,
                    _thaw(dref.min_key),
                    _thaw(dref.max_key),
                    dref.entry_count,
                    dref.page_count,
                    dref.content_digest.value,
                    end_page,
                ]
    return dref.to_dict()


def _decode_dir_index_entry(item: object, *, candidate_gen: str, target_rev: int) -> CowDirRef:
    if isinstance(item, list):
        try:
            if len(item) not in (6, 7):
                raise _corrupt(
                    "corrupt_cow_dir_index",
                    f"Expected 6- or 7-element compact dir_ref, got length {len(item)}.",
                )
            dir_idx = kernel.require_strict_int(item[0], "dir_index", min_value=0)
            if len(item) == 7:
                end_page = kernel.require_strict_int(item[6], "end_page", min_value=1)
                dir_path = _candidate_dir_node_ext_rel(candidate_gen, dir_idx, end_page, target_rev)
            else:
                dir_path = candidate_dir_node_rel(candidate_gen, dir_idx, target_rev)
            return CowDirRef(
                dir_path=dir_path,
                dir_rev=target_rev,
                min_key=_freeze_seq(item[1], "min_key"),
                max_key=_freeze_seq(item[2], "max_key"),
                entry_count=kernel.require_strict_int(item[3], "entry_count", min_value=0),
                page_count=kernel.require_strict_int(item[4], "page_count", min_value=0),
                content_digest=kernel.Digest(item[5]),
            )
        except (kernel.ValidationError, KeyError, TypeError, ValueError, IndexError) as exc:
            raise _corrupt("corrupt_cow_dir_index", str(exc), exc) from exc
    return CowDirRef.from_dict(item)


def _chain_page_ref_digest(prev_digest: kernel.Digest, ref: CowPageRef) -> kernel.Digest:
    return kernel.Digest(_storage.canonical_json_digest({"prev": prev_digest.value, "ref": ref.to_dict()}))


def _chain_dir_ref_digest(prev_digest: kernel.Digest, ref: CowDirRef) -> kernel.Digest:
    return kernel.Digest(_storage.canonical_json_digest({"prev": prev_digest.value, "dir_ref": ref.to_dict()}))


def _initial_chain_digest() -> kernel.Digest:
    return kernel.Digest(_ZERO_DIGEST)


def _validate_candidate_key_order(
    min_key: tuple[Any, ...],
    max_key: tuple[Any, ...],
    prev_max_key: tuple[Any, ...] | None,
) -> None:
    try:
        if min_key > max_key:
            raise kernel.ValidationError(
                "invalid_cow_key_bounds",
                f"Candidate page min_key {min_key!r} > max_key {max_key!r}.",
            )
        if prev_max_key is not None and min_key < prev_max_key:
            raise kernel.ValidationError(
                "cow_page_out_of_order",
                f"Candidate page min_key {min_key!r} precedes previous max_key {prev_max_key!r}.",
            )
    except TypeError as exc:
        raise kernel.ValidationError(
            "incomparable_cow_key_bounds",
            f"Incomparable candidate key bounds ({min_key!r}..{max_key!r}): {exc}",
        ) from exc


def _remove_dir_nofollow(parent_fd: int, dir_name: str) -> None:
    dir_fd = os.open(dir_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    try:
        with os.scandir(dir_fd) as it:
            for entry in it:
                if entry.is_dir(follow_symlinks=False):
                    _remove_dir_nofollow(dir_fd, entry.name)
                else:
                    os.unlink(entry.name, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    os.rmdir(dir_name, dir_fd=parent_fd)


def _corrupt(code: str, message: str, cause: BaseException | None = None) -> ProjectionUnavailableError:
    err = ProjectionUnavailableError(code, message, reason=ProjectionReasonCode.DIGEST_MISMATCH.to_ref())
    err.__cause__ = cause
    return err


def _check_rel_path(rel_path: object, record_type: str, err_cls: type[Exception] = kernel.ValidationError) -> str:
    invalid = type(rel_path) is not str or _REL_PATH_RE.fullmatch(rel_path) is None
    if invalid or any(part in {".", ".."} for part in rel_path.split("/")):
        raise err_cls(f"invalid_{record_type}_path", f"Invalid relative path: {rel_path!r}.")
    return rel_path


def _check_digest(digest: object, *, name: str = "content_digest", optional: bool = False) -> None:
    if not (optional and digest is None) and type(digest) is not kernel.Digest:
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be a Digest.")


def _freeze_seq(value: object, name: str, *, mappings_only: bool = False) -> tuple[Any, ...]:
    is_seq = isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))
    if not is_seq or (mappings_only and any(not isinstance(item, Mapping) for item in value)):
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be a sequence.")
    try:
        return tuple(_storage.freeze_json_value(item, field_name=name) for item in value)
    except _storage.StrictJsonError as exc:
        raise kernel.ValidationError(f"invalid_{name}", str(exc)) from exc


def _digest_of(data: Mapping[str, Any], keys: frozenset[str]) -> str:
    return _storage.canonical_json_digest({k: data[k] for k in keys if k != "content_digest"})


def _thaw(value: Any, name: str = "value") -> Any:
    return _storage.thaw_json_value(value, field_name=name)


def _check_identity_types(project_id: object, domain: object, scope_key: object) -> None:
    if type(project_id) is not kernel.ProjectId or type(scope_key) is not kernel.ScopeKey:
        raise kernel.ValidationError("invalid_cow_identity", "project_id and scope_key must be strongly typed.")
    if domain not in _VALID_DOMAINS:
        raise kernel.ValidationError("invalid_projection_domain", f"Unknown domain: {domain!r}.")


def _validate_bounds(obj: Any, rev: int) -> None:
    kernel.require_strict_int(rev, "rev", min_value=0)
    kernel.require_strict_int(obj.entry_count, "entry_count", min_value=0)
    object.__setattr__(obj, "min_key", _freeze_seq(obj.min_key, "min_key"))
    object.__setattr__(obj, "max_key", _freeze_seq(obj.max_key, "max_key"))
    _check_digest(obj.content_digest)


@dataclass(frozen=True, slots=True)
class CowPageRef:
    """Immutable reference to one published CoW page."""

    page_path: str
    page_rev: int
    min_key: tuple[Any, ...]
    max_key: tuple[Any, ...]
    entry_count: int
    content_digest: kernel.Digest

    def __post_init__(self) -> None:
        _check_rel_path(self.page_path, "cow_page")
        _validate_bounds(self, self.page_rev)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_path": self.page_path,
            "page_rev": self.page_rev,
            "min_key": _thaw(self.min_key),
            "max_key": _thaw(self.max_key),
            "entry_count": self.entry_count,
            "content_digest": self.content_digest.value,
        }

    @classmethod
    def from_dict(cls, raw: object) -> CowPageRef:
        try:
            p = _storage.require_mapping_exact_keys(raw, _PAGE_REF_KEYS, record_type="cow_page_ref")
            vals = {k: p[k] for k in _PAGE_REF_KEYS if k != "content_digest"}
            return cls(**vals, content_digest=kernel.Digest(p["content_digest"]))
        except (_storage.StrictJsonError, kernel.ValidationError) as exc:
            raise _corrupt("corrupt_cow_page_ref", str(exc), exc) from exc


@dataclass(frozen=True, slots=True)
class CowDirRef:
    """Immutable reference to one 2-level CoW directory node."""

    dir_path: str
    dir_rev: int
    min_key: tuple[Any, ...]
    max_key: tuple[Any, ...]
    entry_count: int
    page_count: int
    content_digest: kernel.Digest

    def __post_init__(self) -> None:
        _check_rel_path(self.dir_path, "cow_dir_node")
        _validate_bounds(self, self.dir_rev)
        kernel.require_strict_int(self.page_count, "page_count", min_value=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dir_path": self.dir_path,
            "dir_rev": self.dir_rev,
            "min_key": _thaw(self.min_key),
            "max_key": _thaw(self.max_key),
            "entry_count": self.entry_count,
            "page_count": self.page_count,
            "content_digest": self.content_digest.value,
        }

    @classmethod
    def from_dict(cls, raw: object) -> CowDirRef:
        try:
            p = _storage.require_mapping_exact_keys(raw, _DIR_REF_KEYS, record_type="cow_dir_ref")
            vals = {k: p[k] for k in _DIR_REF_KEYS if k != "content_digest"}
            return cls(**vals, content_digest=kernel.Digest(p["content_digest"]))
        except (_storage.StrictJsonError, kernel.ValidationError) as exc:
            raise _corrupt("corrupt_cow_dir_ref", str(exc), exc) from exc


@dataclass(frozen=True, slots=True)
class _CowRecordBase:
    schema_version: int
    project_id: kernel.ProjectId
    domain: ProjectionDomain
    scope_key: kernel.ScopeKey
    incarnation: str
    min_key: tuple[Any, ...]
    max_key: tuple[Any, ...]
    entry_count: int
    content_digest: kernel.Digest

    def _validate_base(self, rev: int, index: int) -> None:
        if kernel.require_strict_int(self.schema_version, "schema_version", min_value=1) != COW_PAGE_SCHEMA_VERSION:
            raise kernel.ValidationError("invalid_cow_schema_version", f"Unsupported version: {self.schema_version}.")
        _check_identity_types(self.project_id, self.domain, self.scope_key)
        kernel.Incarnation(self.incarnation)
        kernel.require_strict_int(index, "index", min_value=0)
        _validate_bounds(self, rev)


@dataclass(frozen=True, slots=True)
class CowPageEnvelope(_CowRecordBase):
    """Verified immutable CoW page envelope."""

    page_rev: int
    page_index: int
    entries: tuple[Mapping[str, Any], ...]

    def __post_init__(self) -> None:
        self._validate_base(self.page_rev, self.page_index)
        frozen = _freeze_seq(self.entries, "cow_entries", mappings_only=True)
        if len(frozen) != self.entry_count:
            raise kernel.ValidationError(
                "cow_entry_count_mismatch", f"entry_count ({self.entry_count}) != {len(frozen)}."
            )
        object.__setattr__(self, "entries", frozen)


@dataclass(frozen=True, slots=True)
class CowPageDirNode(_CowRecordBase):
    """Verified 2-level immutable directory node holding bounded ``CowPageRef`` entries."""

    dir_rev: int
    dir_index: int
    page_refs: tuple[CowPageRef, ...]

    def __post_init__(self) -> None:
        self._validate_base(self.dir_rev, self.dir_index)
        refs = tuple(self.page_refs)
        if any(type(ref) is not CowPageRef for ref in refs):
            raise kernel.ValidationError("invalid_cow_page_refs", "page_refs must contain CowPageRef instances.")
        object.__setattr__(self, "page_refs", refs)


class CowPageStore:
    """Immutable write-new-never-overwrite page, directory-node, and manifest store."""

    def __init__(
        self,
        base_dir: Path,
        *,
        project_id: kernel.ProjectId,
        domain: ProjectionDomain,
        scope_key: kernel.ScopeKey,
        storage: _storage.DurableStore | None = None,
        staging: _storage.StagingArea | None = None,
        codec: _storage.StrictJsonCodec | None = None,
    ) -> None:
        _check_identity_types(project_id, domain, scope_key)
        self._base_dir = Path(base_dir)
        self._project_id, self._domain, self._scope_key = project_id, domain, scope_key
        self._storage = storage or _storage.DurableStore()
        self._staging = staging or _storage.StagingArea(self._base_dir / ".tmp", "projections", "cow-pages")
        self._codec = codec or _storage.StrictJsonCodec()
        self._id_dict = {
            "schema_version": COW_PAGE_SCHEMA_VERSION,
            "project_id": project_id.value,
            "domain": domain,
            "scope_key": scope_key.value,
        }

    def _header(self, incarnation: str, extra: Mapping[str, Any]) -> dict[str, Any]:
        return {**self._id_dict, "incarnation": incarnation, **extra}

    def _check_id(self, raw: Mapping[str, Any], record_type: str) -> None:
        if bad := [k for k, v in self._id_dict.items() if raw[k] != v]:
            raise _corrupt(f"corrupt_{record_type}", f"{bad[0]} mismatch: {raw[bad[0]]!r}.")

    def _write(self, rel_path: str, encoded: bytes, *, budget: kernel.WorkBudget | None = None) -> None:
        reservation = _reserve_budget(budget, max_operations=1, max_bytes=len(encoded), context=f"writing {rel_path}")
        try:
            target, stage_dir = self._base_dir / rel_path, self._staging.generation_dir()
            self._storage.ensure_directory(target.parent, mode=0o755)
            self._storage.ensure_directory(stage_dir, mode=0o755)
            try:
                self._storage.create_if_absent_bytes(target, encoded, staging_dir=stage_dir, mode=0o644)
            except _storage.AlreadyExistsError:
                if reservation is not None and reservation.active:
                    reservation.release()
                reservation = None
                check_res = _reserve_budget(
                    budget, max_operations=1, max_bytes=len(encoded), context=f"verifying {rel_path}"
                )
                try:
                    try:
                        existing = self._storage.read_bytes_limited(
                            target, max_bytes=len(encoded), record_type="cow_idempotent_check"
                        )
                    except _READ_ERRORS:
                        existing = b""
                    if check_res is not None:
                        check_res.commit(actual_operations=1, actual_bytes=min(len(existing), len(encoded)))
                finally:
                    if check_res is not None and check_res.active:
                        check_res.release()
                if existing == encoded:
                    self._storage.ensure_file_and_parent_durable(
                        target,
                        expected_sha256=_storage.sha256_bytes(encoded),
                        max_bytes=len(encoded),
                        link_is_server_durable=False,
                    )
                    return
                raise
            if reservation is not None:
                reservation.commit(actual_operations=1, actual_bytes=len(encoded))
        finally:
            if reservation is not None and reservation.active:
                reservation.release()

    def _read_json_measured(
        self,
        rel_path: str,
        limit: int,
        rec: str,
        raw_digest: kernel.Digest | None,
        *,
        budget: kernel.WorkBudget | None = None,
    ) -> tuple[dict[str, Any], int]:
        safe = _check_rel_path(rel_path, rec, ProjectionUnavailableError)
        reservation = _reserve_budget(budget, max_operations=1, max_bytes=limit, context=f"reading {safe}")
        try:
            try:
                raw = self._storage.read_bytes_limited(self._base_dir / safe, max_bytes=limit, record_type=rec)
            except (_storage.IoBoundaryViolationError, _storage.ReadOnlyViolationError):
                raise
            except _READ_ERRORS as exc:
                raise _corrupt(f"corrupt_{rec}", f"Read failed for {safe}: {exc}", exc) from exc
            if reservation is not None:
                reservation.commit(actual_operations=1, actual_bytes=len(raw))
        finally:
            if reservation is not None and reservation.active:
                reservation.release()
        if raw_digest is not None and _storage.sha256_bytes(raw) != raw_digest.value:
            raise _corrupt(f"{rec}_digest_mismatch", f"SHA-256 mismatch for {safe}.")
        try:
            return self._codec.decode_object(raw, max_bytes=limit, record_type=rec), len(raw)
        except (_storage.RecordSizeError, _storage.StrictJsonError) as exc:
            raise _corrupt(f"corrupt_{rec}", f"Invalid JSON in {safe}: {exc}", exc) from exc

    def _read_json(self, rel_path: str, limit: int, rec: str, raw_digest: kernel.Digest | None) -> dict[str, Any]:
        decoded, _ = self._read_json_measured(rel_path, limit, rec, raw_digest)
        return decoded

    def _validate_write(self, inc: str, rev: int, max_bytes: int, ceiling: int) -> int:
        kernel.Incarnation(inc)
        kernel.require_strict_int(rev, "rev", min_value=0)
        return kernel.require_strict_int(max_bytes, "max_bytes", min_value=1, max_value=ceiling)

    def _read_entity_measured(
        self,
        rel_path: str,
        max_bytes: int,
        rec: str,
        keys: frozenset[str],
        exp: kernel.Digest | None,
        raw_chk: bool,
        *,
        budget: kernel.WorkBudget | None = None,
    ) -> tuple[Any, int]:
        limit = kernel.require_strict_int(max_bytes, "max_bytes", min_value=1, max_value=COW_PAGE_MAX_BYTES)
        _check_digest(exp, name="expected_digest", optional=True)
        raw, nbytes = self._read_json_measured(rel_path, limit, rec, exp if raw_chk else None, budget=budget)
        try:
            p = _storage.require_mapping_exact_keys(raw, keys, record_type=rec)
            self._check_id(p, rec)
            stored = kernel.Digest(p["content_digest"])
            if stored.value != _digest_of(p, keys) or (exp is not None and not raw_chk and stored != exp):
                raise _corrupt(f"{rec}_digest_mismatch", f"Digest mismatch for {rel_path}.")
            kw = {k: p[k] for k in keys if k != "content_digest"}
            kw.update(project_id=kernel.ProjectId(p["project_id"]), scope_key=kernel.ScopeKey(p["scope_key"]))
            kw["content_digest"] = stored
            if rec == "cow_page":
                return CowPageEnvelope(**kw), nbytes
            if not isinstance(p["page_refs"], list):
                raise _corrupt("corrupt_cow_dir_node", "page_refs must be a JSON array.")
            return CowPageDirNode(**{**kw, "page_refs": tuple(CowPageRef.from_dict(i) for i in p["page_refs"])}), nbytes
        except ProjectionUnavailableError:
            raise
        except (_storage.StrictJsonError, kernel.ValidationError) as exc:
            raise _corrupt(f"corrupt_{rec}", str(exc), exc) from exc

    def _read_entity(
        self, rel_path: str, max_bytes: int, rec: str, keys: frozenset[str], exp: kernel.Digest | None, raw_chk: bool
    ) -> Any:
        entity, _ = self._read_entity_measured(rel_path, max_bytes, rec, keys, exp, raw_chk)
        return entity

    def _pack_dir_nodes(
        self,
        refs: Sequence[CowPageRef],
        inc: str,
        rev: int,
        *,
        dir_prefix: str | None = None,
    ) -> list[tuple[str, bytes, dict[str, Any]]]:
        prefix = "dirs" if dir_prefix is None else _check_rel_path(dir_prefix, "cow_dir_prefix")
        packed: list[tuple[str, bytes, dict[str, Any]]] = []
        chunk: list[CowPageRef] = []
        chunk_bytes = 0

        def _make_node(idx: int, items: Sequence[CowPageRef]) -> dict[str, Any]:
            extra = {
                "dir_rev": rev,
                "dir_index": idx,
                "entry_count": sum(r.entry_count for r in items),
                "min_key": _thaw(items[0].min_key),
                "max_key": _thaw(items[-1].max_key),
                "page_refs": [r.to_dict() for r in items],
                "content_digest": _ZERO_DIGEST,
            }
            return self._header(inc, extra)

        def _flush(items: Sequence[CowPageRef]) -> None:
            node = _make_node(len(packed), items)
            node["content_digest"] = _digest_of(node, _DIR_KEYS)
            enc = self._codec.encode_canonical_bytes(node, max_bytes=COW_PAGE_MAX_BYTES, record_type="cow_dir_node")
            raw_digest = _storage.sha256_bytes(enc)
            rel = f"{prefix}/d{node['dir_index']:04d}.r{rev:010d}.{raw_digest[:8]}.json"
            summary = {
                **{k: node[k] for k in ("dir_rev", "min_key", "max_key", "entry_count")},
                "dir_path": rel,
                "page_count": len(items),
                "content_digest": raw_digest,
            }
            packed.append((rel, enc, summary))

        for ref in refs:
            ref_bytes = len(_storage.canonical_json_bytes(ref.to_dict(), record_type="cow_page_ref"))
            if chunk and len(chunk) < COW_INLINE_PAGE_DIR_LIMIT and chunk_bytes + 1 + ref_bytes <= COW_PAGE_MAX_BYTES:
                chunk.append(ref)
                chunk_bytes += 1 + ref_bytes
                continue
            if chunk:
                _flush(chunk)
            single = len(_storage.canonical_json_bytes(_make_node(len(packed), (ref,))))
            if single > COW_PAGE_MAX_BYTES:
                raise _storage.RecordSizeError("cow_dir_node", single, COW_PAGE_MAX_BYTES)
            chunk, chunk_bytes = [ref], single
        if chunk:
            _flush(chunk)
        return packed

    def write_page(
        self,
        *,
        incarnation: str,
        page_rev: int,
        page_index: int,
        entries: Sequence[Mapping[str, Any]],
        min_key: Sequence[Any],
        max_key: Sequence[Any],
        rel_path: str | None = None,
        max_bytes: int = COW_PAGE_MAX_BYTES,
        budget: kernel.WorkBudget | None = None,
    ) -> CowPageRef:
        """Write one immutable CoW page bounded to ``<= COW_PAGE_MAX_BYTES``."""
        limit = self._validate_write(incarnation, page_rev, max_bytes, COW_PAGE_MAX_BYTES)
        kernel.require_strict_int(page_index, "page_index", min_value=0)
        frozen, min_t, max_t = (
            _freeze_seq(entries, "cow_entries", mappings_only=True),
            _freeze_seq(min_key, "min_key"),
            _freeze_seq(max_key, "max_key"),
        )
        rel = (
            f"pages/p{page_index:04d}.r{page_rev:010d}.json"
            if rel_path is None
            else _check_rel_path(rel_path, "cow_page")
        )
        body = {"page_rev": page_rev, "page_index": page_index, "entry_count": len(frozen)}
        body.update(min_key=_thaw(min_t), max_key=_thaw(max_t), entries=_thaw(frozen))
        payload = self._header(incarnation, body)
        digest = kernel.Digest(_storage.canonical_json_digest(payload))
        payload["content_digest"] = digest.value
        encoded = self._codec.encode_canonical_bytes(payload, max_bytes=limit, record_type="cow_page")
        self._write(rel, encoded, budget=budget)
        return CowPageRef(rel, page_rev, min_t, max_t, len(frozen), digest)

    def read_page_measured(
        self,
        page_rel_path: str,
        *,
        expected_digest: kernel.Digest | None = None,
        max_bytes: int = COW_PAGE_MAX_BYTES,
        budget: kernel.WorkBudget | None = None,
    ) -> tuple[CowPageEnvelope, int]:
        """Read and verify an immutable CoW page, returning ``(envelope, raw_bytes_len)``."""
        return self._read_entity_measured(
            page_rel_path, max_bytes, "cow_page", _PAGE_KEYS, expected_digest, False, budget=budget
        )

    def read_page(
        self, page_rel_path: str, *, expected_digest: kernel.Digest | None = None, max_bytes: int = COW_PAGE_MAX_BYTES
    ) -> CowPageEnvelope:
        """Read and verify an immutable CoW page (digest, identity, schema, and size)."""
        return self._read_entity(page_rel_path, max_bytes, "cow_page", _PAGE_KEYS, expected_digest, False)

    def read_dir_node_measured(
        self, dir_rel_path: str, *, expected_digest: kernel.Digest | None = None, max_bytes: int = COW_PAGE_MAX_BYTES
    ) -> tuple[CowPageDirNode, int]:
        """Read and verify a 2-level immutable directory node, returning ``(node, raw_bytes_len)``."""
        return self._read_entity_measured(dir_rel_path, max_bytes, "cow_dir_node", _DIR_KEYS, expected_digest, True)

    def read_dir_node(
        self, dir_rel_path: str, *, expected_digest: kernel.Digest | None = None, max_bytes: int = COW_PAGE_MAX_BYTES
    ) -> CowPageDirNode:
        """Read and verify a 2-level immutable directory node."""
        return self._read_entity(dir_rel_path, max_bytes, "cow_dir_node", _DIR_KEYS, expected_digest, True)

    def _read_dir_node_with_raw_digest(
        self,
        dir_rel_path: str,
        *,
        max_bytes: int = COW_PAGE_MAX_BYTES,
        budget: kernel.WorkBudget | None = None,
    ) -> tuple[CowPageDirNode, kernel.Digest, int]:
        """Single budgeted read returning ``(node, raw_sha256_digest, raw_bytes_len)``."""
        limit = kernel.require_strict_int(max_bytes, "max_bytes", min_value=1, max_value=COW_PAGE_MAX_BYTES)
        safe = _check_rel_path(dir_rel_path, "cow_dir_node", ProjectionUnavailableError)
        reservation = _reserve_budget(budget, max_operations=1, max_bytes=limit, context=f"reading {safe}")
        try:
            try:
                raw = self._storage.read_bytes_limited(
                    self._base_dir / safe, max_bytes=limit, record_type="cow_dir_node"
                )
            except (_storage.IoBoundaryViolationError, _storage.ReadOnlyViolationError):
                raise
            except _READ_ERRORS as exc:
                raise _corrupt("corrupt_cow_dir_node", f"Read failed for {safe}: {exc}", exc) from exc
            if reservation is not None:
                reservation.commit(actual_operations=1, actual_bytes=len(raw))
        finally:
            if reservation is not None and reservation.active:
                reservation.release()
        raw_digest = kernel.Digest(_storage.sha256_bytes(raw))
        try:
            decoded = self._codec.decode_object(raw, max_bytes=limit, record_type="cow_dir_node")
            p = _storage.require_mapping_exact_keys(decoded, _DIR_KEYS, record_type="cow_dir_node")
            self._check_id(p, "cow_dir_node")
            stored = kernel.Digest(p["content_digest"])
            if stored.value != _digest_of(p, _DIR_KEYS):
                raise _corrupt("cow_dir_node_digest_mismatch", f"Digest mismatch for {safe}.")
            if not isinstance(p["page_refs"], list):
                raise _corrupt("corrupt_cow_dir_node", "page_refs must be a JSON array.")
            kw = {k: p[k] for k in _DIR_KEYS if k != "content_digest"}
            kw.update(project_id=kernel.ProjectId(p["project_id"]), scope_key=kernel.ScopeKey(p["scope_key"]))
            kw["content_digest"] = stored
            kw["page_refs"] = tuple(CowPageRef.from_dict(i) for i in p["page_refs"])
            return CowPageDirNode(**kw), raw_digest, len(raw)
        except ProjectionUnavailableError:
            raise
        except (_storage.RecordSizeError, _storage.StrictJsonError, kernel.ValidationError) as exc:
            raise _corrupt("corrupt_cow_dir_node", str(exc), exc) from exc

    def write_dir_node(
        self,
        *,
        incarnation: str,
        dir_rev: int,
        dir_index: int,
        page_refs: Sequence[CowPageRef],
        rel_path: str,
        max_bytes: int = COW_PAGE_MAX_BYTES,
        budget: kernel.WorkBudget | None = None,
    ) -> CowDirRef:
        """Write one immutable 2-level CoW directory node and return its ``CowDirRef``."""
        limit = self._validate_write(incarnation, dir_rev, max_bytes, COW_PAGE_MAX_BYTES)
        kernel.require_strict_int(dir_index, "dir_index", min_value=0)
        refs = tuple(page_refs)
        if not refs or any(type(ref) is not CowPageRef for ref in refs):
            raise kernel.ValidationError(
                "invalid_cow_page_refs", "page_refs must be a non-empty sequence of CowPageRef."
            )
        safe_rel = _check_rel_path(rel_path, "cow_dir_node")
        extra = {
            "dir_rev": dir_rev,
            "dir_index": dir_index,
            "entry_count": sum(r.entry_count for r in refs),
            "min_key": _thaw(refs[0].min_key),
            "max_key": _thaw(refs[-1].max_key),
            "page_refs": [r.to_dict() for r in refs],
            "content_digest": _ZERO_DIGEST,
        }
        node = self._header(incarnation, extra)
        node["content_digest"] = _digest_of(node, _DIR_KEYS)
        encoded = self._codec.encode_canonical_bytes(node, max_bytes=limit, record_type="cow_dir_node")
        raw_digest = kernel.Digest(_storage.sha256_bytes(encoded))
        self._write(safe_rel, encoded, budget=budget)
        return CowDirRef(
            dir_path=safe_rel,
            dir_rev=dir_rev,
            min_key=refs[0].min_key,
            max_key=refs[-1].max_key,
            entry_count=node["entry_count"],
            page_count=len(refs),
            content_digest=raw_digest,
        )

    def write_manifest_with_dir_refs(
        self,
        *,
        incarnation: str,
        rev: int,
        dir_refs: Sequence[CowDirRef],
        extra_fields: Mapping[str, Any] | None = None,
        rel_path: str,
        max_bytes: int = COW_MANIFEST_MAX_BYTES,
        budget: kernel.WorkBudget | None = None,
    ) -> tuple[str, kernel.Digest]:
        """Write a 2-level manifest referencing pre-written immutable ``CowDirRef`` nodes."""
        limit = self._validate_write(incarnation, rev, max_bytes, COW_MANIFEST_MAX_BYTES)
        refs = tuple(dir_refs)
        if any(type(ref) is not CowDirRef for ref in refs):
            raise kernel.ValidationError("invalid_cow_dir_refs", "dir_refs must contain CowDirRef instances.")
        extras: dict[str, Any] = {}
        if extra_fields is not None:
            if not isinstance(extra_fields, Mapping) or (_MANIFEST_KEYS & set(extra_fields)):
                raise kernel.ValidationError("invalid_extra_fields", "extra_fields invalid or reserved.")
            extras = _thaw(extra_fields, "extra_fields")
        body = {
            "rev": rev,
            "page_index_mode": "two_level" if refs else "inline",
            "page_refs": [],
            "page_dir_refs": [d.to_dict() for d in refs],
        }
        manifest = {**extras, **self._header(incarnation, body)}
        manifest["content_digest"] = _storage.canonical_json_digest(manifest)
        encoded = _storage.canonical_json_bytes(manifest, record_type="cow_manifest")
        if len(encoded) > limit:
            raise _storage.RecordSizeError("cow_manifest", len(encoded), limit)
        digest = kernel.Digest(_storage.sha256_bytes(encoded))
        safe_rel = _check_rel_path(rel_path, "cow_manifest")
        self._write(safe_rel, encoded, budget=budget)
        return safe_rel, digest

    def write_manifest(
        self,
        *,
        incarnation: str,
        rev: int,
        page_refs: Sequence[CowPageRef],
        extra_fields: Mapping[str, Any] | None = None,
        rel_path: str | None = None,
        dir_prefix: str | None = None,
        max_bytes: int = COW_MANIFEST_MAX_BYTES,
        budget: kernel.WorkBudget | None = None,
    ) -> tuple[str, kernel.Digest]:
        """Write an immutable manifest (auto-promoting to 2-level dir nodes when ``len(page_refs) > 128``)."""
        limit = self._validate_write(incarnation, rev, max_bytes, COW_MANIFEST_MAX_BYTES)
        refs = tuple(page_refs)
        if any(type(ref) is not CowPageRef for ref in refs):
            raise kernel.ValidationError("invalid_cow_page_refs", "page_refs must contain CowPageRef instances.")
        extras: dict[str, Any] = {}
        if extra_fields is not None:
            if not isinstance(extra_fields, Mapping) or (_MANIFEST_KEYS & set(extra_fields)):
                raise kernel.ValidationError("invalid_extra_fields", "extra_fields invalid or reserved.")
            extras = _thaw(extra_fields, "extra_fields")
        use_two_level = len(refs) > COW_INLINE_PAGE_DIR_LIMIT
        dir_nodes = self._pack_dir_nodes(refs, incarnation, rev, dir_prefix=dir_prefix) if use_two_level else []

        def _build_manifest(nodes: Sequence[tuple[str, bytes, dict[str, Any]]]) -> bytes:
            body = {"rev": rev, "page_index_mode": "two_level" if nodes else "inline"}
            body.update(page_refs=[] if nodes else [r.to_dict() for r in refs], page_dir_refs=[d[2] for d in nodes])
            manifest = {**extras, **self._header(incarnation, body)}
            manifest["content_digest"] = _storage.canonical_json_digest(manifest)
            return _storage.canonical_json_bytes(manifest, record_type="cow_manifest")

        encoded = _build_manifest(dir_nodes)
        if not use_two_level and refs and len(encoded) > limit:
            dir_nodes = self._pack_dir_nodes(refs, incarnation, rev, dir_prefix=dir_prefix)
            encoded = _build_manifest(dir_nodes)
        if len(encoded) > limit:
            raise _storage.RecordSizeError("cow_manifest", len(encoded), limit)
        digest = kernel.Digest(_storage.sha256_bytes(encoded))
        rel = (
            f"manifests/m{rev:010d}.{digest.value[:8]}.json"
            if rel_path is None
            else _check_rel_path(rel_path, "cow_manifest")
        )
        for node_rel, node_encoded, _ in dir_nodes:
            self._write(node_rel, node_encoded, budget=budget)
        self._write(rel, encoded, budget=budget)
        return rel, digest

    def read_manifest_measured(
        self,
        manifest_rel_path: str,
        *,
        expected_digest: kernel.Digest | None = None,
        max_bytes: int = COW_MANIFEST_MAX_BYTES,
        budget: kernel.WorkBudget | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Read and verify an immutable CoW manifest, returning ``(manifest, raw_bytes_len)``."""
        limit = kernel.require_strict_int(max_bytes, "max_bytes", min_value=1, max_value=COW_MANIFEST_MAX_BYTES)
        _check_digest(expected_digest, name="expected_digest", optional=True)
        raw, nbytes = self._read_json_measured(manifest_rel_path, limit, "cow_manifest", expected_digest, budget=budget)
        if missing := _MANIFEST_KEYS - set(raw):
            raise _corrupt("corrupt_cow_manifest", f"Missing manifest keys: {sorted(missing)}.")
        self._check_id(raw, "cow_manifest")
        if raw["page_index_mode"] not in _VALID_INDEX_MODES or not all(
            isinstance(raw[k], list) for k in ("page_refs", "page_dir_refs")
        ):
            raise _corrupt("corrupt_cow_manifest", "Invalid manifest page index fields.")
        try:
            stored_digest = kernel.Digest(raw["content_digest"])
        except kernel.ValidationError as exc:
            raise _corrupt("corrupt_cow_manifest", f"Invalid manifest content_digest: {exc}", exc) from exc
        actual_digest = _storage.canonical_json_digest({k: v for k, v in raw.items() if k != "content_digest"})
        if actual_digest != stored_digest.value:
            raise _corrupt("corrupt_cow_manifest", "Manifest content_digest mismatch.")
        return raw, nbytes

    def read_manifest(
        self,
        manifest_rel_path: str,
        *,
        expected_digest: kernel.Digest | None = None,
        max_bytes: int = COW_MANIFEST_MAX_BYTES,
    ) -> dict[str, Any]:
        """Read and verify an immutable CoW manifest."""
        raw, _ = self.read_manifest_measured(manifest_rel_path, expected_digest=expected_digest, max_bytes=max_bytes)
        return raw

    def _validate_ref_keys(
        self,
        ref: CowPageRef | CowDirRef,
        *,
        min_key: tuple[Any, ...] | None = None,
        max_key: tuple[Any, ...] | None = None,
    ) -> None:
        if self._domain in ("observation", "dependency"):
            for name, key in (("min_key", ref.min_key), ("max_key", ref.max_key)):
                if (ref.entry_count > 0 and not key) or any(type(part) is not str for part in key):
                    raise _corrupt(
                        "corrupt_cow_key_bounds",
                        f"Domain {self._domain!r} {name} must contain only str elements: {key!r}.",
                    )
        try:
            if ref.min_key > ref.max_key:
                raise _corrupt(
                    "corrupt_cow_key_bounds",
                    f"Inverted CoW key bounds: min_key {ref.min_key!r} > max_key {ref.max_key!r}.",
                )
            if min_key is not None:
                _ = ref.max_key < min_key
            if max_key is not None:
                _ = ref.min_key > max_key
        except TypeError as exc:
            raise _corrupt(
                "corrupt_cow_key_bounds",
                f"Incomparable CoW key bounds ({ref.min_key!r}..{ref.max_key!r}): {exc}",
                exc,
            ) from exc

    def iter_manifest_dir_refs(self, manifest: Mapping[str, Any]) -> tuple[CowDirRef, ...]:
        """Return ordered ``CowDirRef`` entries from a 2-level manifest (0 disk I/O)."""
        mode = manifest.get("page_index_mode")
        if mode == "inline" and isinstance(manifest.get("page_refs"), list):
            return ()
        if mode != "two_level" or not isinstance(manifest.get("page_dir_refs"), list):
            raise _corrupt("corrupt_cow_manifest", f"Invalid page_index_mode or arrays: {mode!r}.")
        dir_refs = tuple(CowDirRef.from_dict(item) for item in manifest["page_dir_refs"])
        for dref in dir_refs:
            self._validate_ref_keys(dref)
        return dir_refs

    def iter_page_refs_in_range(
        self,
        manifest: Mapping[str, Any],
        *,
        min_key: tuple[Any, ...] | None = None,
        max_key: tuple[Any, ...] | None = None,
        predicate: Callable[[CowPageRef | CowDirRef], bool] | None = None,
        read_dir_fn: Callable[[CowDirRef], CowPageDirNode] | None = None,
    ) -> Iterator[CowPageRef]:
        """Yield ``CowPageRef`` entries overlapping ``[min_key, max_key]`` and matching ``predicate``."""
        mode = manifest.get("page_index_mode")
        if mode == "inline" and isinstance(manifest.get("page_refs"), list):
            refs = tuple(CowPageRef.from_dict(item) for item in manifest["page_refs"])
            for ref in refs:
                self._validate_ref_keys(ref, min_key=min_key, max_key=max_key)
            start = bisect_left(refs, min_key, key=lambda r: r.max_key) if min_key is not None else 0
            for ref in refs[start:]:
                if max_key is not None and ref.min_key > max_key:
                    break
                if predicate is None or predicate(ref):
                    yield ref
            return
        if mode != "two_level" or not isinstance(manifest.get("page_dir_refs"), list):
            raise _corrupt("corrupt_cow_manifest", f"Invalid page_index_mode or arrays: {mode!r}.")
        dir_refs = self.iter_manifest_dir_refs(manifest)
        for dref in dir_refs:
            self._validate_ref_keys(dref, min_key=min_key, max_key=max_key)
        d_start = bisect_left(dir_refs, min_key, key=lambda d: d.max_key) if min_key is not None else 0
        for dref in dir_refs[d_start:]:
            if max_key is not None and dref.min_key > max_key:
                break
            if predicate is not None and not predicate(dref):
                continue
            node = (
                read_dir_fn(dref)
                if read_dir_fn is not None
                else self.read_dir_node(dref.dir_path, expected_digest=dref.content_digest)
            )
            page_refs = node.page_refs
            for ref in page_refs:
                self._validate_ref_keys(ref, min_key=min_key, max_key=max_key)
            p_start = bisect_left(page_refs, min_key, key=lambda r: r.max_key) if min_key is not None else 0
            for ref in page_refs[p_start:]:
                if max_key is not None and ref.min_key > max_key:
                    break
                if predicate is None or predicate(ref):
                    yield ref

    def iter_manifest_page_refs(
        self,
        manifest: Mapping[str, Any],
        *,
        verify_dir_digests: bool = True,
        budget: kernel.WorkBudget | None = None,
        admit_read: Callable[[int], bool] | None = None,
    ) -> tuple[CowPageRef, ...]:
        """Return ordered ``CowPageRef`` entries from either an inline or 2-level manifest."""
        mode = manifest.get("page_index_mode")
        if mode == "inline" and isinstance(manifest.get("page_refs"), list):
            refs = tuple(CowPageRef.from_dict(item) for item in manifest["page_refs"])
            for ref in refs:
                self._validate_ref_keys(ref)
            return refs
        if mode != "two_level" or not isinstance(manifest.get("page_dir_refs"), list):
            raise _corrupt("corrupt_cow_manifest", f"Invalid page_index_mode or arrays: {mode!r}.")
        collected: list[CowPageRef] = []
        for raw_dir in manifest["page_dir_refs"]:
            try:
                parsed = _storage.require_mapping_exact_keys(raw_dir, _DIR_REF_KEYS, record_type="cow_dir_ref")
                dir_path = _check_rel_path(parsed["dir_path"], "cow_dir_node")
                dir_digest = kernel.Digest(parsed["content_digest"]) if verify_dir_digests else None
            except (_storage.StrictJsonError, kernel.ValidationError) as exc:
                raise _corrupt("corrupt_cow_manifest", str(exc), exc) from exc
            if admit_read is not None and not admit_read(COW_PAGE_MAX_BYTES):
                raise ProjectionUnavailableError(
                    ProjectionReasonCode.BUDGET_EXHAUSTED.value,
                    f"Budget exhausted reading {dir_path}.",
                    reason=ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
                )
            res = _reserve_budget(budget, max_operations=1, context=f"reading {dir_path}")
            try:
                page_refs = self.read_dir_node(dir_path, expected_digest=dir_digest).page_refs
                if res is not None:
                    res.commit(actual_operations=1)
            finally:
                if res is not None and res.active:
                    res.release()
            for ref in page_refs:
                self._validate_ref_keys(ref)
            collected.extend(page_refs)
        return tuple(collected)

    def list_candidates(self) -> tuple[str, ...]:
        """Return sorted candidate generation names present under ``candidates/``."""
        root = self._base_dir / "candidates"
        if not root.exists() or root.is_symlink() or not root.is_dir():
            return ()
        names: list[str] = []
        with os.scandir(root) as it:
            for entry in it:
                if (
                    COW_CANDIDATE_GEN_RE.fullmatch(entry.name)
                    and not entry.is_symlink()
                    and entry.is_dir(follow_symlinks=False)
                ):
                    names.append(entry.name)
        return tuple(sorted(names))

    def _reclaim_candidate_locked(
        self,
        candidate_gen: str,
        *,
        protected_manifest_paths: Sequence[str],
    ) -> bool:
        """Safely remove an unreferenced candidate staging directory using dir-fd-relative ``O_NOFOLLOW``.

        Internal lock-guarded primitive called ONLY by ``MonotonicProjectionPublisher.reclaim_candidate``
        while holding ``SCHEMA(10, SH) -> SCOPE_*(80/81, EX) -> PROJECTION_LEAF(90, EX)``.
        """
        safe_gen = _validate_candidate_gen(candidate_gen)
        if isinstance(protected_manifest_paths, (str, bytes, bytearray)) or not isinstance(
            protected_manifest_paths, Sequence
        ):
            raise kernel.ValidationError(
                "invalid_protected_manifest_paths", "protected_manifest_paths must be a sequence of relative paths."
            )
        prefix = f"{candidate_dir_rel(safe_gen)}/"
        for path in protected_manifest_paths:
            if path.startswith(prefix):
                raise kernel.ConflictError(
                    "candidate_in_use",
                    f"Cannot reclaim candidate {safe_gen!r}: still referenced by {path!r}.",
                )
        candidates_root = self._base_dir / "candidates"
        try:
            candidates_fd = os.open(candidates_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise _corrupt("invalid_candidate_dir", f"Cannot safely open candidates root: {exc}", exc) from exc
        try:
            try:
                _remove_dir_nofollow(candidates_fd, safe_gen)
            except FileNotFoundError:
                return False
            except OSError as exc:
                raise _corrupt(
                    "invalid_candidate_dir", f"Unsafe or invalid candidate dir {safe_gen!r}: {exc}", exc
                ) from exc
        finally:
            os.close(candidates_fd)
        return True


@dataclass(frozen=True, slots=True)
class CowCandidateState:
    """Compact fixed-size continuation state for resumable invisible CoW candidate builds.

    Stores only O(1) metadata (no page lists or rebuild dicts), safe to persist inside
    bounded obligation or audit cursors across turns and processes.
    """

    candidate_gen: str
    incarnation: str
    target_rev: int
    pages_written: int
    entries_written: int
    source_evidence_digest: kernel.Digest
    source_scope_rev: int
    page_refs_chain_digest: kernel.Digest
    last_max_key: tuple[Any, ...] | None = None
    dirs_written: int = 0
    pages_checkpointed: int = 0
    dir_refs_chain_digest: kernel.Digest = kernel.Digest(_ZERO_DIGEST)
    scan_cursor: str | None = None
    manifest_path: str | None = None
    manifest_digest: kernel.Digest | None = None

    def __post_init__(self) -> None:
        _validate_candidate_gen(self.candidate_gen)
        kernel.Incarnation(self.incarnation)
        kernel.require_strict_int(self.target_rev, "target_rev", min_value=0)
        kernel.require_strict_int(self.pages_written, "pages_written", min_value=0)
        kernel.require_strict_int(self.entries_written, "entries_written", min_value=0)
        _check_digest(self.source_evidence_digest, name="source_evidence_digest")
        kernel.require_strict_int(self.source_scope_rev, "source_scope_rev", min_value=0)
        _check_digest(self.page_refs_chain_digest, name="page_refs_chain_digest")
        if self.last_max_key is not None:
            frozen_key = _freeze_seq(self.last_max_key, "last_max_key")
            encoded_len = len(_storage.canonical_json_bytes(_thaw(frozen_key), record_type="last_max_key"))
            if encoded_len > COW_CANDIDATE_KEY_MAX_BYTES:
                raise kernel.ValidationError(
                    "invalid_last_max_key",
                    f"last_max_key encoded size ({encoded_len}) exceeds {COW_CANDIDATE_KEY_MAX_BYTES}.",
                )
            object.__setattr__(self, "last_max_key", frozen_key)
        kernel.require_strict_int(self.dirs_written, "dirs_written", min_value=0)
        kernel.require_strict_int(
            self.pages_checkpointed, "pages_checkpointed", min_value=0, max_value=self.pages_written
        )
        _check_digest(self.dir_refs_chain_digest, name="dir_refs_chain_digest")
        if self.scan_cursor is not None:
            kernel.require_bounded_utf8(
                self.scan_cursor,
                "scan_cursor",
                max_bytes=COW_CANDIDATE_CURSOR_MAX_BYTES,
                allow_empty=True,
            )
        if self.manifest_path is not None:
            expected_path = candidate_manifest_rel(self.candidate_gen, self.target_rev)
            if self.manifest_path != expected_path:
                raise kernel.ValidationError(
                    "invalid_candidate_manifest_path",
                    f"manifest_path {self.manifest_path!r} != expected {expected_path!r}.",
                )
        _check_digest(self.manifest_digest, name="manifest_digest", optional=True)
        if (self.manifest_path is None) != (self.manifest_digest is None):
            raise kernel.ValidationError(
                "incomplete_candidate_manifest_ref",
                "manifest_path and manifest_digest must both be set or both be None.",
            )

    @property
    def is_finalized(self) -> bool:
        """Return ``True`` iff the invisible candidate manifest has been written and verified."""
        return self.manifest_path is not None and self.manifest_digest is not None

    def candidate_meta(self) -> dict[str, Any]:
        """Return authenticated candidate binding metadata stored in the candidate manifest."""
        return {
            "candidate_gen": self.candidate_gen,
            "source_evidence_digest": self.source_evidence_digest.value,
            "source_scope_rev": self.source_scope_rev,
            "target_rev": self.target_rev,
            "page_refs_chain_digest": self.page_refs_chain_digest.value,
            "page_count": self.pages_written,
            "entry_count": self.entries_written,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical fixed-size JSON mapping."""
        return {
            "candidate_gen": self.candidate_gen,
            "incarnation": self.incarnation,
            "target_rev": self.target_rev,
            "pages_written": self.pages_written,
            "entries_written": self.entries_written,
            "source_evidence_digest": self.source_evidence_digest.value,
            "source_scope_rev": self.source_scope_rev,
            "page_refs_chain_digest": self.page_refs_chain_digest.value,
            "last_max_key": None if self.last_max_key is None else _thaw(self.last_max_key),
            "dirs_written": self.dirs_written,
            "pages_checkpointed": self.pages_checkpointed,
            "dir_refs_chain_digest": self.dir_refs_chain_digest.value,
            "scan_cursor": self.scan_cursor,
            "manifest_path": self.manifest_path,
            "manifest_digest": None if self.manifest_digest is None else self.manifest_digest.value,
        }

    @classmethod
    def from_dict(cls, raw: object) -> CowCandidateState:
        """Strictly deserialize a ``CowCandidateState`` mapping."""
        try:
            p = _storage.require_mapping_exact_keys(raw, _CANDIDATE_STATE_KEYS, record_type="cow_candidate_state")
            return cls(
                candidate_gen=p["candidate_gen"],
                incarnation=p["incarnation"],
                target_rev=p["target_rev"],
                pages_written=p["pages_written"],
                entries_written=p["entries_written"],
                source_evidence_digest=kernel.Digest(p["source_evidence_digest"]),
                source_scope_rev=p["source_scope_rev"],
                page_refs_chain_digest=kernel.Digest(p["page_refs_chain_digest"]),
                last_max_key=None if p["last_max_key"] is None else tuple(p["last_max_key"]),
                dirs_written=p["dirs_written"],
                pages_checkpointed=p["pages_checkpointed"],
                dir_refs_chain_digest=kernel.Digest(p["dir_refs_chain_digest"]),
                scan_cursor=p["scan_cursor"],
                manifest_path=p["manifest_path"],
                manifest_digest=None if p["manifest_digest"] is None else kernel.Digest(p["manifest_digest"]),
            )
        except (_storage.StrictJsonError, kernel.ValidationError) as exc:
            raise _corrupt("corrupt_cow_candidate_state", str(exc), exc) from exc


@dataclass(frozen=True, slots=True)
class CowCandidateStepResult:
    """Resumable outcome of one bounded candidate staging or finalization step."""

    state: CowCandidateState
    committed: bool
    exhausted_reason: kernel.ExhaustionReason | None = None


class CowCandidateBuilder:
    """Incremental CoW candidate page builder keeping partial state invisible to readers."""

    def __init__(self, store: CowPageStore) -> None:
        if type(store) is not CowPageStore:
            raise kernel.ValidationError("invalid_cow_store", f"Expected CowPageStore, got {type(store).__name__}.")
        self._store = store

    @property
    def store(self) -> CowPageStore:
        return self._store

    def begin(
        self,
        *,
        incarnation: str | kernel.Incarnation,
        target_rev: int,
        source_evidence_digest: kernel.Digest,
        source_scope_rev: int,
        candidate_gen: str | None = None,
        scan_cursor: str | None = None,
    ) -> CowCandidateState:
        """Create initial fixed-size continuation state for a new invisible candidate generation."""
        inc_str = (
            incarnation.value if type(incarnation) is kernel.Incarnation else kernel.Incarnation(incarnation).value
        )
        gen = f"cand-{target_rev}-{secrets.token_hex(6)}" if candidate_gen is None else candidate_gen
        return CowCandidateState(
            candidate_gen=gen,
            incarnation=inc_str,
            target_rev=target_rev,
            pages_written=0,
            entries_written=0,
            source_evidence_digest=source_evidence_digest,
            source_scope_rev=source_scope_rev,
            page_refs_chain_digest=_initial_chain_digest(),
            scan_cursor=scan_cursor,
        )

    def append_page(
        self,
        state: CowCandidateState,
        *,
        entries: Sequence[Mapping[str, Any]],
        min_key: Sequence[Any],
        max_key: Sequence[Any],
        scan_cursor: str | None = None,
        budget: kernel.WorkBudget | None = None,
        max_bytes: int = COW_PAGE_MAX_BYTES,
    ) -> CowCandidateStepResult:
        """Write one invisible candidate page, validating key order and charging ``WorkBudget``."""
        if state.is_finalized:
            raise kernel.ValidationError("candidate_already_finalized", "Cannot append pages to a finalized candidate.")
        min_t = _freeze_seq(min_key, "min_key")
        max_t = _freeze_seq(max_key, "max_key")
        _validate_candidate_key_order(min_t, max_t, state.last_max_key)
        page_index = state.pages_written
        rel = candidate_page_rel(state.candidate_gen, page_index, state.target_rev)
        try:
            ref = self._store.write_page(
                incarnation=state.incarnation,
                page_rev=state.target_rev,
                page_index=page_index,
                entries=entries,
                min_key=min_t,
                max_key=max_t,
                rel_path=rel,
                max_bytes=max_bytes,
                budget=budget,
            )
        except ProjectionUnavailableError as exc:
            if exc.reason is not None and exc.reason.code == ProjectionReasonCode.BUDGET_EXHAUSTED.value:
                reason = None if budget is None else budget.snapshot().exhaustion_reason
                return CowCandidateStepResult(state=state, committed=False, exhausted_reason=reason)
            raise
        next_chain = _chain_page_ref_digest(state.page_refs_chain_digest, ref)
        next_state = replace(
            state,
            pages_written=page_index + 1,
            entries_written=state.entries_written + ref.entry_count,
            page_refs_chain_digest=next_chain,
            last_max_key=max_t,
            scan_cursor=scan_cursor,
        )
        return CowCandidateStepResult(state=next_state, committed=True)

    def _resolve_dir_index_rel(self, state: CowCandidateState) -> str:
        ext_rel = _candidate_dir_index_ext_rel(state.candidate_gen, state.dirs_written, state.pages_checkpointed)
        if (self._store._base_dir / ext_rel).exists():
            return ext_rel
        return candidate_dir_index_rel(state.candidate_gen, state.dirs_written)

    @staticmethod
    def _dir_verify_rel(candidate_gen: str, dir_index: int) -> str:
        return f"candidates/{candidate_gen}/dirs/v.{dir_index}.json"

    def _write_dir_verify_state(
        self,
        rel_path: str,
        payload: Mapping[str, Any],
        *,
        budget: kernel.WorkBudget | None,
    ) -> None:
        encoded = _storage.canonical_json_bytes(payload, record_type="cow_dir_verify")
        reservation = _reserve_budget(budget, max_operations=1, max_bytes=len(encoded), context=f"writing {rel_path}")
        try:
            target = self._store._base_dir / rel_path
            self._store._storage.ensure_directory(target.parent, mode=0o755)
            self._store._storage.atomic_replace_bytes(target, encoded, mode=0o644)
            if reservation is not None:
                reservation.commit(actual_operations=1, actual_bytes=len(encoded))
        finally:
            if reservation is not None and reservation.active:
                reservation.release()

    def _clear_dir_verify_state(self, rel_path: str) -> None:
        target = self._store._base_dir / rel_path
        try:
            target.unlink()
        except FileNotFoundError:
            pass

    def _resume_verify_existing_dir_node(
        self,
        state: CowCandidateState,
        *,
        dir_rel: str,
        v_rel: str,
        dir_refs_dicts: list[list[Any] | dict[str, Any]],
        base_page_chain: kernel.Digest,
        base_total_pages: int,
        base_total_entries: int,
        base_prev_max: tuple[Any, ...] | None,
        budget: kernel.WorkBudget | None,
        max_bytes: int,
        existing_node: Any = None,
        existing_raw_digest: kernel.Digest | None = None,
        initial_verified_refs: Sequence[CowPageRef] | None = None,
        initial_page_chain: kernel.Digest | None = None,
        initial_total_pages: int | None = None,
        initial_total_entries: int | None = None,
        initial_prev_max: tuple[Any, ...] | None = None,
    ) -> CowCandidateStepResult:
        start = state.pages_checkpointed
        if existing_node is None or existing_raw_digest is None:
            dir_read_limit = min(
                COW_PAGE_MAX_BYTES,
                max(4096, _bounded_file_bytes(self._store._base_dir / dir_rel)),
            )
            existing_node, existing_raw_digest, _ = self._store._read_dir_node_with_raw_digest(
                dir_rel, max_bytes=dir_read_limit, budget=budget
            )
        ex_refs = existing_node.page_refs
        max_allowed = min(COW_INLINE_PAGE_DIR_LIMIT, state.pages_written - start)
        if (
            existing_node.incarnation != state.incarnation
            or existing_node.dir_rev != state.target_rev
            or existing_node.dir_index != state.dirs_written
            or not ex_refs
            or len(ex_refs) > max_allowed
        ):
            raise _corrupt(
                "cow_candidate_artifact_mismatch",
                f"Existing candidate dir node {dir_rel!r} does not match candidate prefix bounds.",
            )

        if initial_verified_refs is not None:
            verified_count = len(initial_verified_refs)
            if ex_refs[:verified_count] != tuple(initial_verified_refs):
                raise _corrupt(
                    "cow_candidate_artifact_mismatch",
                    f"Existing candidate dir node {dir_rel!r} does not match candidate prefix.",
                )
            rebuilt_page_chain = initial_page_chain if initial_page_chain is not None else base_page_chain
            total_pages = initial_total_pages if initial_total_pages is not None else base_total_pages
            total_entries = initial_total_entries if initial_total_entries is not None else base_total_entries
            prev_max = initial_prev_max
            base_pending = False
        else:
            v_read_limit = min(
                max_bytes,
                max(4096, _bounded_file_bytes(self._store._base_dir / v_rel, cap=max_bytes)),
            )
            v_data, _ = self._store._read_json_measured(v_rel, v_read_limit, "cow_dir_verify", None, budget=budget)
            if (
                v_data.get("incarnation") != state.incarnation
                or type(v_data.get("target_rev")) is not int
                or v_data.get("target_rev") != state.target_rev
                or type(v_data.get("dir_index")) is not int
                or v_data.get("dir_index") != state.dirs_written
                or v_data.get("dir_rel") != dir_rel
                or v_data.get("dir_digest") != existing_raw_digest.value
                or type(v_data.get("start")) is not int
                or v_data.get("start") != start
                or type(v_data.get("target_len")) is not int
                or v_data.get("target_len") != len(ex_refs)
                or type(v_data.get("verified_count")) is not int
                or type(v_data.get("page_count")) is not int
                or type(v_data.get("entry_count")) is not int
            ):
                raise _corrupt(
                    "cow_candidate_artifact_mismatch",
                    f"Existing verify state {v_rel!r} does not match {dir_rel!r}.",
                )
            verified_count = kernel.require_strict_int(
                v_data.get("verified_count"), "verified_count", min_value=0, max_value=len(ex_refs)
            )
            rebuilt_page_chain = kernel.Digest(v_data["page_refs_chain_digest"])
            total_pages = kernel.require_strict_int(v_data.get("page_count"), "page_count", min_value=0)
            total_entries = kernel.require_strict_int(v_data.get("entry_count"), "entry_count", min_value=0)
            raw_pm = v_data.get("last_max_key")
            if raw_pm is not None and (not isinstance(raw_pm, list) or not raw_pm):
                raise _corrupt(
                    "cow_candidate_artifact_mismatch",
                    f"Existing verify state {v_rel!r} has invalid last_max_key.",
                )
            prev_max = None if raw_pm is None else tuple(raw_pm)
            raw_bp = v_data.get("base_pending", False)
            if type(raw_bp) is not bool:
                raise _corrupt(
                    "cow_candidate_artifact_mismatch",
                    f"Existing verify state {v_rel!r} has invalid base_pending.",
                )
            base_pending = raw_bp

        def _pause_with_verify_state() -> CowCandidateStepResult:
            v_payload: dict[str, Any] = {
                "incarnation": state.incarnation,
                "target_rev": state.target_rev,
                "dir_index": state.dirs_written,
                "dir_rel": dir_rel,
                "dir_digest": existing_raw_digest.value,
                "start": start,
                "target_len": len(ex_refs),
                "verified_count": verified_count,
                "page_refs_chain_digest": rebuilt_page_chain.value,
                "page_count": total_pages,
                "entry_count": total_entries,
                "last_max_key": None if prev_max is None else _thaw(prev_max),
            }
            if base_pending:
                v_payload["base_pending"] = True
            self._write_dir_verify_state(v_rel, v_payload, budget=budget)
            snap_after = budget.snapshot() if budget is not None else None
            return CowCandidateStepResult(
                state=state,
                committed=False,
                exhausted_reason=(
                    (snap_after.exhaustion_reason if snap_after is not None else None)
                    or kernel.ExhaustionReason.OPERATIONS
                ),
            )

        while verified_count < len(ex_refs):
            page_index = start + verified_count
            rel = candidate_page_rel(state.candidate_gen, page_index, state.target_rev)
            next_leaf_bytes = _bounded_file_bytes(self._store._base_dir / rel)
            if budget is not None:
                rem_ops = effective_remaining_ops(budget)
                rem_bytes = effective_remaining_bytes(budget)
                # Keep 2 ops for dir_index write+verify (or 1 op for verify_state write) + 1 op for this page read.
                if rem_ops < 3 or rem_bytes < next_leaf_bytes + 4096:
                    return _pause_with_verify_state()
            read_limit = min(COW_PAGE_MAX_BYTES, max(4096, next_leaf_bytes))
            env, _ = self._store.read_page_measured(rel, max_bytes=read_limit, budget=budget)
            if env.incarnation != state.incarnation or env.page_rev != state.target_rev or env.page_index != page_index:
                raise _corrupt("corrupt_cow_candidate_page", f"Candidate page identity mismatch at {rel}.")
            _validate_candidate_key_order(env.min_key, env.max_key, prev_max)
            pref = CowPageRef(rel, env.page_rev, env.min_key, env.max_key, env.entry_count, env.content_digest)
            if ex_refs[verified_count] != pref:
                raise _corrupt(
                    "cow_candidate_artifact_mismatch",
                    f"Existing candidate dir node {dir_rel!r} does not match candidate page {page_index}.",
                )
            rebuilt_page_chain = _chain_page_ref_digest(rebuilt_page_chain, pref)
            total_pages += 1
            total_entries += pref.entry_count
            prev_max = env.max_key
            verified_count += 1

        if (
            existing_node.min_key != ex_refs[0].min_key
            or existing_node.max_key != ex_refs[-1].max_key
            or existing_node.entry_count != sum(r.entry_count for r in ex_refs)
        ):
            raise _corrupt(
                "cow_candidate_artifact_mismatch",
                f"Existing candidate dir node {dir_rel!r} header does not match verified page refs.",
            )
        if state.dirs_written > 0 and not dir_refs_dicts:
            prev_idx_rel = self._resolve_dir_index_rel(state)
            prev_read_limit = min(
                max_bytes,
                max(4096, _bounded_file_bytes(self._store._base_dir / prev_idx_rel, cap=max_bytes)),
            )
            if budget is not None and (
                effective_remaining_ops(budget) < 3 or effective_remaining_bytes(budget) < prev_read_limit + 4096
            ):
                return _pause_with_verify_state()
            prev_idx, _ = self._store._read_json_measured(
                prev_idx_rel, prev_read_limit, "cow_dir_index", None, budget=budget
            )
            if prev_idx.get("dir_refs_chain_digest") != state.dir_refs_chain_digest.value:
                raise _corrupt(
                    "cow_candidate_dir_chain_mismatch",
                    f"Candidate {state.candidate_gen!r} dir index chain digest mismatch.",
                )
            decoded_prev = [
                _decode_dir_index_entry(raw_dref, candidate_gen=state.candidate_gen, target_rev=state.target_rev)
                for raw_dref in prev_idx["dir_refs"]
            ]
            rebuilt_prev_chain = _initial_chain_digest()
            for prev_dref in decoded_prev:
                rebuilt_prev_chain = _chain_dir_ref_digest(rebuilt_prev_chain, prev_dref)
            if rebuilt_prev_chain != state.dir_refs_chain_digest:
                raise _corrupt(
                    "cow_candidate_dir_chain_mismatch",
                    f"Candidate {state.candidate_gen!r} dir_refs payload does not match dir_refs_chain_digest.",
                )
            dir_refs_dicts = [
                _encode_dir_index_entry(d, candidate_gen=state.candidate_gen, target_rev=state.target_rev)
                for d in decoded_prev
            ]
            if base_pending:
                rebuilt_page_chain = kernel.Digest(prev_idx["page_refs_chain_digest"])
                total_pages = int(prev_idx["page_count"])
                total_entries = int(prev_idx["entry_count"])
                cur_prev_max: tuple[Any, ...] | None = (
                    None if prev_idx["last_max_key"] is None else tuple(prev_idx["last_max_key"])
                )
                for pref in ex_refs:
                    _validate_candidate_key_order(pref.min_key, pref.max_key, cur_prev_max)
                    cur_prev_max = pref.max_key
                    rebuilt_page_chain = _chain_page_ref_digest(rebuilt_page_chain, pref)
                    total_pages += 1
                    total_entries += pref.entry_count
                prev_max = cur_prev_max
        dir_ref = CowDirRef(
            dir_path=dir_rel,
            dir_rev=existing_node.dir_rev,
            min_key=existing_node.min_key,
            max_key=existing_node.max_key,
            entry_count=existing_node.entry_count,
            page_count=len(ex_refs),
            content_digest=existing_raw_digest,
        )
        new_dir_chain = _chain_dir_ref_digest(state.dir_refs_chain_digest, dir_ref)
        dir_refs_dicts.append(
            _encode_dir_index_entry(dir_ref, candidate_gen=state.candidate_gen, target_rev=state.target_rev)
        )
        new_dirs_written = state.dirs_written + 1
        idx_payload = {
            "dir_refs": dir_refs_dicts,
            "dir_refs_chain_digest": new_dir_chain.value,
            "page_refs_chain_digest": rebuilt_page_chain.value,
            "page_count": total_pages,
            "entry_count": total_entries,
            "last_max_key": None if prev_max is None else _thaw(prev_max),
        }
        idx_encoded = _storage.canonical_json_bytes(idx_payload, record_type="cow_dir_index")
        if len(idx_encoded) > max_bytes:
            raise _storage.RecordSizeError("cow_dir_index", len(idx_encoded), max_bytes)
        if budget is not None and (
            effective_remaining_ops(budget) < 2 or effective_remaining_bytes(budget) < len(idx_encoded)
        ):
            return _pause_with_verify_state()
        self._store._write(candidate_dir_index_rel(state.candidate_gen, new_dirs_written), idx_encoded, budget=budget)
        self._clear_dir_verify_state(v_rel)
        next_state = replace(
            state,
            dirs_written=new_dirs_written,
            pages_checkpointed=start + len(ex_refs),
            dir_refs_chain_digest=new_dir_chain,
        )
        return CowCandidateStepResult(state=next_state, committed=False)

    def _checkpoint_next_dir_node(
        self,
        state: CowCandidateState,
        *,
        chunk_size: int,
        budget: kernel.WorkBudget | None,
        max_bytes: int,
    ) -> CowCandidateStepResult:
        v_rel = self._dir_verify_rel(state.candidate_gen, state.dirs_written)
        fresh_dir_rel = candidate_dir_node_rel(state.candidate_gen, state.dirs_written, state.target_rev)
        if (self._store._base_dir / v_rel).exists():
            # Defer reading prev_idx until all leaf pages are verified so it cannot crowd out
            # leaf verification under tight sub-budgets (e.g. sub_bytes = 139_264).
            return self._resume_verify_existing_dir_node(
                state,
                dir_rel=fresh_dir_rel,
                v_rel=v_rel,
                dir_refs_dicts=[],
                base_page_chain=_initial_chain_digest(),
                base_total_pages=0,
                base_total_entries=0,
                base_prev_max=None,
                budget=budget,
                max_bytes=max_bytes,
            )

        start = state.pages_checkpointed
        first_leaf_rel = candidate_page_rel(state.candidate_gen, start, state.target_rev)
        first_leaf_bytes = _bounded_file_bytes(self._store._base_dir / first_leaf_rel, cap=COW_PAGE_MAX_BYTES)
        if state.dirs_written > 0 and budget is not None:
            prev_idx_rel = self._resolve_dir_index_rel(state)
            prev_idx_bytes = _bounded_file_bytes(self._store._base_dir / prev_idx_rel, cap=max_bytes)
            if 2 * prev_idx_bytes + first_leaf_bytes + 6144 > effective_remaining_bytes(budget):
                # 2-turn split: pack as many consecutive leaf refs as fit in Turn 1 without reading
                # prev_idx (reserving headroom for write_dir_node + _write_dir_verify_state), then
                # Turn 2 resumes via v_rel (0 leaf reads) to read prev_idx + write dir_index.
                if effective_remaining_ops(budget) < 3 or effective_remaining_bytes(budget) < first_leaf_bytes + 4096:
                    snap = budget.snapshot()
                    return CowCandidateStepResult(
                        state=state,
                        committed=False,
                        exhausted_reason=snap.exhaustion_reason
                        or (
                            kernel.ExhaustionReason.OPERATIONS
                            if effective_remaining_ops(budget) < 3
                            else kernel.ExhaustionReason.BYTES
                        ),
                    )
                split_max = min(chunk_size, COW_INLINE_PAGE_DIR_LIMIT, state.pages_written - start)
                turn2_budget = budget.policy.bytes_limit
                turn2_dir_cap = max(2048, turn2_budget - 2 * prev_idx_bytes - 4096)
                batch_refs: list[CowPageRef] = []
                batch_chain = _initial_chain_digest()
                batch_entries = 0
                batch_prev_max: tuple[Any, ...] | None = None
                est_batch_bytes = _COW_DIR_NODE_HEADER_RESERVE
                for offset in range(split_max):
                    p_idx = start + offset
                    p_rel = candidate_page_rel(state.candidate_gen, p_idx, state.target_rev)
                    p_bytes = _bounded_file_bytes(self._store._base_dir / p_rel, cap=COW_PAGE_MAX_BYTES)
                    if batch_refs and (
                        effective_remaining_ops(budget) < 4
                        or effective_remaining_bytes(budget) < p_bytes + est_batch_bytes + 4096
                    ):
                        break
                    leaf_limit = min(COW_PAGE_MAX_BYTES, max(4096, p_bytes))
                    env, _ = self._store.read_page_measured(p_rel, max_bytes=leaf_limit, budget=budget)
                    if (
                        env.incarnation != state.incarnation
                        or env.page_rev != state.target_rev
                        or env.page_index != p_idx
                    ):
                        raise _corrupt("corrupt_cow_candidate_page", f"Candidate page identity mismatch at {p_rel}.")
                    pref = CowPageRef(
                        p_rel, env.page_rev, env.min_key, env.max_key, env.entry_count, env.content_digest
                    )
                    ref_bytes = len(_storage.canonical_json_bytes(pref.to_dict(), record_type="cow_page_ref")) + 1
                    if batch_refs and (
                        est_batch_bytes + ref_bytes > COW_PAGE_MAX_BYTES or est_batch_bytes + ref_bytes > turn2_dir_cap
                    ):
                        break
                    if batch_prev_max is not None:
                        _validate_candidate_key_order(pref.min_key, pref.max_key, batch_prev_max)
                    batch_prev_max = pref.max_key
                    batch_refs.append(pref)
                    batch_chain = _chain_page_ref_digest(batch_chain, pref)
                    batch_entries += pref.entry_count
                    est_batch_bytes += ref_bytes
                try:
                    dir_ref = self._store.write_dir_node(
                        incarnation=state.incarnation,
                        dir_rev=state.target_rev,
                        dir_index=state.dirs_written,
                        page_refs=batch_refs,
                        rel_path=fresh_dir_rel,
                        budget=budget,
                    )
                    dir_digest = dir_ref.content_digest
                    target_len = len(batch_refs)
                    verified_count = len(batch_refs)
                except _storage.AlreadyExistsError as exc:
                    dir_read_limit = min(
                        COW_PAGE_MAX_BYTES,
                        max(4096, _bounded_file_bytes(self._store._base_dir / fresh_dir_rel)),
                    )
                    existing_node, existing_raw_digest, _ = self._store._read_dir_node_with_raw_digest(
                        fresh_dir_rel, max_bytes=dir_read_limit, budget=budget
                    )
                    ex_refs = existing_node.page_refs
                    max_allowed = min(COW_INLINE_PAGE_DIR_LIMIT, state.pages_written - start)
                    if (
                        existing_node.incarnation != state.incarnation
                        or existing_node.dir_rev != state.target_rev
                        or existing_node.dir_index != state.dirs_written
                        or not ex_refs
                        or len(ex_refs) > max_allowed
                    ):
                        raise _corrupt(
                            "cow_candidate_artifact_mismatch",
                            f"Existing candidate dir node {fresh_dir_rel!r} does not match candidate prefix bounds.",
                            exc,
                        ) from exc
                    prefix_len = min(len(ex_refs), len(batch_refs))
                    if ex_refs[:prefix_len] != tuple(batch_refs[:prefix_len]):
                        raise _corrupt(
                            "cow_candidate_artifact_mismatch",
                            f"Existing candidate dir node {fresh_dir_rel!r} does not match candidate prefix.",
                            exc,
                        ) from exc
                    batch_refs = batch_refs[:prefix_len]
                    batch_chain = _initial_chain_digest()
                    batch_entries = 0
                    for pref in batch_refs:
                        batch_chain = _chain_page_ref_digest(batch_chain, pref)
                        batch_entries += pref.entry_count
                    dir_digest = existing_raw_digest
                    target_len = len(ex_refs)
                    verified_count = prefix_len
                self._write_dir_verify_state(
                    v_rel,
                    {
                        "incarnation": state.incarnation,
                        "target_rev": state.target_rev,
                        "dir_index": state.dirs_written,
                        "dir_rel": fresh_dir_rel,
                        "dir_digest": dir_digest.value,
                        "start": start,
                        "target_len": target_len,
                        "verified_count": verified_count,
                        "page_refs_chain_digest": batch_chain.value,
                        "page_count": len(batch_refs),
                        "entry_count": batch_entries,
                        "last_max_key": _thaw(batch_refs[-1].max_key),
                        "base_pending": True,
                    },
                    budget=budget,
                )
                return CowCandidateStepResult(
                    state=state,
                    committed=False,
                    exhausted_reason=kernel.ExhaustionReason.BYTES,
                )

        extending_tail = False
        tail_refs: tuple[CowPageRef, ...] = ()
        if state.dirs_written > 0:
            prev_idx_rel = self._resolve_dir_index_rel(state)
            prev_read_limit = min(
                max_bytes,
                max(4096, _bounded_file_bytes(self._store._base_dir / prev_idx_rel, cap=max_bytes)),
            )
            prev_idx, _ = self._store._read_json_measured(
                prev_idx_rel, prev_read_limit, "cow_dir_index", None, budget=budget
            )
            if prev_idx.get("dir_refs_chain_digest") != state.dir_refs_chain_digest.value:
                raise _corrupt(
                    "cow_candidate_dir_chain_mismatch",
                    f"Candidate {state.candidate_gen!r} dir index chain digest mismatch.",
                )
            decoded_prev = [
                _decode_dir_index_entry(raw_dref, candidate_gen=state.candidate_gen, target_rev=state.target_rev)
                for raw_dref in prev_idx["dir_refs"]
            ]
            rebuilt_prev_chain = _initial_chain_digest()
            for prev_dref in decoded_prev:
                rebuilt_prev_chain = _chain_dir_ref_digest(rebuilt_prev_chain, prev_dref)
            if rebuilt_prev_chain != state.dir_refs_chain_digest:
                raise _corrupt(
                    "cow_candidate_dir_chain_mismatch",
                    f"Candidate {state.candidate_gen!r} dir_refs payload does not match dir_refs_chain_digest.",
                )
            dir_refs_dicts = [
                _encode_dir_index_entry(d, candidate_gen=state.candidate_gen, target_rev=state.target_rev)
                for d in decoded_prev
            ]
            rebuilt_page_chain = kernel.Digest(prev_idx["page_refs_chain_digest"])
            total_pages = int(prev_idx["page_count"])
            total_entries = int(prev_idx["entry_count"])
            prev_max: tuple[Any, ...] | None = (
                None if prev_idx["last_max_key"] is None else tuple(prev_idx["last_max_key"])
            )
            cur_dir_index_bytes = len(
                _storage.canonical_json_bytes({**prev_idx, "dir_refs": dir_refs_dicts}, record_type="cow_dir_index")
            )
        else:
            dir_refs_dicts = []
            rebuilt_page_chain = _initial_chain_digest()
            total_pages = 0
            total_entries = 0
            prev_max = None
            cur_dir_index_bytes = 512
        if state.dirs_written > 0:
            tail_dref = _decode_dir_index_entry(
                dir_refs_dicts[-1], candidate_gen=state.candidate_gen, target_rev=state.target_rev
            )
            if tail_dref.page_count < COW_INLINE_PAGE_DIR_LIMIT:
                can_extend = True
                if budget is not None:
                    tail_bytes = _bounded_file_bytes(self._store._base_dir / tail_dref.dir_path)
                    can_extend = budget.can_admit(
                        max_operations=6,
                        max_bytes=tail_bytes
                        + max(COW_PAGE_MAX_BYTES, first_leaf_bytes + tail_bytes + cur_dir_index_bytes + 4096),
                    )
                if can_extend:
                    tail_node, tail_raw_digest, _ = self._store._read_dir_node_with_raw_digest(
                        tail_dref.dir_path, budget=budget
                    )
                    if tail_raw_digest != tail_dref.content_digest:
                        raise _corrupt(
                            "cow_dir_node_digest_mismatch",
                            f"Tail dir node digest mismatch for {tail_dref.dir_path}.",
                        )
                    tail_est = _COW_DIR_NODE_HEADER_RESERVE + sum(
                        len(_storage.canonical_json_bytes(r.to_dict(), record_type="cow_page_ref")) + 1
                        for r in tail_node.page_refs
                    )
                    if tail_est < COW_PAGE_MAX_BYTES:
                        extending_tail = True
                        tail_refs = tail_node.page_refs

        max_new = min(chunk_size, COW_INLINE_PAGE_DIR_LIMIT - len(tail_refs)) if extending_tail else chunk_size
        end = min(state.pages_written, start + max_new)
        new_refs: list[CowPageRef] = []
        est_node_bytes = (
            _COW_DIR_NODE_HEADER_RESERVE
            + sum(len(_storage.canonical_json_bytes(r.to_dict(), record_type="cow_page_ref")) + 1 for r in tail_refs)
            if extending_tail
            else _COW_DIR_NODE_HEADER_RESERVE
        )
        actual_end = start
        for page_index in range(start, end):
            if budget is not None and (new_refs or extending_tail):
                # Keep 4 ops for dir_node + dir_index write/verify pair on replay + 1 op for this leaf read.
                next_leaf_bytes = _bounded_file_bytes(
                    self._store._base_dir / candidate_page_rel(state.candidate_gen, page_index, state.target_rev)
                )
                write_reserve = max(
                    COW_PAGE_MAX_BYTES,
                    next_leaf_bytes + est_node_bytes + cur_dir_index_bytes + 4096,
                )
                if not budget.can_admit(max_operations=5, max_bytes=write_reserve):
                    break
            rel = candidate_page_rel(state.candidate_gen, page_index, state.target_rev)
            env, _ = self._store.read_page_measured(rel, budget=budget)
            if env.incarnation != state.incarnation or env.page_rev != state.target_rev or env.page_index != page_index:
                raise _corrupt("corrupt_cow_candidate_page", f"Candidate page identity mismatch at {rel}.")
            pref = CowPageRef(rel, env.page_rev, env.min_key, env.max_key, env.entry_count, env.content_digest)
            ref_bytes = len(_storage.canonical_json_bytes(pref.to_dict(), record_type="cow_page_ref")) + 1
            if (new_refs or extending_tail) and est_node_bytes + ref_bytes > COW_PAGE_MAX_BYTES:
                break
            _validate_candidate_key_order(env.min_key, env.max_key, prev_max)
            prev_max = env.max_key
            rebuilt_page_chain = _chain_page_ref_digest(rebuilt_page_chain, pref)
            total_pages += 1
            total_entries += pref.entry_count
            new_refs.append(pref)
            est_node_bytes += ref_bytes
            actual_end = page_index + 1
        end = actual_end
        if extending_tail and not new_refs:
            # Tail dir node is full by bytes (or budget stopped before extending); start a fresh dir node.
            fallthrough_reserve = max(
                COW_PAGE_MAX_BYTES,
                first_leaf_bytes + _COW_DIR_NODE_HEADER_RESERVE + cur_dir_index_bytes + 4096,
            )
            if budget is not None and not budget.can_admit(
                max_operations=5,
                max_bytes=fallthrough_reserve,
            ):
                snap = budget.snapshot()
                return CowCandidateStepResult(
                    state=state,
                    committed=False,
                    exhausted_reason=snap.exhaustion_reason or kernel.ExhaustionReason.BYTES,
                )
            extending_tail = False
            tail_refs = ()
            rel = candidate_page_rel(state.candidate_gen, start, state.target_rev)
            env, _ = self._store.read_page_measured(rel, budget=budget)
            if env.incarnation != state.incarnation or env.page_rev != state.target_rev or env.page_index != start:
                raise _corrupt("corrupt_cow_candidate_page", f"Candidate page identity mismatch at {rel}.")
            _validate_candidate_key_order(env.min_key, env.max_key, prev_max)
            prev_max = env.max_key
            pref = CowPageRef(rel, env.page_rev, env.min_key, env.max_key, env.entry_count, env.content_digest)
            rebuilt_page_chain = _chain_page_ref_digest(rebuilt_page_chain, pref)
            total_pages += 1
            total_entries += pref.entry_count
            new_refs = [pref]
            est_node_bytes = (
                _COW_DIR_NODE_HEADER_RESERVE
                + len(_storage.canonical_json_bytes(pref.to_dict(), record_type="cow_page_ref"))
                + 1
            )
            end = start + 1
        refs = [*tail_refs, *new_refs]
        # Reserve capacity check: 2 ops for fresh dir_node + dir_index writes, plus 1 verify op for each
        # artifact that already exists on disk (replay), so the pair never splits.
        if budget is not None:
            snap = budget.snapshot()
            remaining_ops = effective_remaining_ops(budget)
            remaining_bytes = effective_remaining_bytes(budget)
            if extending_tail:
                _pair_dir_rel = _candidate_dir_node_ext_rel(
                    state.candidate_gen, state.dirs_written - 1, end, state.target_rev
                )
                _pair_idx_rel = _candidate_dir_index_ext_rel(state.candidate_gen, state.dirs_written, end)
            else:
                _pair_dir_rel = candidate_dir_node_rel(state.candidate_gen, state.dirs_written, state.target_rev)
                _pair_idx_rel = candidate_dir_index_rel(state.candidate_gen, state.dirs_written + 1)
            needed_pair_ops = (
                2
                + int((self._store._base_dir / _pair_dir_rel).exists())
                + int((self._store._base_dir / _pair_idx_rel).exists())
            )
            needed_pair_bytes = est_node_bytes + cur_dir_index_bytes + 4096
            if remaining_ops < needed_pair_ops or remaining_bytes < needed_pair_bytes:
                return CowCandidateStepResult(
                    state=state,
                    committed=False,
                    exhausted_reason=snap.exhaustion_reason
                    or (
                        kernel.ExhaustionReason.OPERATIONS
                        if remaining_ops < needed_pair_ops
                        else kernel.ExhaustionReason.BYTES
                    ),
                )
        if extending_tail:
            dir_index = state.dirs_written - 1
            dir_rel = _candidate_dir_node_ext_rel(state.candidate_gen, dir_index, end, state.target_rev)
            try:
                dir_ref = self._store.write_dir_node(
                    incarnation=state.incarnation,
                    dir_rev=state.target_rev,
                    dir_index=dir_index,
                    page_refs=refs,
                    rel_path=dir_rel,
                    budget=budget,
                )
            except _storage.AlreadyExistsError as exc:
                existing_node, existing_raw_digest, _ = self._store._read_dir_node_with_raw_digest(
                    dir_rel, budget=budget
                )
                verified_refs = tuple(refs)
                if (
                    existing_node.incarnation != state.incarnation
                    or existing_node.dir_rev != state.target_rev
                    or existing_node.dir_index != dir_index
                    or existing_node.page_refs != verified_refs
                    or existing_node.min_key != verified_refs[0].min_key
                    or existing_node.max_key != verified_refs[-1].max_key
                    or existing_node.entry_count != sum(r.entry_count for r in verified_refs)
                ):
                    raise _corrupt(
                        "cow_candidate_artifact_mismatch",
                        f"Existing extended dir node {dir_rel!r} does not match expected page refs.",
                        exc,
                    ) from exc
                dir_ref = CowDirRef(
                    dir_path=dir_rel,
                    dir_rev=existing_node.dir_rev,
                    min_key=existing_node.min_key,
                    max_key=existing_node.max_key,
                    entry_count=existing_node.entry_count,
                    page_count=len(verified_refs),
                    content_digest=existing_raw_digest,
                )
            dir_refs_dicts[-1] = _encode_dir_index_entry(
                dir_ref, candidate_gen=state.candidate_gen, target_rev=state.target_rev
            )
            new_dir_chain = _initial_chain_digest()
            for raw_dref in dir_refs_dicts:
                new_dir_chain = _chain_dir_ref_digest(
                    new_dir_chain,
                    _decode_dir_index_entry(raw_dref, candidate_gen=state.candidate_gen, target_rev=state.target_rev),
                )
            new_dirs_written = state.dirs_written
            idx_rel = _candidate_dir_index_ext_rel(state.candidate_gen, new_dirs_written, end)
            idx_payload = {
                "dir_refs": dir_refs_dicts,
                "dir_refs_chain_digest": new_dir_chain.value,
                "page_refs_chain_digest": rebuilt_page_chain.value,
                "page_count": total_pages,
                "entry_count": total_entries,
                "last_max_key": None if prev_max is None else _thaw(prev_max),
            }
            idx_encoded = _storage.canonical_json_bytes(idx_payload, record_type="cow_dir_index")
            if len(idx_encoded) > max_bytes:
                raise _storage.RecordSizeError("cow_dir_index", len(idx_encoded), max_bytes)
            self._store._write(idx_rel, idx_encoded, budget=budget)
            next_state = replace(
                state,
                dirs_written=new_dirs_written,
                pages_checkpointed=end,
                dir_refs_chain_digest=new_dir_chain,
            )
            return CowCandidateStepResult(state=next_state, committed=False)
        dir_rel = candidate_dir_node_rel(state.candidate_gen, state.dirs_written, state.target_rev)
        try:
            dir_ref = self._store.write_dir_node(
                incarnation=state.incarnation,
                dir_rev=state.target_rev,
                dir_index=state.dirs_written,
                page_refs=refs,
                rel_path=dir_rel,
                budget=budget,
            )
        except _storage.AlreadyExistsError as exc:
            # A prior slice crashed or exhausted budget after writing dir_node (possibly with a smaller
            # or larger budget-scaled chunk_size) and before writing dir_index. Reuse it only if it is
            # an exact verified prefix of the candidate pages starting at `start`; otherwise fail closed.
            existing_node, existing_raw_digest, _ = self._store._read_dir_node_with_raw_digest(dir_rel, budget=budget)
            ex_refs = existing_node.page_refs
            max_allowed = min(COW_INLINE_PAGE_DIR_LIMIT, state.pages_written - start)
            if (
                existing_node.incarnation != state.incarnation
                or existing_node.dir_rev != state.target_rev
                or existing_node.dir_index != state.dirs_written
                or not ex_refs
                or len(ex_refs) > max_allowed
            ):
                raise _corrupt(
                    "cow_candidate_artifact_mismatch",
                    f"Existing candidate dir node {dir_rel!r} does not match candidate prefix bounds.",
                    exc,
                ) from exc
            # Large-to-small resume: verify any additional candidate pages covered by existing_node incrementally.
            if len(ex_refs) > len(refs):
                return self._resume_verify_existing_dir_node(
                    state,
                    dir_rel=dir_rel,
                    v_rel=v_rel,
                    dir_refs_dicts=dir_refs_dicts,
                    base_page_chain=rebuilt_page_chain,
                    base_total_pages=total_pages,
                    base_total_entries=total_entries,
                    base_prev_max=prev_max,
                    budget=budget,
                    max_bytes=max_bytes,
                    existing_node=existing_node,
                    existing_raw_digest=existing_raw_digest,
                    initial_verified_refs=refs,
                    initial_page_chain=rebuilt_page_chain,
                    initial_total_pages=total_pages,
                    initial_total_entries=total_entries,
                    initial_prev_max=prev_max,
                )
            verified_refs = tuple(refs[: len(ex_refs)])
            if (
                ex_refs != verified_refs
                or existing_node.min_key != verified_refs[0].min_key
                or existing_node.max_key != verified_refs[-1].max_key
                or existing_node.entry_count != sum(r.entry_count for r in verified_refs)
            ):
                raise _corrupt(
                    "cow_candidate_artifact_mismatch",
                    f"Existing candidate dir node {dir_rel!r} does not match candidate prefix.",
                    exc,
                ) from exc
            # Recompute cumulative state over the exact verified prefix actually stored in `dir_rel`.
            if state.dirs_written > 0:
                rebuilt_page_chain = kernel.Digest(prev_idx["page_refs_chain_digest"])
                total_pages = int(prev_idx["page_count"])
                total_entries = int(prev_idx["entry_count"])
            else:
                rebuilt_page_chain = _initial_chain_digest()
                total_pages = 0
                total_entries = 0
            for pref in verified_refs:
                rebuilt_page_chain = _chain_page_ref_digest(rebuilt_page_chain, pref)
                total_pages += 1
                total_entries += pref.entry_count
            prev_max = verified_refs[-1].max_key
            end = start + len(verified_refs)
            dir_ref = CowDirRef(
                dir_path=dir_rel,
                dir_rev=existing_node.dir_rev,
                min_key=existing_node.min_key,
                max_key=existing_node.max_key,
                entry_count=existing_node.entry_count,
                page_count=len(verified_refs),
                content_digest=existing_raw_digest,
            )
        new_dir_chain = _chain_dir_ref_digest(state.dir_refs_chain_digest, dir_ref)
        dir_refs_dicts.append(
            _encode_dir_index_entry(dir_ref, candidate_gen=state.candidate_gen, target_rev=state.target_rev)
        )
        new_dirs_written = state.dirs_written + 1
        idx_payload = {
            "dir_refs": dir_refs_dicts,
            "dir_refs_chain_digest": new_dir_chain.value,
            "page_refs_chain_digest": rebuilt_page_chain.value,
            "page_count": total_pages,
            "entry_count": total_entries,
            "last_max_key": None if prev_max is None else _thaw(prev_max),
        }
        idx_encoded = _storage.canonical_json_bytes(idx_payload, record_type="cow_dir_index")
        if len(idx_encoded) > max_bytes:
            raise _storage.RecordSizeError("cow_dir_index", len(idx_encoded), max_bytes)
        self._store._write(candidate_dir_index_rel(state.candidate_gen, new_dirs_written), idx_encoded, budget=budget)
        next_state = replace(
            state,
            dirs_written=new_dirs_written,
            pages_checkpointed=end,
            dir_refs_chain_digest=new_dir_chain,
        )
        return CowCandidateStepResult(state=next_state, committed=False)

    def finalize_manifest(
        self,
        state: CowCandidateState,
        *,
        extra_fields: Mapping[str, Any] | None = None,
        budget: kernel.WorkBudget | None = None,
        max_bytes: int = COW_MANIFEST_MAX_BYTES,
        checkpoint_refs: int = COW_CANDIDATE_CHECKPOINT_REFS,
    ) -> CowCandidateStepResult:
        """Incrementally checkpoint candidate dir nodes and write the bound candidate manifest.

        Phase A checkpoints bounded chunks of ``checkpoint_refs`` pages into immutable dir nodes
        plus a cumulative ``dir_index.<k>.json`` (bounded by ``COW_MANIFEST_MAX_BYTES``).
        Phase B is strictly O(1) (1 dir-index read + 1 manifest write) regardless of page count.
        """
        if state.is_finalized:
            return CowCandidateStepResult(state=state, committed=True)
        chunk_size = kernel.require_strict_int(
            checkpoint_refs, "checkpoint_refs", min_value=1, max_value=COW_INLINE_PAGE_DIR_LIMIT
        )
        if extra_fields is not None and (not isinstance(extra_fields, Mapping) or "candidate_meta" in extra_fields):
            raise kernel.ValidationError("invalid_extra_fields", "extra_fields invalid or reserves candidate_meta.")

        current = state
        try:
            # Phase A: incrementally flush bounded immutable dir-node + dir-index checkpoints.
            while current.pages_checkpointed < current.pages_written:
                step = self._checkpoint_next_dir_node(
                    current, chunk_size=chunk_size, budget=budget, max_bytes=max_bytes
                )
                current = step.state
                if step.exhausted_reason is not None:
                    return CowCandidateStepResult(
                        state=current,
                        committed=False,
                        exhausted_reason=step.exhausted_reason,
                    )

            # Phase B: strictly O(1) — read only the latest cumulative dir_index and write manifest.
            dir_refs: list[CowDirRef] = []
            if current.dirs_written > 0:
                idx_rel = self._resolve_dir_index_rel(current)
                idx_read_limit = min(
                    max_bytes,
                    max(4096, _bounded_file_bytes(self._store._base_dir / idx_rel, cap=max_bytes)),
                )
                idx, _ = self._store._read_json_measured(idx_rel, idx_read_limit, "cow_dir_index", None, budget=budget)
                if idx.get("dir_refs_chain_digest") != current.dir_refs_chain_digest.value:
                    raise _corrupt(
                        "cow_candidate_dir_chain_mismatch",
                        f"Candidate {current.candidate_gen!r} dir chain digest mismatch.",
                    )
                if idx.get("page_refs_chain_digest") != current.page_refs_chain_digest.value:
                    raise _corrupt(
                        "cow_candidate_chain_mismatch",
                        f"Candidate {current.candidate_gen!r} page chain digest mismatch.",
                    )
                if idx.get("page_count") != current.pages_written or idx.get("entry_count") != current.entries_written:
                    raise _corrupt(
                        "cow_candidate_count_mismatch",
                        f"Candidate {current.candidate_gen!r} counts mismatch.",
                    )
                dir_refs = [
                    _decode_dir_index_entry(item, candidate_gen=current.candidate_gen, target_rev=current.target_rev)
                    for item in idx["dir_refs"]
                ]
                if len(dir_refs) != current.dirs_written:
                    raise _corrupt(
                        "cow_candidate_dir_chain_mismatch",
                        f"Candidate {current.candidate_gen!r} dir index count ({len(dir_refs)}) != {current.dirs_written}.",
                    )
                rebuilt_dir_chain = _initial_chain_digest()
                for dref in dir_refs:
                    rebuilt_dir_chain = _chain_dir_ref_digest(rebuilt_dir_chain, dref)
                if rebuilt_dir_chain != current.dir_refs_chain_digest:
                    raise _corrupt(
                        "cow_candidate_dir_chain_mismatch",
                        f"Candidate {current.candidate_gen!r} dir_refs payload does not match dir_refs_chain_digest.",
                    )
            elif current.pages_written != 0 or current.entries_written != 0:
                raise _corrupt(
                    "cow_candidate_count_mismatch",
                    f"Candidate {current.candidate_gen!r} missing dir checkpoints.",
                )

            manifest_extras = {
                **(dict(extra_fields) if extra_fields is not None else {}),
                "candidate_meta": current.candidate_meta(),
            }
            manifest_rel = candidate_manifest_rel(current.candidate_gen, current.target_rev)
            written_rel, written_digest = self._store.write_manifest_with_dir_refs(
                incarnation=current.incarnation,
                rev=current.target_rev,
                dir_refs=dir_refs,
                extra_fields=manifest_extras,
                rel_path=manifest_rel,
                max_bytes=max_bytes,
                budget=budget,
            )
        except ProjectionUnavailableError as exc:
            if exc.reason is not None and exc.reason.code == ProjectionReasonCode.BUDGET_EXHAUSTED.value:
                reason = None if budget is None else budget.snapshot().exhaustion_reason
                return CowCandidateStepResult(state=current, committed=False, exhausted_reason=reason)
            raise
        final_state = replace(current, manifest_path=written_rel, manifest_digest=written_digest)
        return CowCandidateStepResult(state=final_state, committed=True)


__all__ = (
    "COW_CANDIDATE_CHECKPOINT_REFS",
    "COW_CANDIDATE_CURSOR_MAX_BYTES",
    "COW_CANDIDATE_GEN_RE",
    "COW_CANDIDATE_KEY_MAX_BYTES",
    "COW_CANDIDATE_META_KEYS",
    "COW_INLINE_PAGE_DIR_LIMIT",
    "COW_MANIFEST_MAX_BYTES",
    "COW_PAGE_MAX_BYTES",
    "COW_PAGE_SCHEMA_VERSION",
    "CowCandidateBuilder",
    "CowCandidateState",
    "CowCandidateStepResult",
    "CowDirRef",
    "CowPageDirNode",
    "CowPageEnvelope",
    "CowPageRef",
    "CowPageStore",
    "candidate_dir_index_rel",
    "candidate_dir_node_rel",
    "candidate_dir_rel",
    "candidate_manifest_rel",
    "candidate_page_rel",
    "effective_remaining_bytes",
    "effective_remaining_ops",
)
