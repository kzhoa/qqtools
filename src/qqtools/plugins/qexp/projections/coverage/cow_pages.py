"""Immutable Copy-on-Write sorted page, 2-level directory, and manifest storage."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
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
_ZERO_DIGEST: Final[str] = "0" * 64
_VALID_DOMAINS: Final[frozenset[str]] = frozenset({"ready", "observation", "dependency"})
_VALID_INDEX_MODES: Final[frozenset[str]] = frozenset({"inline", "two_level"})
_ID_FIELDS = ("schema_version", "project_id", "domain", "scope_key", "incarnation")
_COMMON_KEYS = frozenset((*_ID_FIELDS, "min_key", "max_key", "entry_count", "content_digest"))
_PAGE_REF_KEYS = frozenset(("page_path", "page_rev", "min_key", "max_key", "entry_count", "content_digest"))
_PAGE_KEYS = _COMMON_KEYS | {"page_rev", "page_index", "entries"}
_DIR_KEYS = _COMMON_KEYS | {"dir_rev", "dir_index", "page_refs"}
_DIR_REF_KEYS = frozenset(("dir_path", "dir_rev", "min_key", "max_key", "entry_count", "page_count", "content_digest"))
_MANIFEST_KEYS = frozenset((*_ID_FIELDS, "rev", "page_index_mode", "page_refs", "page_dir_refs", "content_digest"))
_READ_ERRORS = (_storage.RecordSizeError, _storage.SymlinkRejectedError, _storage.InvalidFileTypeError, OSError)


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

    def _write(self, rel_path: str, encoded: bytes) -> None:
        target, stage_dir = self._base_dir / rel_path, self._staging.generation_dir()
        self._storage.ensure_directory(target.parent, mode=0o755)
        self._storage.ensure_directory(stage_dir, mode=0o755)
        try:
            self._storage.create_if_absent_bytes(target, encoded, staging_dir=stage_dir, mode=0o644)
        except _storage.AlreadyExistsError:
            try:
                existing = self._storage.read_bytes_limited(
                    target, max_bytes=len(encoded) + 1, record_type="cow_idempotent_check"
                )
            except _READ_ERRORS:
                existing = b""
            if existing == encoded:
                self._storage.ensure_file_and_parent_durable(
                    target,
                    expected_sha256=_storage.sha256_bytes(encoded),
                    max_bytes=len(encoded),
                    link_is_server_durable=False,
                )
                return
            raise

    def _read_json_measured(
        self, rel_path: str, limit: int, rec: str, raw_digest: kernel.Digest | None
    ) -> tuple[dict[str, Any], int]:
        safe = _check_rel_path(rel_path, rec, ProjectionUnavailableError)
        try:
            raw = self._storage.read_bytes_limited(self._base_dir / safe, max_bytes=limit, record_type=rec)
        except (_storage.IoBoundaryViolationError, _storage.ReadOnlyViolationError):
            raise
        except _READ_ERRORS as exc:
            raise _corrupt(f"corrupt_{rec}", f"Read failed for {safe}: {exc}", exc) from exc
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
        self, rel_path: str, max_bytes: int, rec: str, keys: frozenset[str], exp: kernel.Digest | None, raw_chk: bool
    ) -> tuple[Any, int]:
        limit = kernel.require_strict_int(max_bytes, "max_bytes", min_value=1, max_value=COW_PAGE_MAX_BYTES)
        _check_digest(exp, name="expected_digest", optional=True)
        raw, nbytes = self._read_json_measured(rel_path, limit, rec, exp if raw_chk else None)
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
        self, refs: Sequence[CowPageRef], inc: str, rev: int
    ) -> list[tuple[str, bytes, dict[str, Any]]]:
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
            rel = f"dirs/d{node['dir_index']:04d}.r{rev:010d}.{raw_digest[:8]}.json"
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
        self._write(rel, self._codec.encode_canonical_bytes(payload, max_bytes=limit, record_type="cow_page"))
        return CowPageRef(rel, page_rev, min_t, max_t, len(frozen), digest)

    def read_page_measured(
        self, page_rel_path: str, *, expected_digest: kernel.Digest | None = None, max_bytes: int = COW_PAGE_MAX_BYTES
    ) -> tuple[CowPageEnvelope, int]:
        """Read and verify an immutable CoW page, returning ``(envelope, raw_bytes_len)``."""
        return self._read_entity_measured(page_rel_path, max_bytes, "cow_page", _PAGE_KEYS, expected_digest, False)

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

    def write_manifest(
        self,
        *,
        incarnation: str,
        rev: int,
        page_refs: Sequence[CowPageRef],
        extra_fields: Mapping[str, Any] | None = None,
        rel_path: str | None = None,
        max_bytes: int = COW_MANIFEST_MAX_BYTES,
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
        dir_nodes = self._pack_dir_nodes(refs, incarnation, rev) if use_two_level else []

        def _build_manifest(nodes: Sequence[tuple[str, bytes, dict[str, Any]]]) -> bytes:
            body = {"rev": rev, "page_index_mode": "two_level" if nodes else "inline"}
            body.update(page_refs=[] if nodes else [r.to_dict() for r in refs], page_dir_refs=[d[2] for d in nodes])
            manifest = {**extras, **self._header(incarnation, body)}
            manifest["content_digest"] = _storage.canonical_json_digest(manifest)
            return _storage.canonical_json_bytes(manifest, record_type="cow_manifest")

        encoded = _build_manifest(dir_nodes)
        if not use_two_level and refs and len(encoded) > limit:
            dir_nodes = self._pack_dir_nodes(refs, incarnation, rev)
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
            self._write(node_rel, node_encoded)
        self._write(rel, encoded)
        return rel, digest

    def read_manifest_measured(
        self,
        manifest_rel_path: str,
        *,
        expected_digest: kernel.Digest | None = None,
        max_bytes: int = COW_MANIFEST_MAX_BYTES,
    ) -> tuple[dict[str, Any], int]:
        """Read and verify an immutable CoW manifest, returning ``(manifest, raw_bytes_len)``."""
        limit = kernel.require_strict_int(max_bytes, "max_bytes", min_value=1, max_value=COW_MANIFEST_MAX_BYTES)
        _check_digest(expected_digest, name="expected_digest", optional=True)
        raw, nbytes = self._read_json_measured(manifest_rel_path, limit, "cow_manifest", expected_digest)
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
        self, manifest: Mapping[str, Any], *, verify_dir_digests: bool = True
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
            page_refs = self.read_dir_node(dir_path, expected_digest=dir_digest).page_refs
            for ref in page_refs:
                self._validate_ref_keys(ref)
            collected.extend(page_refs)
        return tuple(collected)


__all__ = (
    "COW_INLINE_PAGE_DIR_LIMIT",
    "COW_MANIFEST_MAX_BYTES",
    "COW_PAGE_MAX_BYTES",
    "COW_PAGE_SCHEMA_VERSION",
    "CowDirRef",
    "CowPageDirNode",
    "CowPageEnvelope",
    "CowPageRef",
    "CowPageStore",
)
