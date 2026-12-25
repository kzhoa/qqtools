"""Two-phase zero-write ``CoverageProof`` verification for ``projections/coverage``."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal

from ... import kernel, project
from ... import storage as _storage
from ...project.scope_fence import ScopeEvidence
from .locks import scope_lock_key

ProjectionDomain = Literal["ready", "observation", "dependency"]
PROJECTIONS_REASON_NAMESPACE: Final[str] = "projections"
_DOMAINS: Final[frozenset[str]] = frozenset({"ready", "observation", "dependency"})
_CATALOG_KEYS: Final[dict[ProjectionDomain, kernel.ScopeKey]] = {
    "ready": kernel.ScopeKey("ready:catalog"),
    "dependency": kernel.ScopeKey("dep:graph"),
}
_DEFAULT_KEYS: Final[dict[ProjectionDomain, tuple[kernel.ScopeKey, ...]]] = {
    "ready": (),
    "observation": tuple(kernel.ScopeKey(f"obs:{i:02x}") for i in range(project.OBSERVATION_SHARD_COUNT)),
    "dependency": tuple(kernel.ScopeKey(f"dep:{i:02x}") for i in range(project.DEPENDENCY_SHARD_COUNT)),
}
_CORRUPT_CODES: Final[frozenset[str]] = frozenset(
    "corrupt_scope_fence corrupt_scope_overflow invalid_domain_meta invalid_scope_page_ref invalid_view_root".split()
)


class ProjectionUnavailableError(kernel.FailClosedError):
    """Fail-closed coverage, page-integrity, or dependency-proof failure."""


class ProjectionReasonCode(StrEnum):
    """Projection-owned reason codes wrapped across boundaries as ``kernel.ReasonRef``."""

    FENCE_LOCK_MISSING = "fence_lock_missing"
    PENDING_WRITES = "pending_writes"
    VECTOR_CHANGED = "vector_changed"
    PAGE_SUPERSEDED = "page_superseded"
    DIGEST_MISMATCH = "digest_mismatch"
    INDEX_NOT_READY = "index_not_ready"
    INDEX_UNAVAILABLE = "index_unavailable"
    CURSOR_EXPIRED = "cursor_expired"
    OUTBOX_CONFIRMATION_REQUIRED = "outbox_confirmation_required"
    LOCAL_CLEANUP_PORT_UNAVAILABLE = "local_cleanup_port_unavailable"
    BUDGET_EXHAUSTED = "budget_exhausted"
    PROJECTION_CAPACITY_EXCEEDED = "projection_capacity_exceeded"

    def to_ref(self) -> kernel.ReasonRef:
        return kernel.ReasonRef(namespace=PROJECTIONS_REASON_NAMESPACE, code=self.value)


class CoverageState(StrEnum):
    """Public read-only coverage state attached to projection query results."""

    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    INCOMPLETE = "incomplete"
    PARTIAL = "partial"


class CoverageStatus(StrEnum):
    """Internal two-phase verification status mapped deterministically to ``ProofVerdict``."""

    VERIFIED = "verified"
    PENDING_WRITES = "pending"
    CONCURRENT_CHANGE = "changed"
    UNVERIFIED = "unverified"


def _require_type(name: str, value: object, expected: type[Any], *, optional: bool = False) -> None:
    if not (optional and value is None) and type(value) is not expected:
        raise kernel.ValidationError(f"invalid_{name}", f"Expected {expected.__name__}, got {type(value).__name__}.")


def _require_scope_keys(keys: Sequence[kernel.ScopeKey] | None, name: str) -> tuple[kernel.ScopeKey, ...]:
    if keys is None:
        return ()
    if isinstance(keys, (str, bytes, bytearray)) or not isinstance(keys, Sequence):
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be a sequence of ScopeKey.")
    out = tuple(keys)
    for item in out:
        _require_type(name, item, kernel.ScopeKey)
    return out


def _dirty_reason(entries: Sequence[ScopeVectorEntry]) -> kernel.ReasonRef:
    has_pending = any(not entry.pending_empty for entry in entries)
    return (ProjectionReasonCode.PENDING_WRITES if has_pending else ProjectionReasonCode.INDEX_NOT_READY).to_ref()


def _result(
    verdict: kernel.ProofVerdict,
    status: CoverageStatus,
    state: CoverageState,
    dirty_scope_keys: tuple[kernel.ScopeKey, ...] = (),
    reason: kernel.ReasonRef | None = None,
    proof: CoverageProof | None = None,
) -> CoverageCheckResult:
    envelope = CoverageEnvelope(state=state, verdict=verdict, reason=reason, dirty_scope_ids=dirty_scope_keys)
    return CoverageCheckResult(verdict, status, envelope, proof, dirty_scope_keys, reason)


@dataclass(frozen=True, slots=True)
class CoverageEnvelope:
    """Coverage metadata envelope attached to read-only projection query results."""

    state: CoverageState
    verdict: kernel.ProofVerdict
    reason: kernel.ReasonRef | None = None
    dirty_scope_ids: tuple[kernel.ScopeKey, ...] = ()
    omitted_count: int = 0
    overflow_count: int = 0
    full_rescan_required: bool = False

    def __post_init__(self) -> None:
        _require_type("coverage_state", self.state, CoverageState)
        _require_type("proof_verdict", self.verdict, kernel.ProofVerdict)
        _require_type("reason", self.reason, kernel.ReasonRef, optional=True)
        object.__setattr__(self, "dirty_scope_ids", _require_scope_keys(self.dirty_scope_ids, "dirty_scope_ids"))
        kernel.require_strict_int(self.omitted_count, "omitted_count", min_value=0)
        kernel.require_strict_int(self.overflow_count, "overflow_count", min_value=0)
        kernel.require_strict_bool(self.full_rescan_required, "full_rescan_required")


@dataclass(frozen=True, slots=True)
class ScopeVectorEntry:
    """Immutable snapshot of a single ``ScopeFence`` version and metadata digest."""

    scope_key: kernel.ScopeKey
    incarnation: str
    rev: int
    covered_rev: int
    pending_empty: bool
    view_root: str | None
    view_root_digest: kernel.Digest | None
    domain_meta_digest: kernel.Digest

    def __post_init__(self) -> None:
        _require_type("scope_key", self.scope_key, kernel.ScopeKey)
        kernel.Incarnation(self.incarnation)
        kernel.require_strict_int(self.rev, "rev", min_value=0)
        kernel.require_strict_int(self.covered_rev, "covered_rev", min_value=0)
        if self.covered_rev > self.rev:
            raise kernel.ValidationError("invalid_covered_rev", f"covered_rev ({self.covered_rev}) > rev ({self.rev}).")
        kernel.require_strict_bool(self.pending_empty, "pending_empty")
        if self.view_root is not None and (type(self.view_root) is not str or not self.view_root):
            raise kernel.ValidationError("invalid_view_root", f"Invalid view_root: {self.view_root!r}.")
        _require_type("view_root_digest", self.view_root_digest, kernel.Digest, optional=True)
        if self.view_root is None and self.view_root_digest is not None:
            raise kernel.ValidationError("view_root_digest_without_root", "view_root_digest requires view_root.")
        _require_type("domain_meta_digest", self.domain_meta_digest, kernel.Digest)

    def is_clean(self) -> bool:
        return self.pending_empty and self.covered_rev == self.rev

    def matches_evidence(self, evidence: ScopeEvidence) -> bool:
        """Return ``True`` iff this vector entry agrees with ``evidence`` on all shared fields."""
        _require_type("evidence", evidence, ScopeEvidence)
        return (
            evidence.exists
            and evidence.scope_key == self.scope_key
            and evidence.scope_incarnation is not None
            and evidence.scope_incarnation.value == self.incarnation
            and evidence.rev == self.rev
            and evidence.covered_rev == self.covered_rev
            and evidence.pending_empty == self.pending_empty
            and evidence.view_root == self.view_root
            and evidence.view_root_digest == self.view_root_digest
            and evidence.domain_meta_digest == self.domain_meta_digest
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "scope_key": self.scope_key.value,
            "incarnation": self.incarnation,
            "rev": self.rev,
            "covered_rev": self.covered_rev,
            "pending_empty": self.pending_empty,
            "view_root": self.view_root,
            "view_root_digest": None if self.view_root_digest is None else self.view_root_digest.value,
            "domain_meta_digest": self.domain_meta_digest.value,
        }


def _sorted_unique_entries(entries: Sequence[ScopeVectorEntry], name: str) -> tuple[ScopeVectorEntry, ...]:
    if isinstance(entries, (str, bytes, bytearray)) or not isinstance(entries, Sequence):
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be a sequence of ScopeVectorEntry.")
    items = tuple(entries)
    prev_key: kernel.ScopeKey | None = None
    for entry in items:
        _require_type(name, entry, ScopeVectorEntry)
        if prev_key is not None and entry.scope_key <= prev_key:
            raise kernel.ValidationError(f"invalid_{name}_order", f"{name} must be sorted with unique scope_key.")
        prev_key = entry.scope_key
    return items


@dataclass(frozen=True, slots=True)
class CoverageVector:
    """Catalog and leaf scope vector for a single projection domain."""

    domain: ProjectionDomain
    catalog_entry: ScopeVectorEntry | None
    entries: tuple[ScopeVectorEntry, ...]

    def __post_init__(self) -> None:
        if self.domain not in _DOMAINS:
            raise kernel.ValidationError("invalid_projection_domain", f"Unknown projection domain: {self.domain!r}.")
        expected_catalog = _CATALOG_KEYS.get(self.domain)
        if self.catalog_entry is not None:
            _require_type("catalog_entry", self.catalog_entry, ScopeVectorEntry)
            if expected_catalog is None:
                raise kernel.ValidationError("unexpected_catalog_entry", f"{self.domain} forbids catalog_entry.")
            if self.catalog_entry.scope_key != expected_catalog:
                raise kernel.ValidationError("catalog_entry_mismatch", f"Expected {expected_catalog.value}.")
        items = _sorted_unique_entries(self.entries, "entries")
        for entry in items:
            if project.scope_domain(entry.scope_key) != self.domain:
                raise kernel.ValidationError(
                    "scope_domain_mismatch", f"{entry.scope_key.value} not in {self.domain!r}."
                )
            if expected_catalog is not None and entry.scope_key == expected_catalog:
                raise kernel.ValidationError("duplicate_catalog_entry", f"{expected_catalog.value} is catalog_entry.")
        object.__setattr__(self, "entries", items)

    def all_entries(self) -> tuple[ScopeVectorEntry, ...]:
        return (self.catalog_entry, *self.entries) if self.catalog_entry is not None else self.entries

    def to_version_vector(self) -> kernel.VersionVector:
        return kernel.VersionVector(
            {e.scope_key.value: (kernel.Incarnation(e.incarnation), kernel.Revision(e.rev)) for e in self.all_entries()}
        )

    def is_clean(self) -> bool:
        return (self.domain not in _CATALOG_KEYS or self.catalog_entry is not None) and all(
            entry.is_clean() for entry in self.all_entries()
        )

    def dirty_scope_keys(self) -> tuple[kernel.ScopeKey, ...]:
        expected_catalog = _CATALOG_KEYS.get(self.domain)
        missing = (expected_catalog,) if expected_catalog is not None and self.catalog_entry is None else ()
        return (*missing, *(entry.scope_key for entry in self.all_entries() if not entry.is_clean()))


def compute_coverage_proof_digest(
    project_id: kernel.ProjectId,
    vector: CoverageVector,
    extra_prereq_scopes: Sequence[ScopeVectorEntry] = (),
) -> kernel.Digest:
    """Compute canonical SHA-256 digest binding ``project_id``, ``catalog_entry``, leaves, and prereqs."""
    payload = {
        "schema_version": 1,
        "project_id": project_id.value,
        "domain": vector.domain,
        "catalog_entry": None if vector.catalog_entry is None else vector.catalog_entry.to_mapping(),
        "entries": [entry.to_mapping() for entry in vector.entries],
        "extra_prereq_scopes": [e.to_mapping() for e in sorted(extra_prereq_scopes, key=lambda x: x.scope_key)],
    }
    return kernel.Digest(_storage.canonical_json_digest(payload))


@dataclass(frozen=True, slots=True)
class CoverageProof:
    """Two-phase signed coverage proof binding a clean ``CoverageVector`` and extra prereq scopes."""

    project_id: kernel.ProjectId
    vector: CoverageVector
    proof_digest: kernel.Digest
    extra_prereq_scopes: tuple[ScopeVectorEntry, ...] = ()

    def __post_init__(self) -> None:
        _require_type("project_id", self.project_id, kernel.ProjectId)
        _require_type("coverage_vector", self.vector, CoverageVector)
        _require_type("proof_digest", self.proof_digest, kernel.Digest)
        extras = _sorted_unique_entries(self.extra_prereq_scopes, "extra_prereq_scopes")
        object.__setattr__(self, "extra_prereq_scopes", extras)


@dataclass(frozen=True, slots=True)
class CoverageCheckResult:
    """Outcome of finalizing or re-verifying a ``CoverageProof``."""

    verdict: kernel.ProofVerdict
    status: CoverageStatus
    envelope: CoverageEnvelope
    proof: CoverageProof | None = None
    dirty_scope_keys: tuple[kernel.ScopeKey, ...] = ()
    reason: kernel.ReasonRef | None = None


def _entry_from_snapshot(snap: project.ScopeFenceSnapshot) -> ScopeVectorEntry:
    return ScopeVectorEntry(
        snap.scope_key,
        snap.scope_incarnation.value,
        snap.rev.value,
        snap.covered_rev,
        snap.pending_empty,
        snap.view_root,
        snap.view_root_digest,
        kernel.Digest(_storage.canonical_json_digest(snap.domain_meta)),
    )


def _classify_read_error(exc: BaseException) -> tuple[kernel.ProofVerdict, kernel.ReasonRef]:
    if isinstance(exc, kernel.FailClosedError) and exc.code == "budget_exhausted":
        return kernel.ProofVerdict.INCOMPLETE, ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
    corrupt_types = (_storage.BlobCorruptionError, _storage.JournalCorruptionError, _storage.StrictJsonError)
    if isinstance(exc, corrupt_types) or (isinstance(exc, kernel.FailClosedError) and exc.code in _CORRUPT_CODES):
        return kernel.ProofVerdict.CORRUPT, ProjectionReasonCode.DIGEST_MISMATCH.to_ref()
    return kernel.ProofVerdict.UNVERIFIED, ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref()


def _diff_entries(
    expected: Sequence[ScopeVectorEntry], actual: Mapping[kernel.ScopeKey, ScopeVectorEntry]
) -> set[kernel.ScopeKey]:
    return {entry.scope_key for entry in expected if actual.get(entry.scope_key) != entry}


class CoverageVerifier:
    """Zero-write, zero-lock-creation two-phase ``CoverageProof`` verifier."""

    def __init__(
        self,
        layout: project.ProjectLayout | Path,
        *,
        project_id: kernel.ProjectId | str,
        reader: project.ProjectTruthReader | None = None,
        storage: _storage.DurableStore | None = None,
        locks: _storage.LockHierarchy | None = None,
    ) -> None:
        self._layout = layout if isinstance(layout, project.ProjectLayout) else project.ProjectLayout(layout)
        self._project_id = project_id if type(project_id) is kernel.ProjectId else kernel.ProjectId(project_id)
        self._storage = storage or _storage.DurableStore()
        self._locks = locks or _storage.LockHierarchy()
        self._reader = reader or project.ProjectTruthReader(
            self._layout,
            storage=self._storage,
            locks=project.ProjectLockManager(self._layout, hierarchy=self._locks),
            project_id_resolver=lambda: self._project_id,
        )

    @property
    def project_id(self) -> kernel.ProjectId:
        return self._project_id

    @property
    def layout(self) -> project.ProjectLayout:
        return self._layout

    def _is_held_shared(self, key: _storage.LockKey) -> bool:
        target = key.canonical_path
        return any(held.domain == "shared" and held.canonical_path == target for held, _ in self._locks.held_locks())

    def _resolve_keys(
        self, domain: ProjectionDomain, scope_keys: Sequence[kernel.ScopeKey] | None, include_catalog: bool
    ) -> tuple[kernel.ScopeKey, ...]:
        if domain not in _DOMAINS:
            raise kernel.ValidationError("invalid_projection_domain", f"Unknown projection domain: {domain!r}.")
        keys: dict[kernel.ScopeKey, None] = {}
        catalog_key = _CATALOG_KEYS.get(domain)
        if include_catalog and catalog_key is not None:
            keys[catalog_key] = None
        selected = _DEFAULT_KEYS[domain] if scope_keys is None else _require_scope_keys(scope_keys, "scope_keys")
        for key in selected:
            if project.scope_domain(key) != domain:
                raise kernel.ValidationError("scope_domain_mismatch", f"{key.value} does not belong to {domain!r}.")
            keys[key] = None
        return tuple(keys)

    def _read_entries_locked(
        self,
        scope_keys: Sequence[kernel.ScopeKey],
        *,
        admit_attempt: Callable[[int], Callable[[int], None] | None] | None = None,
        admit_meta_batch: Callable[[], bool] | None = None,
    ) -> tuple[
        dict[kernel.ScopeKey, ScopeVectorEntry],
        tuple[kernel.ScopeKey, ...],
        kernel.ProofVerdict,
        kernel.ReasonRef | None,
    ]:
        def _fail(keys: Sequence[kernel.ScopeKey], verdict: kernel.ProofVerdict, code: ProjectionReasonCode):
            return {}, tuple(sorted(keys)), verdict, code.to_ref()

        unique_keys = tuple(dict.fromkeys(scope_keys))
        if not unique_keys:
            return {}, (), kernel.ProofVerdict.VERIFIED, None
        schema_key = _storage.LockKey("shared", project.SHARED_LOCK_RANKS["SCHEMA"], self._layout.schema_lock_file)
        ordered = sorted(
            ((scope_lock_key(self._layout, k), k) for k in unique_keys),
            key=lambda pair: (pair[0].rank, pair[0].canonical_path),
        )
        entries: dict[kernel.ScopeKey, ScopeVectorEntry] = {}
        missing_locks: list[kernel.ScopeKey] = []
        unavailable_locks: list[kernel.ScopeKey] = []
        missing_cells: list[kernel.ScopeKey] = []
        with ExitStack() as stack:
            if not self._is_held_shared(schema_key):
                schema_acq = stack.enter_context(self._locks.shared(schema_key, create=False))
                if not schema_acq.acquired:
                    code = (
                        ProjectionReasonCode.FENCE_LOCK_MISSING
                        if schema_acq.is_missing
                        else ProjectionReasonCode.INDEX_UNAVAILABLE
                    )
                    return _fail(unique_keys, kernel.ProofVerdict.UNVERIFIED, code)
            readable: list[kernel.ScopeKey] = []
            for lock_key, scope_key in ordered:
                if self._is_held_shared(lock_key):
                    readable.append(scope_key)
                    continue
                acq = stack.enter_context(self._locks.shared(lock_key, create=False))
                if acq.is_missing:
                    missing_locks.append(scope_key)
                elif not acq.acquired:
                    unavailable_locks.append(scope_key)
                else:
                    readable.append(scope_key)
            if missing_locks:
                return _fail(missing_locks, kernel.ProofVerdict.UNVERIFIED, ProjectionReasonCode.FENCE_LOCK_MISSING)
            if unavailable_locks:
                return _fail(unavailable_locks, kernel.ProofVerdict.UNVERIFIED, ProjectionReasonCode.INDEX_UNAVAILABLE)
            pass_callbacks = admit_attempt is not None or admit_meta_batch is not None
            for scope_key in readable:
                try:
                    if pass_callbacks:
                        snap = self._reader.read_scope_fence(
                            scope_key,
                            ensure_durable=False,
                            admit_attempt=admit_attempt,
                            admit_meta_batch=admit_meta_batch,
                        )
                    else:
                        snap = self._reader.read_scope_fence(scope_key, ensure_durable=False)
                except (_storage.IoBoundaryViolationError, _storage.ReadOnlyViolationError):
                    raise
                except (kernel.FailClosedError, _storage.RecordSizeError, _storage.StorageError, OSError) as exc:
                    verdict, reason = _classify_read_error(exc)
                    return {}, (scope_key,), verdict, reason
                if snap is None:
                    missing_cells.append(scope_key)
                elif snap.project_id != self._project_id:
                    return _fail((scope_key,), kernel.ProofVerdict.CORRUPT, ProjectionReasonCode.DIGEST_MISMATCH)
                else:
                    entries[scope_key] = _entry_from_snapshot(snap)
        if missing_cells:
            return _fail(missing_cells, kernel.ProofVerdict.UNVERIFIED, ProjectionReasonCode.INDEX_NOT_READY)
        return entries, (), kernel.ProofVerdict.VERIFIED, None

    def _assemble_vector(
        self,
        domain: ProjectionDomain,
        keys: Sequence[kernel.ScopeKey],
        entries_map: Mapping[kernel.ScopeKey, ScopeVectorEntry],
    ) -> CoverageVector:
        catalog_key = _CATALOG_KEYS.get(domain)
        leaves = sorted(
            (entries_map[k] for k in keys if k != catalog_key and k in entries_map), key=lambda e: e.scope_key
        )
        return CoverageVector(domain, entries_map.get(catalog_key) if catalog_key is not None else None, tuple(leaves))

    def _check_clean(
        self, vector: CoverageVector, extras: Sequence[ScopeVectorEntry] = ()
    ) -> CoverageCheckResult | None:
        dirty_entries = [entry for entry in (*vector.all_entries(), *extras) if not entry.is_clean()]
        if vector.is_clean() and not dirty_entries:
            return None
        dirty_keys = tuple(sorted({*vector.dirty_scope_keys(), *(entry.scope_key for entry in dirty_entries)}))
        return _result(
            kernel.ProofVerdict.INCOMPLETE,
            CoverageStatus.PENDING_WRITES,
            CoverageState.INCOMPLETE,
            dirty_keys,
            _dirty_reason(dirty_entries),
        )

    def _recheck_and_sign(
        self,
        expected_vector: CoverageVector,
        extra_keys: Sequence[kernel.ScopeKey],
        expected_extras: Sequence[ScopeVectorEntry] | None,
        proof_to_reuse: CoverageProof | None,
        *,
        admit_attempt: Callable[[int], Callable[[int], None] | None] | None = None,
        admit_meta_batch: Callable[[], bool] | None = None,
    ) -> CoverageCheckResult:
        vector_keys = tuple(entry.scope_key for entry in expected_vector.all_entries())
        live_map, problem_keys, verdict, read_reason = self._read_entries_locked(
            tuple(dict.fromkeys((*vector_keys, *extra_keys))),
            admit_attempt=admit_attempt,
            admit_meta_batch=admit_meta_batch,
        )
        if read_reason is not None:
            state = CoverageState.INCOMPLETE if verdict is kernel.ProofVerdict.INCOMPLETE else CoverageState.UNVERIFIED
            return _result(verdict, CoverageStatus.UNVERIFIED, state, problem_keys, read_reason)
        live_vector = self._assemble_vector(expected_vector.domain, vector_keys, live_map)
        live_extras = tuple(sorted((live_map[k] for k in extra_keys), key=lambda e: e.scope_key))
        if (dirty_res := self._check_clean(live_vector, live_extras)) is not None:
            return dirty_res
        diff = {
            kernel.ScopeKey(k) for k in expected_vector.to_version_vector().diff_keys(live_vector.to_version_vector())
        }
        diff |= _diff_entries(expected_vector.all_entries(), live_map)
        if expected_extras is not None:
            diff |= _diff_entries(expected_extras, live_map)
        if diff:
            return _result(
                kernel.ProofVerdict.STALE,
                CoverageStatus.CONCURRENT_CHANGE,
                CoverageState.UNVERIFIED,
                tuple(sorted(diff)),
                ProjectionReasonCode.VECTOR_CHANGED.to_ref(),
            )
        digest = compute_coverage_proof_digest(self._project_id, live_vector, live_extras)
        proof = proof_to_reuse or CoverageProof(self._project_id, live_vector, digest, live_extras)
        return _result(kernel.ProofVerdict.VERIFIED, CoverageStatus.VERIFIED, CoverageState.VERIFIED, proof=proof)

    def capture_vector_checked(
        self,
        domain: ProjectionDomain,
        scope_keys: Sequence[kernel.ScopeKey] | None = None,
        *,
        include_catalog: bool = True,
        admit_attempt: Callable[[int], Callable[[int], None] | None] | None = None,
        admit_meta_batch: Callable[[], bool] | None = None,
    ) -> tuple[CoverageCheckResult, CoverageVector | None]:
        """Capture Phase-1 scope vector and return explicit verdict, state, and reason."""
        keys = self._resolve_keys(domain, scope_keys, include_catalog)
        entries_map, problem_keys, verdict, read_reason = self._read_entries_locked(
            keys,
            admit_attempt=admit_attempt,
            admit_meta_batch=admit_meta_batch,
        )
        if read_reason is not None:
            state = CoverageState.INCOMPLETE if verdict is kernel.ProofVerdict.INCOMPLETE else CoverageState.UNVERIFIED
            return _result(verdict, CoverageStatus.UNVERIFIED, state, problem_keys, read_reason), None
        vector = self._assemble_vector(domain, keys, entries_map)
        if (dirty_res := self._check_clean(vector)) is not None:
            return dirty_res, vector
        return _result(kernel.ProofVerdict.VERIFIED, CoverageStatus.VERIFIED, CoverageState.VERIFIED), vector

    def capture_vector(
        self,
        domain: ProjectionDomain,
        scope_keys: Sequence[kernel.ScopeKey] | None = None,
        *,
        include_catalog: bool = True,
        admit_attempt: Callable[[int], Callable[[int], None] | None] | None = None,
        admit_meta_batch: Callable[[], bool] | None = None,
    ) -> tuple[CoverageStatus, CoverageVector | None, tuple[kernel.ScopeKey, ...]]:
        """Capture Phase-1 scope vector using non-creating shared locks."""
        keys = self._resolve_keys(domain, scope_keys, include_catalog)
        entries_map, problem_keys, _verdict, read_reason = self._read_entries_locked(
            keys,
            admit_attempt=admit_attempt,
            admit_meta_batch=admit_meta_batch,
        )
        if read_reason is not None:
            return CoverageStatus.UNVERIFIED, None, problem_keys
        vector = self._assemble_vector(domain, keys, entries_map)
        dirty = vector.dirty_scope_keys()
        return (CoverageStatus.PENDING_WRITES if dirty else CoverageStatus.VERIFIED), vector, dirty

    def finalize_proof(
        self,
        v_before: CoverageVector,
        *,
        extra_prereq_scope_keys: Sequence[kernel.ScopeKey] = (),
        admit_attempt: Callable[[int], Callable[[int], None] | None] | None = None,
        admit_meta_batch: Callable[[], bool] | None = None,
    ) -> CoverageCheckResult:
        """Re-capture Phase-2 vector and sign ``CoverageProof`` iff clean and unchanged."""
        _require_type("coverage_vector", v_before, CoverageVector)
        extra_keys = tuple(sorted(set(_require_scope_keys(extra_prereq_scope_keys, "extra_prereq_scope_keys"))))
        if (dirty_res := self._check_clean(v_before)) is not None:
            return dirty_res
        return self._recheck_and_sign(
            v_before,
            extra_keys,
            None,
            None,
            admit_attempt=admit_attempt,
            admit_meta_batch=admit_meta_batch,
        )

    def verify_proof(
        self,
        proof: CoverageProof,
        *,
        admit_attempt: Callable[[int], Callable[[int], None] | None] | None = None,
        admit_meta_batch: Callable[[], bool] | None = None,
    ) -> CoverageCheckResult:
        """Verify ``proof_digest`` integrity and perform a live O(|scopes|) re-check."""
        _require_type("coverage_proof", proof, CoverageProof)
        expected_digest = compute_coverage_proof_digest(proof.project_id, proof.vector, proof.extra_prereq_scopes)
        if proof.project_id != self._project_id or proof.proof_digest != expected_digest:
            return _result(
                kernel.ProofVerdict.CORRUPT,
                CoverageStatus.UNVERIFIED,
                CoverageState.UNVERIFIED,
                reason=ProjectionReasonCode.DIGEST_MISMATCH.to_ref(),
            )
        if (dirty_res := self._check_clean(proof.vector, proof.extra_prereq_scopes)) is not None:
            return dirty_res
        extra_keys = tuple(entry.scope_key for entry in proof.extra_prereq_scopes)
        return self._recheck_and_sign(
            proof.vector,
            extra_keys,
            proof.extra_prereq_scopes,
            proof,
            admit_attempt=admit_attempt,
            admit_meta_batch=admit_meta_batch,
        )


__all__ = (
    "PROJECTIONS_REASON_NAMESPACE",
    "CoverageCheckResult",
    "CoverageEnvelope",
    "CoverageProof",
    "CoverageState",
    "CoverageStatus",
    "CoverageVector",
    "CoverageVerifier",
    "ProjectionDomain",
    "ProjectionReasonCode",
    "ProjectionUnavailableError",
    "ScopeVectorEntry",
    "compute_coverage_proof_digest",
)
