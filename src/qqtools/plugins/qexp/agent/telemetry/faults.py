"""Single-file byte-budgeted fault store and ``agent:*`` reason codes.

Pure L0 leaf: imports only stdlib + ``kernel`` + ``storage``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Final, Literal

from ...kernel import InstanceId, ReasonRef, RuntimeId, ValidationError, require_strict_int
from ...storage.codec import canonical_json_bytes, canonical_json_digest
from ...storage.errors import RecordSizeError

AGENT_REASON_NAMESPACE: Final[str] = "agent"
FAULTS_SCHEMA_VERSION: Final[int] = 2
FAULTS_MAX_BYTES: Final[int] = 131_072
ROSTER_CURSOR_MAX_BYTES: Final[int] = 256
ACTIVE_FAULTS_LIMIT: Final[int] = 128
HISTORY_RING_LIMIT: Final[int] = 32

FaultSeverity = Literal["fault", "wait"]
FaultCoverage = Literal["complete", "full_rescan_required"]


class AgentReasonCode(StrEnum):
    """``agent:*`` namespace reason codes owned by ``agent/telemetry``."""

    LOCAL_COMMIT_LANE_STALLED = "local_commit_lane_stalled"
    LOCAL_COMMIT_STALE_COMPLETION = "local_commit_stale_completion"
    RESPONSIBILITY_CENSUS_OVERFLOW = "responsibility_census_overflow"
    PROJECT_SNAPSHOT_OVERDUE = "project_snapshot_overdue"
    HEARTBEAT_REPEATED_FAILURE = "heartbeat_repeated_failure"
    HEARTBEAT_DIAGNOSTIC_COVERAGE_LOSS = "heartbeat_diagnostic_coverage_loss"
    PROGRESS_EVIDENCE_STALE = "progress_evidence_stale"
    PROGRESS_SEQ_OVERFLOW = "progress_seq_overflow"
    EXECUTOR_HANG_LIMIT_EXCEEDED = "executor_hang_limit_exceeded"


def agent_reason(code: AgentReasonCode) -> ReasonRef:
    """Construct ``kernel.ReasonRef(namespace='agent', code=code.value)``."""
    if not isinstance(code, AgentReasonCode):
        raise ValidationError("invalid_agent_reason_code", f"Expected AgentReasonCode, got {code!r}")
    return ReasonRef(namespace=AGENT_REASON_NAMESPACE, code=code.value)


def _normalize_code(code: AgentReasonCode | str) -> str:
    if isinstance(code, AgentReasonCode):
        return code.value
    if type(code) is not str or not code:
        raise ValidationError("invalid_fault_code", f"Fault code must be a non-empty str, got {code!r}")
    return code


def _normalize_subject_key(subject_key: str) -> str:
    if type(subject_key) is not str or not subject_key:
        raise ValidationError("invalid_subject_key", f"Fault subject_key must be a non-empty str, got {subject_key!r}")
    return subject_key


def _fault_identity_digest(code: str, subject_key: str) -> str:
    return canonical_json_digest({"code": code, "subject_key": subject_key})


def _unwrap_id(value: RuntimeId | InstanceId | str, name: str) -> str:
    if isinstance(value, (RuntimeId, InstanceId)):
        return value.value
    if type(value) is not str or not value:
        raise ValidationError(f"invalid_{name}", f"{name} must be a non-empty str or kernel ID, got {value!r}")
    return value


def _copy_details(details: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if details is None:
        return MappingProxyType({})
    if not isinstance(details, Mapping):
        raise ValidationError("invalid_fault_details", f"Fault details must be a mapping, got {type(details).__name__}")
    return MappingProxyType(dict(details))


def _thaw_details_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw_details_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_details_value(v) for v in value]
    return value


def _validate_severity(severity: str) -> FaultSeverity:
    if severity not in ("fault", "wait"):
        raise ValidationError("invalid_fault_severity", f"Invalid fault severity: {severity!r}")
    return severity  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class RosterCursor:
    """O(1)-size roster scan cursor (never enumerates individual bindings)."""

    registry_revision: int
    next_project_id_cursor: str | None
    scanned_in_pass: int
    total_enabled: int

    def __post_init__(self) -> None:
        require_strict_int(self.registry_revision, "registry_revision", min_value=0)
        if self.next_project_id_cursor is not None:
            if type(self.next_project_id_cursor) is not str:
                raise ValidationError(
                    "invalid_next_project_id_cursor",
                    f"next_project_id_cursor must be str | None, got {type(self.next_project_id_cursor).__name__}",
                )
            if "\x00" in self.next_project_id_cursor:
                raise ValidationError(
                    "invalid_next_project_id_cursor",
                    "next_project_id_cursor must not contain NUL bytes",
                )
            try:
                encoded_len = len(self.next_project_id_cursor.encode("utf-8"))
            except UnicodeEncodeError as exc:
                raise ValidationError(
                    "invalid_next_project_id_cursor",
                    "next_project_id_cursor must be valid UTF-8",
                ) from exc
            if encoded_len > ROSTER_CURSOR_MAX_BYTES:
                raise ValidationError(
                    "invalid_next_project_id_cursor",
                    f"next_project_id_cursor exceeds {ROSTER_CURSOR_MAX_BYTES} UTF-8 bytes ({encoded_len})",
                )
        require_strict_int(self.scanned_in_pass, "scanned_in_pass", min_value=0)
        require_strict_int(self.total_enabled, "total_enabled", min_value=0)

    def to_dict(self) -> dict[str, Any]:
        """Serialize cursor to a plain JSON-compatible dictionary."""
        return {
            "registry_revision": self.registry_revision,
            "next_project_id_cursor": self.next_project_id_cursor,
            "scanned_in_pass": self.scanned_in_pass,
            "total_enabled": self.total_enabled,
        }


@dataclass(frozen=True, slots=True)
class FaultRecord:
    """Active fault episode stored in ``FaultStore``."""

    identity_digest: str
    episode_id: str
    code: str
    subject_key: str
    source_revision: int
    severity: FaultSeverity = "fault"
    observation_rev: int = 1
    first_observed_at: str = ""
    last_observed_at: str = ""
    details: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    details_omitted: bool = False

    def __post_init__(self) -> None:
        if type(self.identity_digest) is not str or not self.identity_digest:
            raise ValidationError("invalid_identity_digest", "identity_digest must be a non-empty str")
        if type(self.episode_id) is not str or not self.episode_id:
            raise ValidationError("invalid_episode_id", "episode_id must be a non-empty str")
        _normalize_code(self.code)
        _normalize_subject_key(self.subject_key)
        require_strict_int(self.source_revision, "source_revision", min_value=0)
        _validate_severity(self.severity)
        require_strict_int(self.observation_rev, "observation_rev", min_value=1)
        if type(self.details_omitted) is not bool:
            raise ValidationError("invalid_details_omitted", "details_omitted must be a bool")

    def to_dict(self) -> dict[str, Any]:
        """Serialize active fault record to a plain JSON-compatible dictionary."""
        return {
            "identity_digest": self.identity_digest,
            "episode_id": self.episode_id,
            "code": self.code,
            "subject_key": self.subject_key,
            "severity": self.severity,
            "observation_rev": self.observation_rev,
            "source_revision": self.source_revision,
            "first_observed_at": self.first_observed_at,
            "last_observed_at": self.last_observed_at,
            "details": _thaw_details_value(self.details),
            "details_omitted": self.details_omitted,
        }


@dataclass(frozen=True, slots=True)
class ResolvedFaultEntry:
    """Compact resolved episode archived in ``history_ring``."""

    identity_digest: str
    episode_id: str
    code: str
    subject_key: str
    observation_rev: int
    source_revision: int
    covered_source_revision: int
    first_observed_at: str
    resolved_at: str
    resolution_reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize resolved entry to a plain JSON-compatible dictionary."""
        return {
            "identity_digest": self.identity_digest,
            "episode_id": self.episode_id,
            "code": self.code,
            "subject_key": self.subject_key,
            "observation_rev": self.observation_rev,
            "source_revision": self.source_revision,
            "covered_source_revision": self.covered_source_revision,
            "first_observed_at": self.first_observed_at,
            "resolved_at": self.resolved_at,
            "resolution_reason": self.resolution_reason,
        }


class FaultStore:
    """Bounded in-memory store producing ``diagnostics/faults.json`` payloads ``<= 128 KiB``."""

    def __init__(self, *, roster_cursor: RosterCursor | None = None) -> None:
        self._active: dict[str, FaultRecord] = {}
        self._history_ring: deque[ResolvedFaultEntry] = deque()
        self._overflow_count: int = 0
        self._history_evicted_count: int = 0
        self._coverage: FaultCoverage = "complete"
        self._roster_cursor: RosterCursor | None = roster_cursor
        self._next_episode_seq: int = 1

    @property
    def active(self) -> tuple[FaultRecord, ...]:
        """Return active fault records in insertion order."""
        return tuple(self._active.values())

    @property
    def history_ring(self) -> tuple[ResolvedFaultEntry, ...]:
        """Return resolved history entries in oldest-first order."""
        return tuple(self._history_ring)

    @property
    def overflow_count(self) -> int:
        """Return count of dropped/overflowed active faults."""
        return self._overflow_count

    @property
    def history_evicted_count(self) -> int:
        """Return count of evicted history ring entries."""
        return self._history_evicted_count

    @property
    def coverage(self) -> FaultCoverage:
        """Return ``'complete'`` or ``'full_rescan_required'``."""
        return self._coverage

    @property
    def roster_cursor(self) -> RosterCursor | None:
        """Return the current O(1) roster scan cursor."""
        return self._roster_cursor

    def set_roster_cursor(self, cursor: RosterCursor | None) -> None:
        """Update the O(1) roster scan cursor."""
        if cursor is not None and not isinstance(cursor, RosterCursor):
            raise ValidationError("invalid_roster_cursor", f"Expected RosterCursor | None, got {type(cursor).__name__}")
        self._roster_cursor = cursor

    def record(
        self,
        *,
        code: AgentReasonCode | str,
        subject_key: str,
        source_revision: int,
        observed_at: str = "",
        severity: FaultSeverity = "fault",
        episode_id: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> FaultRecord | None:
        """Record or update an active fault episode.

        When already at ``ACTIVE_FAULTS_LIMIT``, a ``'fault'`` entry may evict the
        oldest ``'wait'`` entry (marking overflow and ``full_rescan_required``).
        Otherwise, the new fault is dropped, ``overflow_count`` increments,
        ``coverage`` becomes ``'full_rescan_required'``, and ``None`` is returned.
        """
        code_val = _normalize_code(code)
        subject_val = _normalize_subject_key(subject_key)
        require_strict_int(source_revision, "source_revision", min_value=0)
        sev = _validate_severity(severity)
        frozen_details = _copy_details(details)
        if episode_id is not None and (type(episode_id) is not str or not episode_id):
            raise ValidationError("invalid_episode_id", f"episode_id must be non-empty str, got {episode_id!r}")

        digest = _fault_identity_digest(code_val, subject_val)
        existing = self._active.get(digest)
        if existing is not None:
            if episode_id is not None and episode_id != existing.episode_id:
                updated = FaultRecord(
                    identity_digest=digest,
                    episode_id=episode_id,
                    code=code_val,
                    subject_key=subject_val,
                    source_revision=source_revision,
                    severity=sev,
                    observation_rev=1,
                    first_observed_at=observed_at,
                    last_observed_at=observed_at,
                    details=frozen_details,
                    details_omitted=False,
                )
            else:
                updated = FaultRecord(
                    identity_digest=digest,
                    episode_id=existing.episode_id,
                    code=code_val,
                    subject_key=subject_val,
                    source_revision=max(existing.source_revision, source_revision),
                    severity=sev,
                    observation_rev=existing.observation_rev + 1,
                    first_observed_at=existing.first_observed_at or observed_at,
                    last_observed_at=observed_at or existing.last_observed_at,
                    details=frozen_details if details is not None else existing.details,
                    details_omitted=False if details is not None else existing.details_omitted,
                )
            self._active[digest] = updated
            return updated

        if len(self._active) >= ACTIVE_FAULTS_LIMIT:
            evict_key: str | None = None
            if sev == "fault":
                for key, item in self._active.items():
                    if item.severity == "wait":
                        evict_key = key
                        break
            if evict_key is None:
                self._overflow_count += 1
                self._coverage = "full_rescan_required"
                return None
            del self._active[evict_key]
            self._overflow_count += 1
            self._coverage = "full_rescan_required"

        if episode_id is None:
            assigned_episode_id = f"{self._next_episode_seq:032x}"
            self._next_episode_seq += 1
        else:
            assigned_episode_id = episode_id

        created = FaultRecord(
            identity_digest=digest,
            episode_id=assigned_episode_id,
            code=code_val,
            subject_key=subject_val,
            source_revision=source_revision,
            severity=sev,
            observation_rev=1,
            first_observed_at=observed_at,
            last_observed_at=observed_at,
            details=frozen_details,
            details_omitted=False,
        )
        self._active[digest] = created
        return created

    def resolve(
        self,
        *,
        episode_id: str,
        code: AgentReasonCode | str,
        subject_key: str,
        expected_observation_rev: int,
        source_revision: int,
        resolved_at: str = "",
        resolution_reason: str = "later_success_observed",
    ) -> bool:
        """Resolve an active fault only on exact 4-tuple match and strictly newer revision.

        Requires ``episode_id``, ``code``, ``subject_key``, and
        ``expected_observation_rev`` to match the active record AND
        ``source_revision > active.source_revision``.
        """
        code_val = _normalize_code(code)
        subject_val = _normalize_subject_key(subject_key)
        require_strict_int(expected_observation_rev, "expected_observation_rev", min_value=1)
        require_strict_int(source_revision, "source_revision", min_value=0)
        if type(episode_id) is not str or not episode_id:
            return False

        digest = _fault_identity_digest(code_val, subject_val)
        existing = self._active.get(digest)
        if existing is None:
            return False
        if existing.episode_id != episode_id:
            return False
        if existing.code != code_val or existing.subject_key != subject_val:
            return False
        if existing.observation_rev != expected_observation_rev:
            return False
        if source_revision <= existing.source_revision:
            return False

        del self._active[digest]
        self._history_ring.append(
            ResolvedFaultEntry(
                identity_digest=digest,
                episode_id=existing.episode_id,
                code=existing.code,
                subject_key=existing.subject_key,
                observation_rev=existing.observation_rev,
                source_revision=existing.source_revision,
                covered_source_revision=source_revision,
                first_observed_at=existing.first_observed_at,
                resolved_at=resolved_at,
                resolution_reason=resolution_reason,
            )
        )
        while len(self._history_ring) > HISTORY_RING_LIMIT:
            self._history_ring.popleft()
            self._history_evicted_count += 1
        return True

    def to_payload(
        self,
        *,
        runtime_id: RuntimeId | str,
        instance_id: InstanceId | str,
        sample_seq: int,
        persisted_at: str,
    ) -> dict[str, Any]:
        """Build a ``diagnostics/faults.json`` payload strictly ``<= FAULTS_MAX_BYTES``.

        Uses pre-encode byte measurement via ``storage.codec.canonical_json_bytes``
        and deterministically degrades in three steps when over budget:
        1. Drop oldest entries from ``history_ring``;
        2. Strip ``details`` from active entries (``wait`` oldest-first, then ``fault``);
        3. Evict lowest-priority active entries (``wait`` oldest-first, then ``fault``),
           incrementing ``overflow_count`` and setting ``coverage = 'full_rescan_required'``.
        """
        runtime_val = _unwrap_id(runtime_id, "runtime_id")
        instance_val = _unwrap_id(instance_id, "instance_id")
        require_strict_int(sample_seq, "sample_seq", min_value=0)
        if type(persisted_at) is not str:
            raise ValidationError(
                "invalid_persisted_at", f"persisted_at must be str, got {type(persisted_at).__name__}"
            )

        active_items: list[dict[str, Any]] = [rec.to_dict() for rec in self._active.values()]
        history_items: list[dict[str, Any]] = [entry.to_dict() for entry in self._history_ring]
        overflow_count = self._overflow_count
        history_evicted_count = self._history_evicted_count
        coverage: FaultCoverage = self._coverage
        cursor_dict = self._roster_cursor.to_dict() if self._roster_cursor is not None else None

        def _build() -> dict[str, Any]:
            return {
                "schema_version": FAULTS_SCHEMA_VERSION,
                "kind": "agent_faults",
                "runtime_id": runtime_val,
                "instance_id": instance_val,
                "sample_seq": sample_seq,
                "coverage": coverage,
                "overflow_count": overflow_count,
                "history_evicted_count": history_evicted_count,
                "roster_cursor": cursor_dict,
                "active": active_items,
                "history_ring": history_items,
                "persisted_at": persisted_at,
            }

        def _fits(candidate: dict[str, Any]) -> bool:
            return len(canonical_json_bytes(candidate, record_type="agent_faults")) <= FAULTS_MAX_BYTES

        payload = _build()
        if _fits(payload):
            return payload

        # Step 1: drop oldest history_ring entries.
        while history_items and not _fits(payload):
            history_items.pop(0)
            history_evicted_count += 1
            payload = _build()

        # Step 2: strip optional details (wait oldest-first, then fault oldest-first).
        if not _fits(payload):
            detail_order = [i for i, item in enumerate(active_items) if item["severity"] == "wait"] + [
                i for i, item in enumerate(active_items) if item["severity"] != "wait"
            ]
            for idx in detail_order:
                item = active_items[idx]
                if not item["details"] and item["details_omitted"]:
                    continue
                item["details"] = {}
                item["details_omitted"] = True
                payload = _build()
                if _fits(payload):
                    return payload

        # Step 3: evict lowest-priority active entries (wait oldest-first, then fault oldest-first).
        while active_items and not _fits(payload):
            evict_idx = 0
            for idx, item in enumerate(active_items):
                if item["severity"] == "wait":
                    evict_idx = idx
                    break
            active_items.pop(evict_idx)
            overflow_count += 1
            coverage = "full_rescan_required"
            payload = _build()

        actual_bytes = len(canonical_json_bytes(payload, record_type="agent_faults"))
        if actual_bytes > FAULTS_MAX_BYTES:
            raise RecordSizeError("agent_faults", actual_bytes, FAULTS_MAX_BYTES)
        return payload


__all__ = (
    "ACTIVE_FAULTS_LIMIT",
    "AGENT_REASON_NAMESPACE",
    "FAULTS_MAX_BYTES",
    "FAULTS_SCHEMA_VERSION",
    "HISTORY_RING_LIMIT",
    "ROSTER_CURSOR_MAX_BYTES",
    "AgentReasonCode",
    "FaultCoverage",
    "FaultRecord",
    "FaultSeverity",
    "FaultStore",
    "ResolvedFaultEntry",
    "RosterCursor",
    "agent_reason",
)
