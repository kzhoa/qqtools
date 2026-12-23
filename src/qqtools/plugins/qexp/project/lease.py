"""Shared lease policy, immutable clock observation archive, and task lease records.

Shares Rank 69 ``PROJECT_CONFIG`` via ``locks.project_config_key()`` and declares
zero ``IntEnum`` lock ranks. Never reads local machine clock cache files.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Final

from ..kernel import (
    AttemptId,
    BootId,
    ClockObservation,
    ClockProviderKind,
    ConflictError,
    FailClosedError,
    FencingToken,
    LeasePolicy,
    MachineName,
    TaskId,
    ValidationError,
    format_utc_seconds,
    is_valid_utc_timestamp,
    parse_utc_strict,
    require_finite_float,
    require_identifier,
    require_strict_int,
)
from ..storage import (
    AlreadyExistsError,
    DurableStore,
    LockKey,
    MutationFence,
    StrictJsonError,
    canonical_json_bytes,
    canonical_json_digest,
    fenced_mutations,
    require_mapping_exact_keys,
)
from .format import FORMAT_VERSION
from .layout import CLOCK_OBSERVATION_MAX_BYTES, LEASE_MAX_BYTES, LEASE_POLICY_MAX_BYTES, ProjectLayout
from .locks import LockSpec, ProjectLockManager

_POLICY_FIELDS: Final[tuple[str, ...]] = tuple(f.name for f in fields(LeasePolicy))
_POLICY_KEYS: Final[frozenset[str]] = frozenset({"schema_format", *_POLICY_FIELDS})
_LEASE_ENVELOPE_KEYS: Final[frozenset[str]] = frozenset({"lease"})
_LEASE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "task_id",
        "attempt_id",
        "fencing_token",
        "machine_name",
        "lease_seq",
        "renewed_at",
        "lease_expires_at",
        "clock_observation_id",
        "clock_error_bound_seconds",
    }
)


def _require_keys(data: object, expected: frozenset[str], record_type: str) -> Mapping[str, Any]:
    try:
        return require_mapping_exact_keys(data, expected, record_type=record_type)
    except StrictJsonError as exc:
        raise FailClosedError("corrupt_lease_record", str(exc)) from exc


def _lock_specs(locks: ProjectLockManager, target: LockKey, *, write: bool) -> tuple[LockSpec, ...]:
    schema_key = locks.schema_key()
    held_paths = {key.canonical_path for key, _ in locks.held_locks() if key.domain == "shared"}
    if target.canonical_path in held_paths:
        locks.assert_held(schema_key, min_mode="shared")
        if write:
            locks.assert_held(target, min_mode="exclusive")
        return ()
    target_spec = LockSpec(target, mode="exclusive" if write else "shared", create=write)
    if schema_key.canonical_path in held_paths:
        return (target_spec,)
    return (LockSpec(schema_key, mode="shared", create=False), target_spec)


def _policy_to_dict(policy: LeasePolicy) -> dict[str, object]:
    data: dict[str, object] = {name: getattr(policy, name) for name in _POLICY_FIELDS}
    data["schema_format"] = FORMAT_VERSION
    data["clock_provider_priority"] = [p.value for p in policy.clock_provider_priority]
    return data


def _policy_from_dict(data: object) -> LeasePolicy:
    m = _require_keys(data, _POLICY_KEYS, "lease_policy")
    fmt = require_strict_int(m["schema_format"], "schema_format")
    if fmt != FORMAT_VERSION:
        raise FailClosedError("unsupported_project_format", f"Expected Format-{FORMAT_VERSION}, got {fmt!r}.")
    raw_providers = m["clock_provider_priority"]
    if type(raw_providers) is not list or any(type(p) is not str for p in raw_providers):
        raise FailClosedError("corrupt_lease_record", "clock_provider_priority must be a JSON array of strings.")
    try:
        providers = tuple(ClockProviderKind(p) for p in raw_providers)
    except ValueError as exc:
        raise FailClosedError("corrupt_lease_record", f"Unknown clock provider in {raw_providers!r}.") from exc
    kwargs: dict[str, Any] = {name: m[name] for name in _POLICY_FIELDS}
    kwargs["clock_provider_priority"] = providers
    return LeasePolicy(**kwargs)


def _observation_to_dict(machine_name: MachineName, observation: ClockObservation) -> dict[str, object]:
    dt = observation.observed_at
    observed_at = format_utc_seconds(dt) if dt.microsecond == 0 else f"{dt.strftime('%Y-%m-%dT%H:%M:%S.%f')}Z"
    return {
        "schema_format": FORMAT_VERSION,
        "machine_name": machine_name.value,
        "observation_id": observation.observation_id,
        "provider": observation.provider.value,
        "observed_at": observed_at,
        "monotonic_observed_at": observation.monotonic_observed_at,
        "boot_id": observation.boot_id.value,
        "lower_error_seconds": observation.lower_error_seconds,
        "upper_error_seconds": observation.upper_error_seconds,
        "max_drift_rate": observation.max_drift_rate,
        "provider_margin_seconds": observation.provider_margin_seconds,
    }


@dataclass(frozen=True, slots=True)
class TaskLeaseRecord:
    """High-frequency bounded lease record persisted at ``tasks/<id>/lease.<token>.json``."""

    task_id: TaskId
    attempt_id: AttemptId
    fencing_token: FencingToken
    machine_name: MachineName
    lease_seq: int
    renewed_at: str
    lease_expires_at: str
    clock_observation_id: str
    clock_error_bound_seconds: float

    def __post_init__(self) -> None:
        if type(self.task_id) is not TaskId or type(self.attempt_id) is not AttemptId:
            raise ValidationError("invalid_lease_identity", "task_id and attempt_id must be typed IDs.")
        if self.attempt_id.task_id != self.task_id:
            raise ValidationError("attempt_task_mismatch", "attempt_id does not belong to task_id.")
        if type(self.fencing_token) is not FencingToken or type(self.machine_name) is not MachineName:
            raise ValidationError("invalid_lease_identity", "fencing_token and machine_name must be typed IDs.")
        require_strict_int(self.lease_seq, "lease_seq", min_value=1)
        if not is_valid_utc_timestamp(self.renewed_at) or not is_valid_utc_timestamp(self.lease_expires_at):
            raise ValidationError("invalid_utc_timestamp", "renewed_at and lease_expires_at must be strict UTC.")
        if parse_utc_strict(self.lease_expires_at) < parse_utc_strict(self.renewed_at):
            raise ValidationError("invalid_lease_window", "lease_expires_at must be >= renewed_at.")
        require_identifier(self.clock_observation_id, "clock_observation_id")
        bound = require_finite_float(self.clock_error_bound_seconds, "clock_error_bound_seconds", min_value=0.0)
        object.__setattr__(self, "clock_error_bound_seconds", bound)

    def to_dict(self) -> dict[str, object]:
        return {
            "lease": {
                "task_id": self.task_id.value,
                "attempt_id": self.attempt_id.value,
                "fencing_token": self.fencing_token.value,
                "machine_name": self.machine_name.value,
                "lease_seq": self.lease_seq,
                "renewed_at": self.renewed_at,
                "lease_expires_at": self.lease_expires_at,
                "clock_observation_id": self.clock_observation_id,
                "clock_error_bound_seconds": self.clock_error_bound_seconds,
            }
        }

    def encoded_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict(), max_bytes=LEASE_MAX_BYTES, record_type="task_lease")

    @classmethod
    def from_dict(cls, data: object) -> TaskLeaseRecord:
        envelope = _require_keys(data, _LEASE_ENVELOPE_KEYS, "task_lease")
        m = _require_keys(envelope["lease"], _LEASE_KEYS, "task_lease.lease")
        if any(type(m[k]) is not str for k in ("task_id", "attempt_id", "machine_name")):
            raise FailClosedError("corrupt_lease_record", "task_id, attempt_id, and machine_name must be strings.")
        return cls(
            task_id=TaskId(m["task_id"]),
            attempt_id=AttemptId.parse(m["attempt_id"]),
            fencing_token=FencingToken(m["fencing_token"]),
            machine_name=MachineName(m["machine_name"]),
            lease_seq=m["lease_seq"],
            renewed_at=m["renewed_at"],
            lease_expires_at=m["lease_expires_at"],
            clock_observation_id=m["clock_observation_id"],
            clock_error_bound_seconds=m["clock_error_bound_seconds"],
        )


class LeasePolicyStore:
    """Rank-69 (``PROJECT_CONFIG``) store for ``project/lease-policy.json``."""

    def __init__(
        self, layout: ProjectLayout | Path, *, storage: DurableStore, locks: ProjectLockManager | None = None
    ) -> None:
        self._layout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        self._storage = storage
        self._locks = locks if locks is not None else ProjectLockManager(self._layout)

    def read_lease_policy(self) -> LeasePolicy:
        with self._locks.acquire_specs(_lock_specs(self._locks, self._locks.project_config_key(), write=False)) as acqs:
            if any(not a.acquired for a in acqs):
                if all(a.is_missing for a in acqs if not a.acquired):
                    return LeasePolicy()
                raise FailClosedError("lease_policy_lock_unavailable", "Failed to acquire lease policy read lock.")
            try:
                raw = self._storage.read_json_limited(
                    self._layout.lease_policy_file, max_bytes=LEASE_POLICY_MAX_BYTES, record_type="lease_policy"
                )
            except FileNotFoundError:
                return LeasePolicy()
            return _policy_from_dict(raw)

    def save_lease_policy(self, policy: LeasePolicy, *, mutation_fence: MutationFence | None = None) -> LeasePolicy:
        if type(policy) is not LeasePolicy:
            raise ValidationError("invalid_lease_policy", "Expected LeasePolicy.")
        with fenced_mutations(mutation_fence):
            with self._locks.acquire_specs(
                _lock_specs(self._locks, self._locks.project_config_key(), write=True)
            ) as acqs:
                if any(not a.acquired for a in acqs):
                    raise FailClosedError("lease_policy_lock_unavailable", "Failed to acquire lease policy write lock.")
                self._storage.atomic_replace_json(
                    self._layout.lease_policy_file, _policy_to_dict(policy), max_bytes=LEASE_POLICY_MAX_BYTES
                )
        return policy


def archive_clock_observation(
    layout: ProjectLayout,
    *,
    storage: DurableStore,
    machine_name: MachineName,
    observation_id: str,
    observation: ClockObservation,
    mutation_fence: MutationFence | None = None,
) -> Path:
    """Persist an immutable shared audit copy of a caller-supplied ``ClockObservation``."""
    if type(layout) is not ProjectLayout or type(machine_name) is not MachineName:
        raise ValidationError("invalid_clock_archive_args", "Expected ProjectLayout and MachineName.")
    require_identifier(observation_id, "observation_id")
    if type(observation) is not ClockObservation or type(observation.boot_id) is not BootId:
        raise ValidationError("invalid_clock_observation", "Expected valid ClockObservation with BootId.")
    if observation_id != observation.observation_id:
        raise ValidationError("clock_observation_id_mismatch", f"{observation_id!r} != {observation.observation_id!r}.")
    payload = _observation_to_dict(machine_name, observation)
    canonical_json_bytes(payload, max_bytes=CLOCK_OBSERVATION_MAX_BYTES, record_type="clock_observation")
    expected_digest = canonical_json_digest(payload)
    target = layout.machine_clock_observations_dir(machine_name) / f"{observation_id}.json"
    with fenced_mutations(mutation_fence):
        try:
            storage.create_if_absent_json(target, payload, max_bytes=CLOCK_OBSERVATION_MAX_BYTES)
        except AlreadyExistsError as exc:
            existing = storage.read_json_limited(
                target, max_bytes=CLOCK_OBSERVATION_MAX_BYTES, record_type="clock_observation"
            )
            if canonical_json_digest(existing) != expected_digest:
                raise ConflictError(
                    "clock_observation_conflict", f"Conflicting observation {observation_id!r}."
                ) from exc
            storage.ensure_file_and_parent_durable(
                target,
                expected_sha256=expected_digest,
                max_bytes=CLOCK_OBSERVATION_MAX_BYTES,
            )
    return target


def read_task_lease(
    layout: ProjectLayout, *, storage: DurableStore, task_id: TaskId, fencing_token: FencingToken
) -> TaskLeaseRecord | None:
    """Read ``tasks/<task_id>/lease.<fencing_token>.json`` without creating locks or files."""
    if type(layout) is not ProjectLayout or type(task_id) is not TaskId or type(fencing_token) is not FencingToken:
        raise ValidationError("invalid_lease_args", "Expected ProjectLayout, TaskId, and FencingToken.")
    path = layout.task_lease_file(task_id, fencing_token)
    try:
        raw = storage.read_json_limited(path, max_bytes=LEASE_MAX_BYTES, record_type="task_lease")
    except FileNotFoundError:
        return None
    record = TaskLeaseRecord.from_dict(raw)
    if record.task_id != task_id or record.fencing_token != fencing_token:
        raise FailClosedError("corrupt_lease_record", f"Lease file identity mismatch at {path}.")
    return record


def write_task_lease(
    layout: ProjectLayout,
    *,
    storage: DurableStore,
    locks: ProjectLockManager,
    record: TaskLeaseRecord,
    mutation_fence: MutationFence | None = None,
) -> TaskLeaseRecord:
    """Monotonically update ``tasks/<id>/lease.<token>.json`` without touching ``v<N>.json``.

    Caller authority contract: higher-level services (e.g., ``ExecutionClaimService``)
    must hold ``SCHEMA(10, SH) -> TASK(50, EX)`` continuously while verifying that the
    current Task head still carries a matching ``active_claim`` in ``bounded_lease`` mode
    and ``claimed`` phase before calling this helper.
    """
    if type(layout) is not ProjectLayout or type(record) is not TaskLeaseRecord:
        raise ValidationError("invalid_task_lease", "Expected ProjectLayout and TaskLeaseRecord.")
    record.encoded_bytes()
    with fenced_mutations(mutation_fence):
        with locks.acquire_specs(_lock_specs(locks, locks.task_key(record.task_id), write=True)) as acqs:
            if any(not a.acquired for a in acqs):
                raise FailClosedError("task_lease_lock_unavailable", f"Failed to lock task {record.task_id.value}.")
            existing = read_task_lease(
                layout, storage=storage, task_id=record.task_id, fencing_token=record.fencing_token
            )
            if existing is not None:
                if (existing.task_id, existing.attempt_id, existing.fencing_token, existing.machine_name) != (
                    record.task_id,
                    record.attempt_id,
                    record.fencing_token,
                    record.machine_name,
                ):
                    raise ConflictError(
                        "lease_identity_mismatch", f"Lease identity mismatch for {record.task_id.value}."
                    )
                if record.lease_seq <= existing.lease_seq:
                    raise ConflictError(
                        "lease_seq_not_monotonic",
                        f"lease_seq {record.lease_seq} must exceed existing {existing.lease_seq}.",
                    )
            storage.atomic_replace_json(
                layout.task_lease_file(record.task_id, record.fencing_token),
                record.to_dict(),
                max_bytes=LEASE_MAX_BYTES,
            )
    return record


__all__ = (
    "LeasePolicyStore",
    "TaskLeaseRecord",
    "archive_clock_observation",
    "read_task_lease",
    "write_task_lease",
)
