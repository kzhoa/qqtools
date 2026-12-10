"""Typed per-domain state, backoff, and retention ledger for Project I/O."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Hashable, Iterator
from dataclasses import dataclass
from typing import Generic, TypeVar

from .protocol import ValidationIdentity

_DEFAULT_INITIAL_BACKOFF_SECONDS = 5.0
_DEFAULT_MAX_BACKOFF_SECONDS = 300.0

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


@dataclass(frozen=True, slots=True)
class FailureBackoff:
    """Exponential retry state tracked per Project I/O operation key."""

    consecutive_failures: int
    retry_at: float


def _default_identity_of(key: object) -> ValidationIdentity:
    if isinstance(key, ValidationIdentity):
        return key
    if isinstance(key, tuple) and key and isinstance(key[0], ValidationIdentity):
        return key[0]
    raise TypeError(f"OperationLedger key must be ValidationIdentity or start with one: {key!r}")


class OperationLedger(Generic[K, V]):
    """Typed per-domain state container with epoch-safe pruning and backoff scheduling."""

    def __init__(
        self,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        identity_of: Callable[[K], ValidationIdentity] = _default_identity_of,
        initial_backoff_seconds: float = _DEFAULT_INITIAL_BACKOFF_SECONDS,
        max_backoff_seconds: float = _DEFAULT_MAX_BACKOFF_SECONDS,
    ) -> None:
        self._monotonic = monotonic
        self._identity_of = identity_of
        self._initial_backoff_seconds = initial_backoff_seconds
        self._max_backoff_seconds = max_backoff_seconds
        self._entries: dict[K, V] = {}
        self._backoffs: dict[K, FailureBackoff] = {}
        self._due_at: dict[K, float] = {}

    @property
    def entries(self) -> dict[K, V]:
        """Mutable mapping of domain values keyed by ``K``."""
        return self._entries

    @property
    def backoffs(self) -> dict[K, FailureBackoff]:
        """Mutable mapping of active failure backoffs keyed by ``K``."""
        return self._backoffs

    @property
    def due_at(self) -> dict[K, float]:
        """Mutable mapping of monotonic due timestamps keyed by ``K``."""
        return self._due_at

    def get(self, key: K, default: V | None = None) -> V | None:
        return self._entries.get(key, default)

    def set(self, key: K, value: V) -> None:
        self._entries[key] = value

    def pop(self, key: K, default: V | None = None) -> V | None:
        return self._entries.pop(key, default)

    def clear_entry(self, key: K) -> None:
        self._entries.pop(key, None)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[K]:
        return iter(self._entries)

    def schedule_due(self, key: K, due_at: float) -> None:
        """Record an explicit monotonic ``due_at`` timestamp for ``key``."""
        self._due_at[key] = due_at

    def schedule_delay(self, key: K, delay_seconds: float) -> float:
        """Schedule ``key`` due after ``delay_seconds`` and return the monotonic timestamp."""
        due = self._monotonic() + max(0.0, delay_seconds)
        self._due_at[key] = due
        return due

    def is_due(self, key: K, *, now: float | None = None) -> bool:
        """Return whether ``key`` has no future monotonic ``due_at`` deadline."""
        deadline = self._due_at.get(key)
        if deadline is None:
            return True
        current = self._monotonic() if now is None else now
        return deadline <= current

    def clear_due(self, key: K) -> float | None:
        return self._due_at.pop(key, None)

    def record_failure(
        self,
        key: K,
        *,
        initial_seconds: float | None = None,
        max_seconds: float | None = None,
    ) -> FailureBackoff:
        """Advance exponential backoff for ``key`` and return the updated state."""
        previous = self._backoffs.get(key)
        failures = previous.consecutive_failures + 1 if previous is not None else 1
        exponent = min(failures - 1, 6)
        base = self._initial_backoff_seconds if initial_seconds is None else initial_seconds
        cap = self._max_backoff_seconds if max_seconds is None else max_seconds
        delay = min(base * (2**exponent), cap)
        state = FailureBackoff(failures, self._monotonic() + delay)
        self._backoffs[key] = state
        return state

    def set_backoff(
        self,
        key: K,
        retry_at: float,
        *,
        consecutive_failures: int = 0,
    ) -> FailureBackoff:
        """Assign an explicit backoff deadline (for example a waiting-state delay)."""
        state = FailureBackoff(consecutive_failures, retry_at)
        self._backoffs[key] = state
        return state

    def retry_is_due(self, key: K, *, now: float | None = None) -> bool:
        """Return whether ``key`` is not blocked by an active failure backoff."""
        failure = self._backoffs.get(key)
        if failure is None:
            return True
        current = self._monotonic() if now is None else now
        return failure.retry_at <= current

    def clear_failure(self, key: K) -> FailureBackoff | None:
        return self._backoffs.pop(key, None)

    def prune_entries(
        self,
        active_identities: Collection[ValidationIdentity],
        *,
        retained_request_identities: Collection[ValidationIdentity] = (),
    ) -> None:
        """Scope domain entries and due schedules without evicting dormant backoffs."""
        active_set = frozenset(active_identities)
        retained_set = frozenset(retained_request_identities)
        for mapping in (self._entries, self._due_at):
            for key in tuple(mapping):
                identity = self._identity_of(key)
                if identity not in active_set and identity not in retained_set:
                    mapping.pop(key, None)

    def prune(
        self,
        *,
        registry_revision: int | None = None,
        executor_epoch: str | None = None,
        envelope: str | None = None,
        retained_request_identities: Collection[ValidationIdentity] = (),
        active_identities: Collection[ValidationIdentity] | None = None,
    ) -> None:
        """Prune stale revision/epoch state while preserving dormant and unknown-lock backoffs.

        Invariants:
        - An ``"unknown"`` envelope (for example, a busy executor lock) never wipes
          retry, due, or domain state.
        - A producer's resident/active subset (`active_identities`) may scope
          domain entries and due timestamps, but never erases a dormant binding's
          current-revision/current-epoch backoff.
        """
        if envelope == "unknown":
            return
        retained_set = frozenset(retained_request_identities)
        active_set = None if active_identities is None else frozenset(active_identities)

        def is_current_revision_and_epoch(identity: ValidationIdentity) -> bool:
            revision_ok = registry_revision is None or identity.registry_revision == registry_revision
            epoch_ok = executor_epoch is None or identity.executor_epoch == executor_epoch
            return revision_ok and epoch_ok

        for key in tuple(self._backoffs):
            identity = self._identity_of(key)
            if not is_current_revision_and_epoch(identity) and identity not in retained_set:
                self._backoffs.pop(key, None)

        for mapping in (self._entries, self._due_at):
            for key in tuple(mapping):
                identity = self._identity_of(key)
                if identity in retained_set:
                    continue
                if not is_current_revision_and_epoch(identity):
                    mapping.pop(key, None)
                    continue
                if active_set is not None and identity not in active_set:
                    mapping.pop(key, None)
