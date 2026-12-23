"""Shared-domain lock rank table, ``LockSpec``, and ``ProjectLockManager``.

Delegates all locking and strict total-order checks to ``storage.LockHierarchy``.
Deliberately declares ZERO ``class Shared*LockRank(IntEnum)`` types so each
rank slot remains uniquely owned by its declaring module.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

from ..kernel import Digest, GroupName, MachineName, ScopeKey, TaskId, ValidationError
from ..storage import (
    LockAcquisition,
    LockHierarchy,
    LockKey,
    LockMode,
    LockOrderViolationError,
    LockProbeState,
    probe_lock_held,
)
from .format import SharedSchemaLockRank
from .layout import ProjectLayout

_VALID_MODES: Final[frozenset[str]] = frozenset({"shared", "exclusive"})
_EXCLUSIVE_ONLY_RANKS: Final[frozenset[int]] = frozenset({20, 30, 40, 50, 60, 65, 66, 75})

SHARED_LOCK_RANKS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "SCHEMA": SharedSchemaLockRank.SCHEMA.value,
        "IDEMPOTENCY": 20,
        "DEPENDENCY_GRAPH": 30,
        "GROUP": 40,
        "TASK": 50,
        "GATHER": 60,
        "RANK_AUTHORITY": 65,
        "REGISTRATIONS": 66,
        "MACHINE": 67,
        "PROJECT_CONFIG": 69,
        "OBLIGATIONS": 70,
        "PROGRESS_PROJECTION": 75,
        "SCOPE_ROOT": 80,
        "SCOPE_SHARD": 81,
        "PROJECTION_LEAF": 90,
    }
)


def _require_shared_key(key: LockKey) -> LockKey:
    if type(key) is not LockKey:
        raise ValidationError("invalid_lock_key", f"Expected LockKey, got {type(key).__name__}.")
    if key.domain != "shared":
        raise LockOrderViolationError(
            f"cross_domain_lock_forbidden: ProjectLockManager requires domain='shared', got {key.domain!r}"
        )
    return key


def _validate_mode_for_key(key: LockKey, mode: LockMode) -> None:
    if mode == "shared" and key.rank in _EXCLUSIVE_ONLY_RANKS:
        raise LockOrderViolationError(
            f"shared_mode_forbidden_for_rank: rank {key.rank} requires exclusive mode ({key.canonical_path})"
        )


def _validate_rank_authority_leaf(hierarchy: LockHierarchy, key: LockKey) -> None:
    rank_auth = SHARED_LOCK_RANKS["RANK_AUTHORITY"]
    if key.rank >= SHARED_LOCK_RANKS["OBLIGATIONS"] and any(
        held_key.domain == "shared" and held_key.rank == rank_auth for held_key, _ in hierarchy.held_locks()
    ):
        raise LockOrderViolationError(
            f"rank_authority_leaf_violation: cannot acquire rank {key.rank} while RANK_AUTHORITY(65) is held"
        )


def _scope_rank(scope_key: ScopeKey) -> int:
    value = scope_key.value
    if value in {"ready:catalog", "dep:graph"}:
        return SHARED_LOCK_RANKS["SCOPE_ROOT"]
    return SHARED_LOCK_RANKS["SCOPE_SHARD"]


@dataclass(frozen=True, slots=True)
class LockSpec:
    """Declarative request for acquiring one shared-domain lock."""

    key: LockKey
    mode: LockMode = "exclusive"
    blocking: bool = True
    create: bool | None = None

    def __post_init__(self) -> None:
        _require_shared_key(self.key)
        if self.mode not in _VALID_MODES:
            raise ValidationError("invalid_lock_mode", f"mode must be 'shared' or 'exclusive', got {self.mode!r}.")
        _validate_mode_for_key(self.key, self.mode)
        if type(self.blocking) is not bool:
            raise ValidationError(
                "invalid_lock_blocking", f"blocking must be bool, got {type(self.blocking).__name__}."
            )
        if self.create is not None and type(self.create) is not bool:
            raise ValidationError(
                "invalid_lock_create",
                f"create must be bool or None, got {type(self.create).__name__}.",
            )

    @property
    def effective_create(self) -> bool:
        """Default ``create=False`` for shared reads and ``create=True`` for exclusive writes."""
        if self.create is not None:
            return self.create
        return self.mode == "exclusive"

    @property
    def sort_key(self) -> tuple[int, str]:
        return (self.key.rank, self.key.canonical_path)


def sort_lock_specs(specs: Sequence[LockSpec]) -> tuple[LockSpec, ...]:
    """Validate and sort ``LockSpec`` entries strictly by ``(rank, canonical_path)``."""
    validated: list[LockSpec] = []
    for spec in specs:
        if type(spec) is not LockSpec:
            raise ValidationError("invalid_lock_spec", f"Expected LockSpec, got {type(spec).__name__}.")
        validated.append(spec)

    seen_ranks: dict[str, int] = {}
    for spec in validated:
        canonical = spec.key.canonical_path
        prev_rank = seen_ranks.get(canonical)
        if prev_rank is not None:
            if prev_rank != spec.key.rank:
                raise LockOrderViolationError(
                    f"inconsistent_rank_for_path: {prev_rank} vs {spec.key.rank} ({canonical})"
                )
            raise LockOrderViolationError(f"duplicate_lock_forbidden: {canonical}")
        seen_ranks[canonical] = spec.key.rank

    rank_auth = SHARED_LOCK_RANKS["RANK_AUTHORITY"]
    if any(s.key.rank == rank_auth for s in validated) and any(
        s.key.rank >= SHARED_LOCK_RANKS["OBLIGATIONS"] for s in validated
    ):
        raise LockOrderViolationError(
            "rank_authority_leaf_violation: cannot combine RANK_AUTHORITY(65) with ranks 70..90"
        )
    return tuple(sorted(validated, key=lambda item: item.sort_key))


class ProjectLockManager:
    """Shared-domain lock facade backed by ``storage.LockHierarchy``."""

    def __init__(self, layout: ProjectLayout | Path, *, hierarchy: LockHierarchy | None = None) -> None:
        self._layout: ProjectLayout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        self._hierarchy: LockHierarchy = hierarchy if hierarchy is not None else LockHierarchy()

    @property
    def layout(self) -> ProjectLayout:
        return self._layout

    @property
    def hierarchy(self) -> LockHierarchy:
        return self._hierarchy

    # --- Shared LockKey builders ---

    def schema_key(self) -> LockKey:
        return LockKey(domain="shared", rank=SHARED_LOCK_RANKS["SCHEMA"], path=self._layout.schema_lock_file)

    def idempotency_key(self, key_digest: Digest | str) -> LockKey:
        return LockKey(
            domain="shared",
            rank=SHARED_LOCK_RANKS["IDEMPOTENCY"],
            path=self._layout.idempotency_lock_file(key_digest),
        )

    def dependency_graph_key(self) -> LockKey:
        return LockKey(
            domain="shared",
            rank=SHARED_LOCK_RANKS["DEPENDENCY_GRAPH"],
            path=self._layout.dependency_graph_lock_file,
        )

    def group_key(self, group_name: GroupName | str) -> LockKey:
        return LockKey(
            domain="shared",
            rank=SHARED_LOCK_RANKS["GROUP"],
            path=self._layout.group_lock_file(group_name),
        )

    def task_key(self, task_id: TaskId | str) -> LockKey:
        return LockKey(
            domain="shared",
            rank=SHARED_LOCK_RANKS["TASK"],
            path=self._layout.task_lock_file(task_id),
        )

    def gather_key(self, machine_name: MachineName | str) -> LockKey:
        return LockKey(
            domain="shared",
            rank=SHARED_LOCK_RANKS["GATHER"],
            path=self._layout.gather_lock_file(machine_name),
        )

    def rank_authority_key(self) -> LockKey:
        return LockKey(
            domain="shared",
            rank=SHARED_LOCK_RANKS["RANK_AUTHORITY"],
            path=self._layout.rank_authority_lock_file,
        )

    def registrations_key(self) -> LockKey:
        return LockKey(
            domain="shared",
            rank=SHARED_LOCK_RANKS["REGISTRATIONS"],
            path=self._layout.registrations_lock_file,
        )

    def machine_key(self, machine_name: MachineName | str) -> LockKey:
        return LockKey(
            domain="shared",
            rank=SHARED_LOCK_RANKS["MACHINE"],
            path=self._layout.machine_lock_file(machine_name),
        )

    def project_config_key(self) -> LockKey:
        return LockKey(
            domain="shared",
            rank=SHARED_LOCK_RANKS["PROJECT_CONFIG"],
            path=self._layout.project_config_lock_file,
        )

    def obligations_key(self) -> LockKey:
        return LockKey(
            domain="shared",
            rank=SHARED_LOCK_RANKS["OBLIGATIONS"],
            path=self._layout.obligations_lock_file,
        )

    def progress_projection_key(self, task_id: TaskId | str) -> LockKey:
        return LockKey(
            domain="shared",
            rank=SHARED_LOCK_RANKS["PROGRESS_PROJECTION"],
            path=self._layout.progress_lock_file(task_id),
        )

    def scope_key(self, scope_key: ScopeKey) -> LockKey:
        return LockKey(
            domain="shared",
            rank=_scope_rank(scope_key),
            path=self._layout.scope_lock_file(scope_key),
        )

    # --- Acquisition and assertion primitives ---

    @contextmanager
    def _acquire_guarded(
        self,
        key: LockKey,
        mode: LockMode,
        *,
        blocking: bool,
        create: bool,
    ) -> Iterator[LockAcquisition]:
        _validate_rank_authority_leaf(self._hierarchy, key)
        ctx = (
            self._hierarchy.shared(key, blocking=blocking, create=create)
            if mode == "shared"
            else self._hierarchy.exclusive(key, blocking=blocking, create=create)
        )
        with ctx as acq:
            yield acq

    def shared(
        self,
        key: LockKey,
        *,
        blocking: bool = True,
        create: bool = False,
    ) -> AbstractContextManager[LockAcquisition]:
        """Acquire a shared-domain lock in ``LOCK_SH`` mode (defaults to ``create=False``)."""
        checked = _require_shared_key(key)
        _validate_mode_for_key(checked, "shared")
        return self._acquire_guarded(checked, "shared", blocking=blocking, create=create)

    def exclusive(
        self,
        key: LockKey,
        *,
        blocking: bool = True,
        create: bool = True,
    ) -> AbstractContextManager[LockAcquisition]:
        """Acquire a shared-domain lock in ``LOCK_EX`` mode."""
        checked = _require_shared_key(key)
        return self._acquire_guarded(checked, "exclusive", blocking=blocking, create=create)

    @contextmanager
    def acquire_specs(self, specs: Sequence[LockSpec]) -> Iterator[tuple[LockAcquisition, ...]]:
        """Acquire ``specs`` sorted by ``(rank, canonical_path)``.

        Releases any already-acquired locks immediately if a spec fails to acquire,
        yielding the acquisition tuple (with the failed entry marked ``acquired=False``).
        """
        ordered = sort_lock_specs(specs)
        if not ordered:
            yield ()
            return

        results: list[LockAcquisition] = []
        with ExitStack() as exit_stack:
            all_acquired = True
            for spec in ordered:
                ctx = (
                    self.shared(spec.key, blocking=spec.blocking, create=spec.effective_create)
                    if spec.mode == "shared"
                    else self.exclusive(spec.key, blocking=spec.blocking, create=spec.effective_create)
                )
                acq = exit_stack.enter_context(ctx)
                results.append(acq)
                if not acq.acquired:
                    all_acquired = False
                    break
            if all_acquired:
                yield tuple(results)
                return
        yield tuple(results)

    def assert_held(self, key: LockKey, *, min_mode: LockMode = "shared") -> None:
        """Assert ``key`` is held on the current OS thread with at least ``min_mode``."""
        self._hierarchy.assert_held(_require_shared_key(key), min_mode=min_mode)

    def assert_stack_empty(self) -> None:
        """Assert zero locks are held on the current OS thread."""
        self._hierarchy.assert_stack_empty()

    def held_locks(self) -> tuple[tuple[LockKey, LockMode], ...]:
        """Return currently held locks on the current OS thread."""
        return self._hierarchy.held_locks()

    def is_shared_held(self) -> bool:
        """Return whether any shared-domain lock is held on the current OS thread."""
        return self._hierarchy.is_domain_held("shared")

    def probe_held(self, key: LockKey) -> LockProbeState:
        """Non-creating instantaneous probe for ``key`` (safe under ``read_only_guard()``)."""
        return probe_lock_held(_require_shared_key(key).path)

    def read_only_schema_lock(self, *, blocking: bool = True) -> AbstractContextManager[LockAcquisition]:
        """Acquire ``SCHEMA(10, SH)`` with ``create=False`` for read-only callers."""
        return self.shared(self.schema_key(), blocking=blocking, create=False)


__all__ = (
    "SHARED_LOCK_RANKS",
    "LockSpec",
    "ProjectLockManager",
    "sort_lock_specs",
)
