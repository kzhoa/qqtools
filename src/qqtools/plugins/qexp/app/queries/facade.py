"""Unified read-only ``QueryFacade`` entrypoint for ``qexp.app.queries``.

Zero disk writes, zero lock-file creation, zero ``agent.{daemon,reactor,...}``
imports, and strict ``storage.read_only_guard("query_facade", process_wide=...)``
enforcement with ``contextvars.copy_context().run`` propagation support.
"""

from __future__ import annotations

import contextvars
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Final, TypeVar

from ...kernel import (
    ProofVerdict,
    ReasonRef,
    RuntimeId,
    ScopeKey,
    ValidationError,
    WorkBudget,
    WorkBudgetPolicy,
    require_strict_bool,
)
from ...machine import CapacityLedger, MachinePaths, OccupancySnapshot, PreemptibleLeaseObservation
from ...project import ProjectLayout, ProjectLockManager, ProjectTruthReader
from ...projections.coverage.vector import CoverageEnvelope, CoverageState, ProjectionReasonCode
from ...projections.observation.index import ObservationIndex
from ...projections.observation.query_store import ObservationQueryStore
from ...projections.ready.index import ReadyIndex
from ...projections.ready.selector import QueueEngine
from ...storage import DurableStore, LockAcquisition, LockHierarchy, LockKey, read_only_guard

_T = TypeVar("_T")

DEFAULT_CLI_QUERY_BUDGET_POLICY: Final[WorkBudgetPolicy] = WorkBudgetPolicy(
    items_limit=1024,
    operations_limit=1024,
    bytes_limit=16 * 1024 * 1024,
    soft_deadline_ms=10_000,
)


class QueryFacade:
    """Unified read-only query plumbing shared by all L4.3 domain query modules.

    Pure read-only CLI commands instantiate with ``process_wide_guard=True``;
    mixed read/write CLI commands use ``process_wide_guard=False`` and propagate
    the scoped guard to read-only worker threads via ``run_in_thread_context``.
    """

    def __init__(
        self,
        runtime_root: Path | None = None,
        *,
        shared_root: Path | None = None,
        process_wide_guard: bool = True,
        oneshot_port_factory: Callable[[Path, RuntimeId], Any] | None = None,
        store: DurableStore | None = None,
        locks: LockHierarchy | None = None,
    ) -> None:
        if runtime_root is not None and not isinstance(runtime_root, Path):
            raise ValidationError("invalid_runtime_root", "runtime_root must be a Path or None.")
        if shared_root is not None and not isinstance(shared_root, Path):
            raise ValidationError("invalid_shared_root", "shared_root must be a Path or None.")
        require_strict_bool(process_wide_guard, "process_wide_guard")
        if oneshot_port_factory is not None and not callable(oneshot_port_factory):
            raise ValidationError("invalid_oneshot_port_factory", "oneshot_port_factory must be callable or None.")
        if store is not None and not isinstance(store, DurableStore):
            raise ValidationError("invalid_store", "store must be a DurableStore or None.")
        if locks is not None and not isinstance(locks, LockHierarchy):
            raise ValidationError("invalid_locks", "locks must be a LockHierarchy or None.")

        self._runtime_root: Path | None = runtime_root
        self._shared_root: Path | None = shared_root
        self._process_wide_guard: bool = process_wide_guard
        self._oneshot_port_factory = oneshot_port_factory
        self._store: DurableStore = store if store is not None else DurableStore()
        self._locks: LockHierarchy = locks if locks is not None else LockHierarchy()

    @property
    def runtime_root(self) -> Path | None:
        return self._runtime_root

    @property
    def shared_root(self) -> Path | None:
        return self._shared_root

    @property
    def process_wide_guard(self) -> bool:
        return self._process_wide_guard

    @property
    def store(self) -> DurableStore:
        return self._store

    @property
    def locks(self) -> LockHierarchy:
        return self._locks

    # ------------------------------------------------------------------
    # Read-only guard and context propagation
    # ------------------------------------------------------------------

    def read_only_context(self) -> AbstractContextManager[None]:
        """Enter ``storage.read_only_guard('query_facade', process_wide=...)``."""
        return read_only_guard("query_facade", process_wide=self._process_wide_guard)

    def run_read_only(self, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        """Execute ``fn(*args, **kwargs)`` under this facade's read-only guard."""
        with self.read_only_context():
            return fn(*args, **kwargs)

    def capture_read_only_runner(self) -> Callable[..., Any]:
        """Capture the active ``contextvars`` context for worker-thread propagation.

        Each invocation runs on a fresh ``ctx.copy()`` and always enforces
        ``self.run_read_only(...)`` so overlapping threads never collide and
        unguarded capture sites still cannot bypass ``read_only_guard``.
        """
        ctx = contextvars.copy_context()

        def _invoke(fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
            return ctx.copy().run(self.run_read_only, fn, *args, **kwargs)

        return _invoke

    def run_in_thread_context(
        self,
        ctx: contextvars.Context,
        fn: Callable[..., _T],
        *args: Any,
        **kwargs: Any,
    ) -> _T:
        """Execute ``fn(*args, **kwargs)`` under ``read_only_guard`` on a copy of ``ctx``."""
        return ctx.copy().run(self.run_read_only, fn, *args, **kwargs)

    # ------------------------------------------------------------------
    # Non-creating shared locks and coverage envelopes
    # ------------------------------------------------------------------

    def shared_lock_readonly(
        self,
        key: LockKey,
        *,
        blocking: bool = True,
    ) -> AbstractContextManager[LockAcquisition]:
        """Acquire a shared-domain ``LOCK_SH`` lock strictly with ``create=False``."""
        if type(key) is not LockKey or key.domain != "shared":
            raise ValidationError("invalid_shared_lock_key", "shared_lock_readonly requires a shared-domain LockKey.")
        require_strict_bool(blocking, "blocking")
        return self._locks.shared(key, blocking=blocking, create=False)

    @staticmethod
    def verified_coverage() -> CoverageEnvelope:
        """Return a clean ``VERIFIED`` coverage envelope for complete read-only results."""
        return CoverageEnvelope(state=CoverageState.VERIFIED, verdict=ProofVerdict.VERIFIED)

    @staticmethod
    def unverified_coverage(
        reason: ReasonRef,
        *,
        verdict: ProofVerdict = ProofVerdict.UNVERIFIED,
        dirty_scope_ids: Sequence[ScopeKey] = (),
        omitted_count: int = 0,
        overflow_count: int = 0,
        full_rescan_required: bool = False,
    ) -> CoverageEnvelope:
        """Build an ``UNVERIFIED`` coverage envelope without masking read gaps."""
        return CoverageEnvelope(
            state=CoverageState.UNVERIFIED,
            verdict=verdict,
            reason=reason,
            dirty_scope_ids=tuple(dirty_scope_ids),
            omitted_count=omitted_count,
            overflow_count=overflow_count,
            full_rescan_required=full_rescan_required,
        )

    @staticmethod
    def incomplete_coverage(
        reason: ReasonRef | None = None,
        *,
        state: CoverageState = CoverageState.INCOMPLETE,
        verdict: ProofVerdict = ProofVerdict.INCOMPLETE,
        dirty_scope_ids: Sequence[ScopeKey] = (),
        omitted_count: int = 0,
        overflow_count: int = 0,
        full_rescan_required: bool = False,
    ) -> CoverageEnvelope:
        """Build an ``INCOMPLETE`` or ``PARTIAL`` coverage envelope."""
        if state not in (CoverageState.INCOMPLETE, CoverageState.PARTIAL):
            raise ValidationError(
                "invalid_incomplete_state",
                f"incomplete_coverage requires INCOMPLETE or PARTIAL, got {state!r}.",
            )
        return CoverageEnvelope(
            state=state,
            verdict=verdict,
            reason=reason,
            dirty_scope_ids=tuple(dirty_scope_ids),
            omitted_count=omitted_count,
            overflow_count=overflow_count,
            full_rescan_required=full_rescan_required,
        )

    def coverage_for_lock_failure(
        self,
        acq: LockAcquisition,
        *,
        scope_keys: Sequence[ScopeKey] = (),
        missing_reason: ReasonRef | None = None,
        unavailable_reason: ReasonRef | None = None,
    ) -> CoverageEnvelope | None:
        """Map an unacquired ``LockAcquisition`` (including ``acq.is_missing``) to ``UNVERIFIED``."""
        if acq.acquired:
            return None
        reason = (
            (missing_reason or ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref())
            if acq.is_missing
            else (unavailable_reason or ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref())
        )
        return self.unverified_coverage(reason, dirty_scope_ids=scope_keys)

    # ------------------------------------------------------------------
    # Lazy read-only collaborator builders (zero dir/lock creation)
    # ------------------------------------------------------------------

    def _resolve_shared_root(self, shared_root: Path | None) -> Path:
        root = shared_root if shared_root is not None else self._shared_root
        if root is None:
            raise ValidationError("missing_shared_root", "shared_root is required for shared project queries.")
        if not isinstance(root, Path):
            raise ValidationError("invalid_shared_root", "shared_root must be a Path.")
        return root

    def _resolve_runtime_root(self, runtime_root: Path | None) -> Path:
        root = runtime_root if runtime_root is not None else self._runtime_root
        if root is None:
            raise ValidationError("missing_runtime_root", "runtime_root is required for local machine queries.")
        if not isinstance(root, Path):
            raise ValidationError("invalid_runtime_root", "runtime_root must be a Path.")
        return root

    def project_layout(self, shared_root: Path | None = None) -> ProjectLayout:
        """Return a lexical ``ProjectLayout`` without touching disk."""
        return ProjectLayout(self._resolve_shared_root(shared_root))

    def project_reader(self, shared_root: Path | None = None) -> ProjectTruthReader:
        """Construct a zero-write ``ProjectTruthReader`` sharing this facade's store and locks."""
        layout = self.project_layout(shared_root)
        lock_mgr = ProjectLockManager(layout, hierarchy=self._locks)
        return ProjectTruthReader(layout, storage=self._store, locks=lock_mgr)

    def cli_query_budget(self, policy: WorkBudgetPolicy | None = None) -> WorkBudget:
        """Construct a fresh bounded ``WorkBudget`` for ordinary CLI read queries."""
        active = DEFAULT_CLI_QUERY_BUDGET_POLICY if policy is None else policy
        return WorkBudget(active, clock_ns=time.monotonic_ns)

    def observation_query_store(self, shared_root: Path | None = None) -> ObservationQueryStore:
        """Construct a zero-write ``ObservationQueryStore`` over all 16 observation shards."""
        layout = self.project_layout(shared_root)
        lock_mgr = ProjectLockManager(layout, hierarchy=self._locks)
        reader = ProjectTruthReader(layout, storage=self._store, locks=lock_mgr)
        obs_index = ObservationIndex(layout, storage=self._store, locks=lock_mgr, reader=reader)
        return ObservationQueryStore(obs_index, reader=reader, storage=self._store, locks=lock_mgr)

    def queue_engine(self, shared_root: Path | None = None) -> QueueEngine:
        """Construct a zero-write ``QueueEngine`` wired with observation query support."""
        layout = self.project_layout(shared_root)
        lock_mgr = ProjectLockManager(layout, hierarchy=self._locks)
        reader = ProjectTruthReader(layout, storage=self._store, locks=lock_mgr)
        obs_index = ObservationIndex(layout, storage=self._store, locks=lock_mgr, reader=reader)
        obs_store = ObservationQueryStore(obs_index, reader=reader, storage=self._store, locks=lock_mgr)
        ready_index = ReadyIndex(layout, storage=self._store, locks=lock_mgr, reader=reader)
        return QueueEngine(
            ready_index,
            obs_query_store=obs_store,
            reader=reader,
            storage=self._store,
            locks=lock_mgr,
        )

    def telemetry_reader(self, runtime_root: Path | None = None) -> Any:
        """Lazily load ``agent.telemetry.TelemetryReader`` without touching runtime agent modules."""
        from ...agent.telemetry import TelemetryReader

        return TelemetryReader(self._resolve_runtime_root(runtime_root))

    def machine_paths(
        self,
        runtime_root: Path | None = None,
        *,
        allow_volatile_for_test: bool = False,
    ) -> MachinePaths:
        """Resolve and qualify ``MachinePaths`` without creating directories or files."""
        return MachinePaths.resolve(
            self._resolve_runtime_root(runtime_root),
            allow_volatile_for_test=allow_volatile_for_test,
        )

    def capacity_observe_readonly(
        self,
        runtime_root: Path | None = None,
        *,
        allow_volatile_for_test: bool = False,
    ) -> tuple[OccupancySnapshot, PreemptibleLeaseObservation]:
        """Read occupancy and preemptible-lease observations with zero writes and zero locks."""
        paths = self.machine_paths(runtime_root, allow_volatile_for_test=allow_volatile_for_test)
        ledger = CapacityLedger(paths)
        return ledger.observe_readonly(), ledger.observe_preemptible_lease_readonly()

    def oneshot_port(
        self,
        runtime_root: Path | None = None,
        *,
        runtime_id: RuntimeId,
        worker_module: str | None = None,
    ) -> Any:
        """Return an isolated ``OneShotIsolatedPort`` for ``--timeout`` shared read-only queries."""
        root = self._resolve_runtime_root(runtime_root)
        if type(runtime_id) is not RuntimeId:
            raise ValidationError("invalid_runtime_id", "runtime_id must be a RuntimeId.")
        if self._oneshot_port_factory is not None:
            return self._oneshot_port_factory(root, runtime_id)
        from ...isolation import OneShotIsolatedPort

        return OneShotIsolatedPort(root, runtime_id=runtime_id, worker_module=worker_module)


__all__ = ("DEFAULT_CLI_QUERY_BUDGET_POLICY", "QueryFacade")
