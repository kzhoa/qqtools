"""Pure, zero-I/O, work-conserving weighted fair arbiter for ``qexp.isolation``.

Schedules bindings across ``authority, primary, authority, background`` with bounded urgent
authority batching, bounded critical-chain continuation credit, anti-starvation snapshot
boost spacing, ``PublishProgress`` cold-continuation yielding, rotating 65+ binding cursors,
per-binding ``<= 1`` in-flight cap, and failure backoff preservation on ``envelope == "unknown"``.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Final

from ..kernel import Epoch, Revision
from .contracts import BindingKey, OperationKind, ServiceClass

_ROTATION_SCHEDULE: Final[tuple[ServiceClass, ...]] = ("authority", "primary", "authority", "background")
_SERVICE_CLASSES: Final[tuple[ServiceClass, ...]] = ("authority", "primary", "background")
_VALID_SERVICE_CLASSES: Final[frozenset[ServiceClass]] = frozenset(_SERVICE_CLASSES)

MAX_URGENT_AUTHORITY_BATCH: Final[int] = 3
MAX_CRITICAL_CHAIN_CREDIT: Final[int] = 3
MAX_PROGRESS_COLD_CREDIT: Final[int] = 2

BACKOFF_BASE_SECONDS: Final[float] = 0.5
BACKOFF_FACTOR: Final[float] = 2.0
BACKOFF_CAP_SECONDS: Final[float] = 60.0
_MAX_BACKOFF_EXPONENT: Final[int] = 64


def _require_finite_mono(value: float, name: str) -> float:
    if type(value) is bool or type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result!r}.")
    return result


def _validate_backoff_scope(backoff_scope: str | None) -> str | None:
    if backoff_scope is None:
        return None
    if type(backoff_scope) is not str or not backoff_scope:
        raise ValueError(f"backoff_scope must be a non-empty str or None, got {backoff_scope!r}.")
    return backoff_scope


def _validate_cap_seconds(cap_seconds: float | None) -> float:
    if cap_seconds is None:
        return BACKOFF_CAP_SECONDS
    cap = _require_finite_mono(cap_seconds, "cap_seconds")
    if cap <= 0.0 or cap > BACKOFF_CAP_SECONDS:
        raise ValueError(f"cap_seconds must be in (0, {BACKOFF_CAP_SECONDS}], got {cap!r}.")
    return cap


@dataclass(frozen=True, slots=True)
class WorkIntent:
    """Pure scheduling intent submitted to ``ProjectArbiter.select()``."""

    binding_key: BindingKey
    service_class: ServiceClass
    operation_kind: OperationKind
    work_family: str
    work_key: tuple[str, ...]
    deadline_mono: float | None = None
    backoff_scope: str | None = None

    def __post_init__(self) -> None:
        if type(self.binding_key) is not BindingKey:
            raise ValueError(f"WorkIntent.binding_key must be BindingKey, got {type(self.binding_key).__name__}.")
        if self.service_class not in _VALID_SERVICE_CLASSES:
            raise ValueError(
                f"WorkIntent.service_class must be one of {_SERVICE_CLASSES!r}, got {self.service_class!r}."
            )
        if type(self.operation_kind) is not OperationKind:
            raise ValueError(
                f"WorkIntent.operation_kind must be OperationKind, got {type(self.operation_kind).__name__}."
            )
        if type(self.work_family) is not str:
            raise ValueError(f"WorkIntent.work_family must be str, got {type(self.work_family).__name__}.")
        if type(self.work_key) is not tuple:
            raise ValueError(f"WorkIntent.work_key must be tuple, got {type(self.work_key).__name__}.")
        if self.deadline_mono is not None:
            _require_finite_mono(self.deadline_mono, "WorkIntent.deadline_mono")
        _validate_backoff_scope(self.backoff_scope)


def _is_urgent_authority(intent: WorkIntent, now_mono: float) -> bool:
    return intent.service_class == "authority" and intent.deadline_mono is not None and intent.deadline_mono <= now_mono


def _is_overdue_snapshot_boost(intent: WorkIntent, now_mono: float) -> bool:
    return (
        intent.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT
        and intent.deadline_mono is not None
        and intent.deadline_mono <= now_mono
    )


def _reconcile_cursor(
    cursor: BindingKey | None,
    old_order: list[BindingKey],
    old_index: dict[BindingKey, int],
    new_order: OrderedDict[BindingKey, None],
) -> BindingKey | None:
    if not new_order:
        return None
    if cursor is None:
        return next(iter(new_order))
    if cursor in new_order:
        return cursor
    start = old_index.get(cursor, -1)
    for key in old_order[start + 1 :]:
        if key in new_order:
            return key
    return next(iter(new_order))


def _next_schedule_slot(rotation_idx: int, service_class: ServiceClass) -> int:
    schedule_len = len(_ROTATION_SCHEDULE)
    for offset in range(schedule_len):
        slot_idx = (rotation_idx + offset) % schedule_len
        if _ROTATION_SCHEDULE[slot_idx] == service_class:
            return (slot_idx + 1) % schedule_len
    return (rotation_idx + 1) % schedule_len


@dataclass(slots=True)
class _DispatchState:
    rotation_idx: int
    urgent_auth_streak: int
    last_work_key: tuple[str, ...] | None
    work_key_streak: int
    ordinary_since_snapshot_boost: int
    bg_progress_streak: int
    progress_streak_by_binding: dict[BindingKey, int]
    class_cursors: dict[ServiceClass, BindingKey | None]
    snapshot_boost_cursor: BindingKey | None

    def clone(self) -> _DispatchState:
        return _DispatchState(
            rotation_idx=self.rotation_idx,
            urgent_auth_streak=self.urgent_auth_streak,
            last_work_key=self.last_work_key,
            work_key_streak=self.work_key_streak,
            ordinary_since_snapshot_boost=self.ordinary_since_snapshot_boost,
            bg_progress_streak=self.bg_progress_streak,
            progress_streak_by_binding=dict(self.progress_streak_by_binding),
            class_cursors=dict(self.class_cursors),
            snapshot_boost_cursor=self.snapshot_boost_cursor,
        )


class ProjectArbiter:
    """Pure in-memory work-conserving weighted fair arbiter across project bindings."""

    def __init__(self) -> None:
        self._bindings: OrderedDict[BindingKey, None] = OrderedDict()
        self._binding_order: tuple[BindingKey, ...] = ()
        self._binding_positions: dict[BindingKey, int] = {}
        self._bindings_reconciled: bool = False
        self._discovery_cursors: dict[ServiceClass, BindingKey | None] = {cls: None for cls in _SERVICE_CLASSES}
        self._state = _DispatchState(
            rotation_idx=0,
            urgent_auth_streak=0,
            last_work_key=None,
            work_key_streak=0,
            ordinary_since_snapshot_boost=1,
            bg_progress_streak=0,
            progress_streak_by_binding={},
            class_cursors={cls: None for cls in _SERVICE_CLASSES},
            snapshot_boost_cursor=None,
        )
        self._backoffs: dict[tuple[BindingKey, OperationKind, str | None], tuple[int, float]] = {}
        self._last_pruned_registry_revision: Revision | None = None
        self._last_pruned_executor_epoch: Epoch | None = None

    def reconcile_bindings(self, bindings: Sequence[BindingKey]) -> None:
        """Preserve existing binding order and cursors, append new bindings, and prune removed ones."""
        desired: OrderedDict[BindingKey, None] = OrderedDict()
        for binding in bindings:
            if type(binding) is not BindingKey:
                raise ValueError(f"Expected BindingKey, got {type(binding).__name__}.")
            desired[binding] = None

        old_order = list(self._bindings.keys())
        old_index = dict(self._binding_positions)

        new_order: OrderedDict[BindingKey, None] = OrderedDict()
        for key in old_order:
            if key in desired:
                new_order[key] = None
        for key in desired:
            if key not in new_order:
                new_order[key] = None

        self._bindings = new_order
        self._binding_order = tuple(new_order.keys())
        self._binding_positions = {key: idx for idx, key in enumerate(self._binding_order)}
        self._bindings_reconciled = True

        for cursor_map in (self._state.class_cursors, self._discovery_cursors):
            for cls in _SERVICE_CLASSES:
                cursor_map[cls] = _reconcile_cursor(cursor_map[cls], old_order, old_index, new_order)
        self._state.snapshot_boost_cursor = _reconcile_cursor(
            self._state.snapshot_boost_cursor,
            old_order,
            old_index,
            new_order,
        )

    def discovery_window(self, service_class: ServiceClass, *, limit: int = 64) -> tuple[BindingKey, ...]:
        """Return a rotating fair window of up to ``limit`` bindings for ``service_class``."""
        if service_class not in _VALID_SERVICE_CLASSES:
            raise ValueError(f"Unknown service_class: {service_class!r}.")
        if type(limit) is not int or limit < 0:
            raise ValueError(f"limit must be a nonnegative strict int, got {limit!r}.")
        total = len(self._binding_order)
        if total == 0 or limit == 0:
            return ()

        cursor = self._discovery_cursors[service_class]
        start_pos = 0 if cursor is None else self._binding_positions.get(cursor, 0)
        count = min(limit, total)
        window = tuple(self._binding_order[(start_pos + offset) % total] for offset in range(count))
        self._discovery_cursors[service_class] = self._binding_order[(start_pos + count) % total]
        return window

    def select(
        self,
        intents: Sequence[WorkIntent],
        *,
        in_flight: Collection[BindingKey],
        free_slots: int,
        now_mono: float,
    ) -> tuple[WorkIntent, ...]:
        """Select up to ``free_slots`` intents without mutating arbiter dispatch state."""
        if type(free_slots) is not int:
            raise ValueError(f"free_slots must be a strict int, got {type(free_slots).__name__}.")
        now = _require_finite_mono(now_mono, "now_mono")
        if free_slots <= 0 or not intents:
            return ()

        blocked: set[BindingKey] = set(in_flight)
        chosen: list[WorkIntent] = []
        sim = self._state.clone()

        while len(chosen) < free_slots:
            eligible: list[tuple[int, WorkIntent]] = []
            for idx, intent in enumerate(intents):
                if intent.binding_key in blocked:
                    continue
                if self._is_backed_off(intent.binding_key, intent.operation_kind, now, intent.backoff_scope):
                    continue
                eligible.append((idx, intent))
            if not eligible:
                break

            pick = self._pick_one(eligible, sim, now_mono=now)
            if pick is None:
                break
            chosen_intent, is_boost = pick
            chosen.append(chosen_intent)
            blocked.add(chosen_intent.binding_key)
            self._apply_dispatch(sim, chosen_intent, now_mono=now, is_boost=is_boost)

        return tuple(chosen)

    def confirm_dispatched(self, intent: WorkIntent, *, now_mono: float) -> None:
        """Advance cursors, rotation index, streak counters, and boost spacing after dispatch."""
        if type(intent) is not WorkIntent:
            raise ValueError(f"Expected WorkIntent, got {type(intent).__name__}.")
        now = _require_finite_mono(now_mono, "now_mono")
        is_boost = (
            _is_overdue_snapshot_boost(intent, now)
            and self._state.ordinary_since_snapshot_boost >= 1
            and self._state.urgent_auth_streak < MAX_URGENT_AUTHORITY_BATCH
        )
        self._apply_dispatch(self._state, intent, now_mono=now, is_boost=is_boost)

    def record_failure(
        self,
        binding_key: BindingKey,
        operation_kind: OperationKind,
        *,
        now_mono: float,
        backoff_scope: str | None = None,
        cap_seconds: float | None = None,
    ) -> float:
        """Record a failure and apply capped exponential backoff (0.5s * 2^n, default cap 60s)."""
        if type(binding_key) is not BindingKey:
            raise ValueError(f"Expected BindingKey, got {type(binding_key).__name__}.")
        if type(operation_kind) is not OperationKind:
            raise ValueError(f"Expected OperationKind, got {type(operation_kind).__name__}.")
        scope = _validate_backoff_scope(backoff_scope)
        effective_cap = _validate_cap_seconds(cap_seconds)
        now = _require_finite_mono(now_mono, "now_mono")
        key = (binding_key, operation_kind, scope)
        prior_failures, _ = self._backoffs.get(key, (0, 0.0))
        failures = prior_failures + 1
        exponent = min(failures - 1, _MAX_BACKOFF_EXPONENT)
        delay = min(effective_cap, BACKOFF_BASE_SECONDS * (BACKOFF_FACTOR**exponent))
        retry_after = now + delay
        self._backoffs[key] = (failures, retry_after)
        return retry_after

    def record_success(
        self,
        binding_key: BindingKey,
        operation_kind: OperationKind,
        *,
        backoff_scope: str | None = None,
    ) -> None:
        """Clear backoff state for ``(binding_key, operation_kind, backoff_scope)`` after success."""
        if type(binding_key) is not BindingKey:
            raise ValueError(f"Expected BindingKey, got {type(binding_key).__name__}.")
        if type(operation_kind) is not OperationKind:
            raise ValueError(f"Expected OperationKind, got {type(operation_kind).__name__}.")
        scope = _validate_backoff_scope(backoff_scope)
        self._backoffs.pop((binding_key, operation_kind, scope), None)

    def prune_backoffs(
        self,
        *,
        registry_revision: Revision,
        executor_epoch: Epoch,
        envelope: str,
    ) -> None:
        """Prune backoffs for removed bindings only when pool health is known (never on ``"unknown"``)."""
        if type(registry_revision) is not Revision:
            raise ValueError(f"Expected Revision, got {type(registry_revision).__name__}.")
        if type(executor_epoch) is not Epoch:
            raise ValueError(f"Expected Epoch, got {type(executor_epoch).__name__}.")
        if type(envelope) is not str:
            raise ValueError(f"Expected str envelope, got {type(envelope).__name__}.")
        if envelope == "unknown":
            return

        if self._bindings_reconciled:
            stale_keys = [key for key in self._backoffs if key[0] not in self._bindings]
            for key in stale_keys:
                del self._backoffs[key]

        self._last_pruned_registry_revision = registry_revision
        self._last_pruned_executor_epoch = executor_epoch

    def _is_backed_off(
        self,
        binding_key: BindingKey,
        operation_kind: OperationKind,
        now_mono: float,
        backoff_scope: str | None = None,
    ) -> bool:
        entry = self._backoffs.get((binding_key, operation_kind, backoff_scope))
        if entry is None:
            return False
        _, retry_after = entry
        return now_mono < retry_after

    def _next_binding_after(self, binding_key: BindingKey) -> BindingKey | None:
        pos = self._binding_positions.get(binding_key)
        if pos is None or not self._binding_order:
            return None
        return self._binding_order[(pos + 1) % len(self._binding_order)]

    def _ring_distance(
        self,
        binding_key: BindingKey,
        start_key: BindingKey | None,
        fallback_idx: int,
    ) -> tuple[int, int]:
        pos = self._binding_positions.get(binding_key)
        if pos is None:
            return (1, fallback_idx)
        start_pos = 0 if start_key is None else self._binding_positions.get(start_key, 0)
        return (0, (pos - start_pos) % len(self._binding_order))

    def _pick_one(
        self,
        eligible: list[tuple[int, WorkIntent]],
        sim: _DispatchState,
        *,
        now_mono: float,
    ) -> tuple[WorkIntent, bool] | None:
        urgent_auth = [item for item in eligible if _is_urgent_authority(item[1], now_mono)]
        non_auth = [item for item in eligible if item[1].service_class != "authority"]
        must_yield_urgent = bool(urgent_auth and sim.urgent_auth_streak >= MAX_URGENT_AUTHORITY_BATCH and non_auth)

        if not must_yield_urgent and sim.ordinary_since_snapshot_boost >= 1:
            snapshot_boosts = [item for item in eligible if _is_overdue_snapshot_boost(item[1], now_mono)]
            if snapshot_boosts:
                return self._pick_best_snapshot_boost(snapshot_boosts, sim), True

        if urgent_auth and not must_yield_urgent:
            return self._pick_best_urgent_authority(urgent_auth, sim), False

        skip_authority = must_yield_urgent
        if sim.ordinary_since_snapshot_boost == 0 or must_yield_urgent:
            non_boost = self._pick_from_schedule(
                eligible,
                sim,
                now_mono=now_mono,
                skip_authority=skip_authority,
                avoid_overdue_snapshot=True,
            )
            if non_boost is not None:
                return non_boost, False

        fallback = self._pick_from_schedule(
            eligible,
            sim,
            now_mono=now_mono,
            skip_authority=skip_authority,
            avoid_overdue_snapshot=False,
        )
        if fallback is not None:
            return fallback, False
        return None

    def _pick_best_urgent_authority(
        self,
        candidates: list[tuple[int, WorkIntent]],
        sim: _DispatchState,
    ) -> WorkIntent:
        cursor = sim.class_cursors["authority"]

        def sort_key(item: tuple[int, WorkIntent]) -> tuple[int, int, float, tuple[int, int], int]:
            idx, intent = item
            same_key = bool(intent.work_key) and intent.work_key == sim.last_work_key
            must_yield_chain = same_key and sim.work_key_streak >= MAX_CRITICAL_CHAIN_CREDIT
            continue_chain = same_key and 0 < sim.work_key_streak < MAX_CRITICAL_CHAIN_CREDIT
            deadline = intent.deadline_mono if intent.deadline_mono is not None else math.inf
            return (
                1 if must_yield_chain else 0,
                0 if continue_chain else 1,
                deadline,
                self._ring_distance(intent.binding_key, cursor, idx),
                idx,
            )

        return min(candidates, key=sort_key)[1]

    def _pick_best_snapshot_boost(
        self,
        candidates: list[tuple[int, WorkIntent]],
        sim: _DispatchState,
    ) -> WorkIntent:
        cursor = sim.snapshot_boost_cursor

        def sort_key(item: tuple[int, WorkIntent]) -> tuple[float, tuple[int, int], int]:
            idx, intent = item
            deadline = intent.deadline_mono if intent.deadline_mono is not None else math.inf
            return (deadline, self._ring_distance(intent.binding_key, cursor, idx), idx)

        return min(candidates, key=sort_key)[1]

    def _pick_from_schedule(
        self,
        eligible: list[tuple[int, WorkIntent]],
        sim: _DispatchState,
        *,
        now_mono: float,
        skip_authority: bool,
        avoid_overdue_snapshot: bool,
    ) -> WorkIntent | None:
        schedule_len = len(_ROTATION_SCHEDULE)
        for offset in range(schedule_len):
            slot_idx = (sim.rotation_idx + offset) % schedule_len
            svc = _ROTATION_SCHEDULE[slot_idx]
            if skip_authority and svc == "authority":
                continue
            candidates = [
                item
                for item in eligible
                if item[1].service_class == svc
                and (not avoid_overdue_snapshot or not _is_overdue_snapshot_boost(item[1], now_mono))
            ]
            if not candidates:
                continue
            return self._pick_best_in_class(svc, candidates, sim)
        return None

    def _pick_best_in_class(
        self,
        service_class: ServiceClass,
        candidates: list[tuple[int, WorkIntent]],
        sim: _DispatchState,
    ) -> WorkIntent:
        cursor = sim.class_cursors[service_class]

        def sort_key(item: tuple[int, WorkIntent]) -> tuple[int, int, int, int, tuple[int, int], int]:
            idx, intent = item
            same_key = bool(intent.work_key) and intent.work_key == sim.last_work_key
            must_yield_chain = same_key and sim.work_key_streak >= MAX_CRITICAL_CHAIN_CREDIT
            continue_chain = same_key and 0 < sim.work_key_streak < MAX_CRITICAL_CHAIN_CREDIT

            prog_capped = False
            prog_continue = False
            if service_class == "background" and intent.operation_kind is OperationKind.PUBLISH_PROGRESS:
                binding_streak = sim.progress_streak_by_binding.get(intent.binding_key, 0)
                if sim.bg_progress_streak >= MAX_PROGRESS_COLD_CREDIT or binding_streak >= MAX_PROGRESS_COLD_CREDIT:
                    prog_capped = True
                elif 0 < sim.bg_progress_streak < MAX_PROGRESS_COLD_CREDIT:
                    prog_continue = True

            return (
                1 if prog_capped else 0,
                1 if must_yield_chain else 0,
                0 if prog_continue else 1,
                0 if continue_chain else 1,
                self._ring_distance(intent.binding_key, cursor, idx),
                idx,
            )

        return min(candidates, key=sort_key)[1]

    def _apply_dispatch(
        self,
        state: _DispatchState,
        intent: WorkIntent,
        *,
        now_mono: float,
        is_boost: bool,
    ) -> None:
        next_cursor = self._next_binding_after(intent.binding_key)
        if next_cursor is not None:
            if is_boost:
                state.snapshot_boost_cursor = next_cursor
            else:
                state.class_cursors[intent.service_class] = next_cursor

        if is_boost:
            state.ordinary_since_snapshot_boost = 0
        elif _is_urgent_authority(intent, now_mono):
            state.urgent_auth_streak = min(MAX_URGENT_AUTHORITY_BATCH, state.urgent_auth_streak + 1)
        else:
            state.ordinary_since_snapshot_boost = min(1, state.ordinary_since_snapshot_boost + 1)
            state.urgent_auth_streak = 0
            state.rotation_idx = _next_schedule_slot(state.rotation_idx, intent.service_class)

        if intent.work_key and intent.work_key == state.last_work_key:
            state.work_key_streak += 1
        elif intent.work_key:
            state.last_work_key = intent.work_key
            state.work_key_streak = 1
        else:
            state.last_work_key = None
            state.work_key_streak = 0

        if intent.operation_kind is OperationKind.PUBLISH_PROGRESS:
            state.bg_progress_streak += 1
            state.progress_streak_by_binding[intent.binding_key] = (
                state.progress_streak_by_binding.get(intent.binding_key, 0) + 1
            )
        elif intent.service_class == "background" and not is_boost:
            state.bg_progress_streak = 0
            state.progress_streak_by_binding.clear()


__all__ = (
    "BACKOFF_BASE_SECONDS",
    "BACKOFF_CAP_SECONDS",
    "BACKOFF_FACTOR",
    "MAX_CRITICAL_CHAIN_CREDIT",
    "MAX_PROGRESS_COLD_CREDIT",
    "MAX_URGENT_AUTHORITY_BATCH",
    "ProjectArbiter",
    "WorkIntent",
)
