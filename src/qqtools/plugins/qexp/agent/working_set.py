"""Single-writer working set, 4-lane quiescence proofs, and exit/training signals.

Zero locks, zero filesystem I/O, zero ``subprocess``/``multiprocessing``.
``QuiescenceProof`` is owned exclusively by ``qexp.agent`` (never in ``kernel/``).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Literal

from .. import kernel as _k
from ..execution import ExecutionQuiescenceSummary
from ..isolation import BindingKey
from ..machine import HandoffFenceSnapshot, PreemptibleLeaseObservation, ProjectBinding
from .state import BindingRuntimeState, LaneQuiescence, LaneQuiescenceState, MachineTimer, QuiescenceLane, ReactorState

DORMANT_COLD_PROBES_PER_CYCLE: Final[int] = 4
DAEMON_COLD_RESCAN_SECONDS: Final[float] = 5.0
ON_DEMAND_COLD_RESCAN_SECONDS: Final[float] = 60.0
ALL_QUIESCENCE_LANES: Final[tuple[QuiescenceLane, ...]] = (
    QuiescenceLane.SCHEDULER,
    QuiescenceLane.AUTHORITY,
    QuiescenceLane.OBLIGATIONS,
    QuiescenceLane.PUBLICATION,
)
_LANE_SET: Final[frozenset[QuiescenceLane]] = frozenset(ALL_QUIESCENCE_LANES)
_LANE_STATES: Final[frozenset[str]] = frozenset({"quiescent", "active", "unknown"})
_COLD_MODES: Final[frozenset[str]] = frozenset({"daemon", "on_demand"})
_SIGNAL_STATES: Final[frozenset[str]] = frozenset({"busy", "idle", "unknown"})
_EXEC_FIELDS: Final[tuple[tuple[str, str], ...]] = (
    ("total_records", "responsibility_records_present"),
    ("hot_count", "hot_responsibilities_present"),
    ("exit_awaiting_shared_count", "exit_awaiting_shared_present"),
    ("shared_settled_count", "shared_settled_present"),
    ("cleanup_receipt_issued_count", "cleanup_receipt_issued_present"),
    ("launch_unverifiable_count", "launch_unverifiable_present"),
    ("pending_handoff_count", "execution_pending_handoff_present"),
)
_EXIT_FLAGS: Final[tuple[str, ...]] = (
    "cold_census_complete no_pending_local_cleanups no_handoff_in_flight no_in_flight_local_commits "
    "no_unfinished_port_work no_active_preemptible_lease all_enabled_bindings_quiescent "
    "no_pending_wake_or_registry_drift"
).split()
ColdProbeMode = Literal["daemon", "on_demand"]
TrainingSignalState = Literal["busy", "idle", "unknown"]
_Timers = Sequence[MachineTimer] | Mapping[str, MachineTimer]


def _req(value: object, expected: type[Any], name: str, *, opt: bool = False) -> Any:
    if opt and value is None:
        return None
    if type(value) is not expected:
        raise _k.ValidationError(f"invalid_{name}", f"{name} must be {expected.__name__}, got {type(value).__name__}.")
    return value


def _req_mono(value: object, name: str) -> float:
    return _k.require_finite_float(value, name, min_value=0.0)


def _req_bool(val: object, name: str) -> None:
    _k.require_strict_bool(val, name)


def _req_all_bools(values: tuple[object, ...], name: str) -> None:
    if any(type(v) is not bool for v in values):
        raise _k.ValidationError(f"invalid_{name}", f"{name} flags must be strict bool.")


def _reasons(*pairs: tuple[bool, str]) -> list[str]:
    return [r for cond, r in pairs if cond]


def _req_str_tuple(value: object, name: str) -> None:
    if type(value) is not tuple or any(type(i) is not str or not i for i in value):
        raise _k.ValidationError(f"invalid_{name}", f"{name} must be a tuple of non-empty str.")


def _check_exec(s: ExecutionQuiescenceSummary | None) -> list[str]:
    if s is None:
        return ["execution_quiescence_missing"]
    _req(s, ExecutionQuiescenceSummary, "execution_quiescence")
    out = _reasons((not s.quiescent, "execution_not_quiescent"))
    out += [r for a, r in _EXEC_FIELDS if getattr(s, a) > 0]
    out += [f"responsibility_state:{k}" for k, n in sorted(s.state_counts.items()) if n > 0]
    return out


def _check_lease(obs: PreemptibleLeaseObservation | None) -> list[str]:
    if obs is None:
        return []
    _req(obs, PreemptibleLeaseObservation, "preemptible_lease")
    if not obs.valid:
        return ["preemptible_lease_invalid"]
    if not obs.present:
        return _reasons(
            (obs.slot is not None, "preemptible_lease_unexpected_slot"),
            (obs.reason is not None, "preemptible_lease_uncertain"),
            (obs.matches_bound_generation is False, "preemptible_lease_foreign_generation"),
        )
    if obs.slot is None:
        return ["preemptible_lease_missing_slot"]
    out = _reasons(
        (obs.reason is not None, "preemptible_lease_uncertain"),
        (obs.matches_bound_generation is not True, "preemptible_lease_generation_unverified"),
    )
    return out + ([f"preemptible_lease_active:{obs.slot.lease.phase}"] if obs.slot.lease is not None else [])


def _check_lanes(raw: object) -> Mapping[QuiescenceLane, LaneQuiescence]:
    if not isinstance(raw, Mapping):
        raise _k.ValidationError("invalid_lane_states", "lane_states must be a Mapping.")
    copied: dict[QuiescenceLane, LaneQuiescence] = {}
    for lane, st in raw.items():
        if not isinstance(lane, QuiescenceLane):
            raise _k.ValidationError("invalid_quiescence_lane", f"Invalid lane key: {lane!r}.")
        copied[lane] = _req(st, LaneQuiescence, f"lane_states[{lane.value}]")
    if frozenset(copied) != _LANE_SET:
        raise _k.ValidationError(
            "incomplete_quiescence_lanes",
            f"Missing quiescence lanes: {sorted(x.value for x in _LANE_SET - frozenset(copied))}.",
        )
    if bad := [ln.value for ln, st in sorted(copied.items(), key=lambda p: p[0].value) if st.state != "quiescent"]:
        raise _k.ValidationError("non_quiescent_lanes", f"Non-quiescent lanes: {bad}.")
    return MappingProxyType(copied)


@dataclass(frozen=True, slots=True)
class QuiescenceProof:
    """Exclusive 4-lane binding quiescence proof (never placed in ``kernel/``)."""

    runtime_id: _k.RuntimeId
    project_id: _k.ProjectId
    binding_gen: _k.Incarnation
    registry_revision: _k.Revision
    local_wake_turn: int
    scope_vector_digest: _k.Digest
    lane_states: Mapping[QuiescenceLane, LaneQuiescence]
    outbox_more: bool
    idle_blocking: bool
    verified_at_mono: float

    def __post_init__(self) -> None:
        _req(self.runtime_id, _k.RuntimeId, "runtime_id")
        _req(self.project_id, _k.ProjectId, "project_id")
        _req(self.binding_gen, _k.Incarnation, "binding_gen")
        _req(self.registry_revision, _k.Revision, "registry_revision")
        _req(self.scope_vector_digest, _k.Digest, "scope_vector_digest")
        _k.require_strict_int(self.local_wake_turn, "local_wake_turn", min_value=0)
        _req_bool(self.outbox_more, "outbox_more")
        _req_bool(self.idle_blocking, "idle_blocking")
        if self.outbox_more or self.idle_blocking:
            raise _k.ValidationError(
                "quiescence_outbox_more" if self.outbox_more else "quiescence_idle_blocking",
                "Requires outbox_more=False and idle_blocking=False.",
            )
        object.__setattr__(self, "lane_states", _check_lanes(self.lane_states))
        object.__setattr__(self, "verified_at_mono", _req_mono(self.verified_at_mono, "verified_at_mono"))

    @property
    def binding_key(self) -> BindingKey:
        return BindingKey(self.runtime_id, self.project_id, self.binding_gen)

    @property
    def is_quiescent(self) -> bool:
        return True

    def matches(
        self,
        *,
        binding_key: BindingKey,
        registry_revision: _k.Revision,
        local_wake_turn: int,
        scope_vector_digest: _k.Digest,
    ) -> bool:
        return (self.binding_key, self.registry_revision, self.local_wake_turn, self.scope_vector_digest) == (
            binding_key,
            registry_revision,
            local_wake_turn,
            scope_vector_digest,
        )


@dataclass(frozen=True, slots=True)
class IdleExitProof:
    """Full 8-condition ``on_demand`` idle exit proof for ``daemon.try_commit_idle_exit``."""

    cold_census_complete: bool
    no_pending_local_cleanups: bool
    no_handoff_in_flight: bool
    no_in_flight_local_commits: bool
    no_unfinished_port_work: bool
    no_active_preemptible_lease: bool
    all_enabled_bindings_quiescent: bool
    no_pending_wake_or_registry_drift: bool
    can_exit: bool
    blocking_reasons: tuple[str, ...] = ()
    registry_revision: _k.Revision | None = None
    local_wake_turn: int = 0
    instance_id: _k.InstanceId | None = None
    executor_epoch: _k.Epoch | None = None
    proven_at_mono: float = 0.0

    def __post_init__(self) -> None:
        for nm in (*_EXIT_FLAGS, "can_exit"):
            _req_bool(getattr(self, nm), nm)
        _req_str_tuple(self.blocking_reasons, "blocking_reasons")
        _req(self.registry_revision, _k.Revision, "registry_revision", opt=True)
        _req(self.instance_id, _k.InstanceId, "instance_id", opt=True)
        _req(self.executor_epoch, _k.Epoch, "executor_epoch", opt=True)
        _k.require_strict_int(self.local_wake_turn, "local_wake_turn", min_value=0)
        object.__setattr__(self, "proven_at_mono", _req_mono(self.proven_at_mono, "proven_at_mono"))
        if self.can_exit != (all(getattr(self, n) for n in _EXIT_FLAGS) and not self.blocking_reasons):
            raise _k.ValidationError(
                "inconsistent_idle_exit_proof", f"can_exit={self.can_exit} disagrees with {self.blocking_reasons!r}."
            )

    def matches_lifecycle(
        self,
        *,
        instance_id: _k.InstanceId | None = None,
        registry_revision: _k.Revision,
        local_wake_turn: int,
        executor_epoch: _k.Epoch | None = None,
    ) -> bool:
        return (
            self.registry_revision == registry_revision
            and self.local_wake_turn == local_wake_turn
            and instance_id in (None, self.instance_id)
            and executor_epoch in (None, self.executor_epoch)
        )


@dataclass(frozen=True, slots=True)
class TrainingSignal:
    """Training-only signal strictly excluding maintenance, snapshot timeout, and Gather blocks."""

    state: TrainingSignalState
    reasons: tuple[str, ...] = ()
    observed_at_mono: float = 0.0

    def __post_init__(self) -> None:
        if type(self.state) is not str or self.state not in _SIGNAL_STATES:
            raise _k.ValidationError("invalid_training_signal", f"Invalid state: {self.state!r}.")
        _req_str_tuple(self.reasons, "reasons")
        object.__setattr__(self, "observed_at_mono", _req_mono(self.observed_at_mono, "observed_at_mono"))

    @property
    def is_busy(self) -> bool:
        return self.state == "busy"

    @property
    def is_idle(self) -> bool:
        return self.state == "idle"

    @property
    def is_unknown(self) -> bool:
        return self.state == "unknown"


class WorkingSetManager:
    """Pure single-writer working-set state machine (zero locks, zero I/O)."""

    def __init__(
        self,
        *,
        registry_revision: _k.Revision | None = None,
        local_wake_turn: int = 0,
        state: ReactorState | None = None,
    ) -> None:
        _req(registry_revision, _k.Revision, "registry_revision", opt=True)
        _k.require_strict_int(local_wake_turn, "local_wake_turn", min_value=0)
        _req(state, ReactorState, "state", opt=True)
        self._state = state
        self._bindings: dict[BindingKey, BindingRuntimeState] = state.bindings if state is not None else {}
        self._by_project = {k.project_id: k for k in self._bindings}
        self._proofs: dict[BindingKey, QuiescenceProof] = {}
        self._outbox_tail: dict[BindingKey, tuple[bool, bool]] = {}
        self._dormant_roster: OrderedDict[BindingKey, None] = OrderedDict(
            (k, None) for k, e in self._bindings.items() if e.residency == "dormant" and e.binding.enabled
        )
        self._registry_revision = (
            registry_revision if registry_revision is not None else (state.registry_revision if state else None)
        )
        self._local_wake_turn = local_wake_turn if local_wake_turn or state is None else state.local_wake_turn
        self._cold_probes_total = self._activations_total = 0

    @property
    def registry_revision(self) -> _k.Revision | None:
        return self._registry_revision

    @property
    def local_wake_turn(self) -> int:
        return self._local_wake_turn

    @property
    def resident_count(self) -> int:
        return sum(1 for e in self._bindings.values() if e.residency == "resident")

    @property
    def dormant_count(self) -> int:
        return sum(1 for e in self._bindings.values() if e.residency == "dormant")

    @property
    def cold_probe_count(self) -> int:
        return self._cold_probes_total

    @property
    def activation_count(self) -> int:
        return self._activations_total

    @property
    def dormant_keys(self) -> tuple[BindingKey, ...]:
        return tuple(self._dormant_roster)

    def get_binding_state(self, project_id: _k.ProjectId) -> BindingRuntimeState | None:
        return self._bindings.get(k) if (k := self._by_project.get(project_id)) is not None else None

    def get_proof(self, project_id: _k.ProjectId) -> QuiescenceProof | None:
        return self._proofs.get(k) if (k := self._by_project.get(project_id)) is not None else None

    def _proof_matches(self, key: BindingKey, entry: BindingRuntimeState) -> bool:
        p, rev, dig = self._proofs.get(key), self._registry_revision, entry.scope_vector_digest
        if p is None or rev is None or dig is None or entry.residency != "dormant" or not entry.outbox_tail_confirmed:
            return False
        return p.matches(
            binding_key=key, registry_revision=rev, local_wake_turn=self._local_wake_turn, scope_vector_digest=dig
        )

    def has_valid_proof(self, project_id: _k.ProjectId) -> bool:
        key = self._by_project.get(project_id)
        entry = None if key is None else self._bindings.get(key)
        return key is not None and entry is not None and entry.binding.enabled and self._proof_matches(key, entry)

    def _require_entry(self, project_id: _k.ProjectId) -> tuple[BindingKey, BindingRuntimeState]:
        key = self._by_project.get(_req(project_id, _k.ProjectId, "project_id"))
        if key is None or key not in self._bindings:
            raise _k.ValidationError("unknown_binding", f"Project {project_id.value!r} not in working set.")
        return key, self._bindings[key]

    def _wake(self, key: BindingKey, entry: BindingRuntimeState) -> bool:
        self._proofs.pop(key, None)
        self._dormant_roster.pop(key, None)
        if entry.residency != "dormant":
            return False
        entry.residency = "resident"
        self._activations_total += 1
        return True

    def _set_tail(self, key: BindingKey, entry: BindingRuntimeState, more: bool, blk: bool) -> bool:
        self._outbox_tail[key] = (more, blk)
        entry.outbox_tail_confirmed = not more and not blk
        if not entry.outbox_tail_confirmed:
            entry.outbox_revision = None
        return more or blk

    def sync_registry_bindings(
        self, bindings: Sequence[ProjectBinding], *, registry_revision: _k.Revision, now_mono: float = 0.0
    ) -> tuple[BindingKey, ...]:
        """Reconcile bindings against ``registry_revision``, preserving fair dormant cursor."""
        _req(registry_revision, _k.Revision, "registry_revision")
        _req_mono(now_mono, "now_mono")
        incoming: dict[BindingKey, ProjectBinding] = {}
        seen: set[_k.ProjectId] = set()
        for b in bindings:
            _req(b, ProjectBinding, "binding")
            if b.project_id in seen:
                raise _k.ValidationError("duplicate_project_binding", f"Duplicate binding: {b.project_id.value!r}.")
            seen.add(b.project_id)
            incoming[BindingKey(b.runtime_id, b.project_id, b.binding_generation)] = b
        rev_changed, self._registry_revision = self._registry_revision != registry_revision, registry_revision
        if self._state is not None:
            self._state.registry_revision = registry_revision
        invalidated = [k for k in tuple(self._bindings) if k not in incoming]
        for stale in invalidated:
            for store in (self._bindings, self._proofs, self._outbox_tail, self._dormant_roster):
                store.pop(stale, None)
        for key, b in incoming.items():
            entry = self._bindings.get(key)
            if entry is None:
                self._bindings[key] = BindingRuntimeState(
                    b, validated_registry_rev=registry_revision, local_wake_turn=self._local_wake_turn
                )
                invalidated.append(key)
                continue
            was_en, entry.binding, entry.validated_registry_rev = entry.binding.enabled, b, registry_revision
            if rev_changed or was_en != b.enabled:
                had_p = key in self._proofs
                entry.primary_emptiness_proof = None
                if rev_changed:
                    entry.outbox_revision = None
                if self._wake(key, entry) or had_p:
                    invalidated.append(key)
            elif not b.enabled:
                self._dormant_roster.pop(key, None)
                self._proofs.pop(key, None)
                entry.primary_emptiness_proof = None
        self._by_project = {k.project_id: k for k in self._bindings}
        return tuple(invalidated)

    def invalidate_on_wake_turn(
        self, local_wake_turn: int, *, project_ids: Collection[_k.ProjectId] | None = None
    ) -> tuple[BindingKey, ...]:
        """Invalidate proofs on wake turn advance and wake targeted (or all) dormant bindings."""
        _k.require_strict_int(local_wake_turn, "local_wake_turn", min_value=0)
        if local_wake_turn < self._local_wake_turn:
            raise _k.ValidationError(
                "wake_turn_regression", f"wake_turn regressed: {self._local_wake_turn} -> {local_wake_turn}."
            )
        advanced = local_wake_turn > self._local_wake_turn
        if not advanced and project_ids is None:
            return ()
        if project_ids is not None and isinstance(project_ids, (str, bytes, bytearray)):
            raise _k.ValidationError("invalid_project_ids", "project_ids must be a collection of ProjectId.")
        targets = None if project_ids is None else {_req(pid, _k.ProjectId, "project_id") for pid in project_ids}
        self._local_wake_turn = local_wake_turn
        if self._state is not None:
            self._state.local_wake_turn = local_wake_turn
        affected: list[BindingKey] = []
        for key, entry in self._bindings.items():
            if targets is None or key.project_id in targets:
                entry.local_wake_turn, entry.primary_emptiness_proof = local_wake_turn, None
                self._wake(key, entry)
                affected.append(key)
            elif advanced and (p := self._proofs.get(key)) is not None and p.local_wake_turn != local_wake_turn:
                self._wake(key, entry)
                affected.append(key)
        return tuple(affected)

    def mark_lane_state(
        self,
        project_id: _k.ProjectId,
        lane: QuiescenceLane,
        state: LaneQuiescenceState,
        *,
        scope_vector_digest: _k.Digest | None = None,
        outbox_more: bool | None = None,
        idle_blocking: bool | None = None,
        reason: _k.ReasonRef | None = None,
        now_mono: float = 0.0,
    ) -> None:
        """Update one of the 4 quiescence lanes and invalidate stale proof when required."""
        key, entry = self._require_entry(project_id)
        if not isinstance(lane, QuiescenceLane):
            raise _k.ValidationError("invalid_quiescence_lane", f"Invalid lane: {lane!r}.")
        if type(state) is not str or state not in _LANE_STATES:
            raise _k.ValidationError("invalid_lane_state", f"Invalid lane state: {state!r}.")
        _req(scope_vector_digest, _k.Digest, "scope_vector_digest", opt=True)
        _req(reason, _k.ReasonRef, "reason", opt=True)
        _req_all_bools(tuple(v for v in (outbox_more, idle_blocking) if v is not None), "tail_flag")
        mono = _req_mono(now_mono, "now_mono")
        inv = state != "quiescent"
        if scope_vector_digest is not None:
            if entry.scope_vector_digest not in (None, scope_vector_digest):
                entry.primary_emptiness_proof, inv = None, True
            entry.scope_vector_digest = scope_vector_digest
        elif lane is QuiescenceLane.SCHEDULER and state == "unknown":
            entry.primary_emptiness_proof = None
            entry.scope_vector_digest = None
        entry.lane_states[lane] = LaneQuiescence(state=state, reason=reason, updated_mono=mono)
        if outbox_more is not None or idle_blocking is not None:
            pm, pb = self._outbox_tail.get(key, (True, True))
            blocking = self._set_tail(
                key, entry, pm if outbox_more is None else outbox_more, pb if idle_blocking is None else idle_blocking
            )
            inv = inv or blocking
            if lane is QuiescenceLane.OBLIGATIONS:
                entry.pending_obligations_blocking_idle = blocking
        if inv:
            self._wake(key, entry)

    def try_transition_dormant(
        self,
        project_id: _k.ProjectId,
        *,
        local_wake_turn: int,
        scope_vector_digest: _k.Digest,
        outbox_more: bool,
        idle_blocking: bool,
        now_mono: float,
        binding_gen: _k.Incarnation | None = None,
        registry_revision: _k.Revision | None = None,
    ) -> QuiescenceProof | None:
        """Transition a binding to ``dormant`` iff all 4 lanes and tail proofs are quiescent."""
        key, entry = self._require_entry(project_id)
        _k.require_strict_int(local_wake_turn, "local_wake_turn", min_value=0)
        _req(scope_vector_digest, _k.Digest, "scope_vector_digest")
        _req_bool(outbox_more, "outbox_more")
        _req_bool(idle_blocking, "idle_blocking")
        mono = _req_mono(now_mono, "now_mono")
        _req(binding_gen, _k.Incarnation, "binding_gen", opt=True)
        _req(registry_revision, _k.Revision, "registry_revision", opt=True)
        self._set_tail(key, entry, outbox_more, idle_blocking)
        lanes_ok = all(
            (o := entry.lane_states.get(ln)) is not None and o.state == "quiescent" for ln in ALL_QUIESCENCE_LANES
        )
        if (
            not entry.binding.enabled
            or self._registry_revision is None
            or binding_gen not in (None, entry.binding_gen)
            or registry_revision not in (None, self._registry_revision)
            or local_wake_turn != self._local_wake_turn
            or entry.scope_vector_digest not in (None, scope_vector_digest)
            or outbox_more
            or idle_blocking
            or not lanes_ok
        ):
            self._wake(key, entry)
            return None
        proof = QuiescenceProof(
            key.runtime_id,
            key.project_id,
            key.binding_gen,
            self._registry_revision,
            local_wake_turn,
            scope_vector_digest,
            entry.lane_states,
            False,
            False,
            mono,
        )
        entry.scope_vector_digest, entry.local_wake_turn, entry.pending_obligations_blocking_idle = (
            scope_vector_digest,
            local_wake_turn,
            False,
        )
        self._proofs[key] = proof
        if entry.residency != "dormant":
            entry.residency, entry.last_cold_probe_mono = "dormant", mono
        self._dormant_roster.setdefault(key, None)
        return proof

    def pick_dormant_cold_probes(
        self,
        now_mono: float,
        *,
        mode: ColdProbeMode = "daemon",
        limit: int = DORMANT_COLD_PROBES_PER_CYCLE,
        exclude: Collection[BindingKey] = (),
    ) -> tuple[BindingKey, ...]:
        """Select up to ``limit`` overdue dormant bindings in fair cursor-rotated order."""
        mono = _req_mono(now_mono, "now_mono")
        if type(mode) is not str or mode not in _COLD_MODES:
            raise _k.ValidationError("invalid_cold_probe_mode", f"Invalid mode: {mode!r}.")
        interval = DAEMON_COLD_RESCAN_SECONDS if mode == "daemon" else ON_DEMAND_COLD_RESCAN_SECONDS
        _k.require_strict_int(limit, "limit", min_value=0)
        skip = frozenset(exclude)
        selected: list[BindingKey] = []
        for key in tuple(self._dormant_roster):
            if len(selected) >= limit:
                break
            entry = self._bindings.get(key)
            if entry is None or not entry.binding.enabled or entry.residency != "dormant":
                self._dormant_roster.pop(key, None)
            elif key in skip:
                continue
            elif entry.last_cold_probe_mono is None or (mono - entry.last_cold_probe_mono) >= interval:
                selected.append(key)
                entry.last_cold_probe_mono, entry.next_cold_probe_mono = mono, mono + interval
                self._dormant_roster.move_to_end(key, last=True)
                self._cold_probes_total += 1
        return tuple(selected)

    def _binding_exit_blockers(self, timers: _Timers) -> list[str]:
        out: list[str] = []
        for key, entry in sorted(self._bindings.items(), key=lambda i: i[0].project_id.value):
            pid = key.project_id.value
            if not entry.binding.enabled:
                if entry.pending_obligations_blocking_idle:
                    out.append(f"disabled_binding_blocking:{pid}")
            elif entry.residency != "dormant" or key not in self._proofs:
                out.append(f"binding_not_dormant:{pid}")
            elif (tail := self._outbox_tail.get(key)) is None or tail[0] or tail[1] or not entry.outbox_tail_confirmed:
                out.append(f"binding_outbox_unconfirmed:{pid}")
            elif not self._proof_matches(key, entry):
                out.append(f"binding_proof_stale:{pid}")
        for t in timers.values() if isinstance(timers, Mapping) else timers:
            if _req(t, MachineTimer, "machine_timer").idle_blocking:
                out.append(f"machine_timer_blocking:{t.name}")
        return out

    def collect_idle_exit_proof(
        self,
        *,
        cold_census_complete: bool,
        execution_quiescence: ExecutionQuiescenceSummary | None,
        pending_local_cleanups: Collection[object] = (),
        handoff_snapshot: HandoffFenceSnapshot | None,
        in_flight_local_commit_count: int = 0,
        port_has_unfinished_work: bool = False,
        preemptible_lease: PreemptibleLeaseObservation | None = None,
        admission_degraded: bool = False,
        machine_timers: _Timers = (),
        instance_id: _k.InstanceId | None = None,
        executor_epoch: _k.Epoch | None = None,
        expected_registry_revision: _k.Revision | None = None,
        expected_local_wake_turn: int | None = None,
        pending_wake: bool = False,
        now_mono: float = 0.0,
    ) -> IdleExitProof:
        """Evaluate all 8 ``on_demand`` exit proof conditions without taking any lock."""
        _req_all_bools(
            (cold_census_complete, port_has_unfinished_work, admission_degraded, pending_wake), "idle_exit_flag"
        )
        if isinstance(pending_local_cleanups, (str, bytes, bytearray)):
            raise _k.ValidationError("invalid_pending_local_cleanups", "pending_local_cleanups must be a collection.")
        _k.require_strict_int(in_flight_local_commit_count, "in_flight_local_commit_count", min_value=0)
        _req(instance_id, _k.InstanceId, "instance_id", opt=True)
        _req(executor_epoch, _k.Epoch, "executor_epoch", opt=True)
        _req(expected_registry_revision, _k.Revision, "expected_registry_revision", opt=True)
        if expected_local_wake_turn is not None:
            _k.require_strict_int(expected_local_wake_turn, "expected_local_wake_turn", min_value=0)
        mono = _req_mono(now_mono, "now_mono")

        c1 = _reasons((not cold_census_complete, "cold_census_incomplete")) + _check_exec(execution_quiescence)
        c2 = _reasons((bool(pending_local_cleanups), "pending_local_cleanups"))
        c3 = (
            ["handoff_snapshot_missing"]
            if handoff_snapshot is None
            else _reasons(
                (
                    _req(handoff_snapshot, HandoffFenceSnapshot, "handoff_snapshot").pending_count > 0,
                    "handoff_in_flight",
                )
            )
        )
        c4 = _reasons(
            (in_flight_local_commit_count > 0, "in_flight_local_commits"), (admission_degraded, "admission_degraded")
        )
        c5, c6, c7 = (
            _reasons((port_has_unfinished_work, "port_has_unfinished_work")),
            _check_lease(preemptible_lease),
            self._binding_exit_blockers(machine_timers),
        )
        rc = self._registry_revision
        c8 = _reasons(
            (rc is None, "registry_revision_unknown"),
            (rc is not None and expected_registry_revision not in (None, rc), "registry_revision_drift"),
            (expected_local_wake_turn not in (None, self._local_wake_turn), "local_wake_turn_drift"),
            (pending_wake, "pending_wake"),
        )
        groups = (c1, c2, c3, c4, c5, c6, c7, c8)
        flags = tuple(not g for g in groups)
        inst = instance_id if instance_id is not None else (self._state.instance_id if self._state else None)
        epoch = executor_epoch if executor_epoch is not None else (self._state.executor_epoch if self._state else None)
        return IdleExitProof(
            *flags, all(flags), tuple(x for g in groups for x in g), rc, self._local_wake_turn, inst, epoch, mono
        )

    def compute_training_signal(
        self,
        *,
        cold_census_complete: bool,
        handoff_snapshot: HandoffFenceSnapshot | None = None,
        capacity_held_count: int = 0,
        has_primary_demand: bool = False,
        has_active_borrow_demand: bool = False,
        has_trainable_candidates: bool = False,
        registry_converged: bool = True,
        gpu_probe_unknown: bool = False,
        local_capacity_unknown: bool = False,
        admission_degraded: bool = False,
        observation_error: str | None = None,
        unreconciled_enabled_binding_count: int = 0,
        has_maintenance_obligations: bool = False,
        has_snapshot_timeout: bool = False,
        has_infeasible_gather: bool = False,
        has_publication_pending: bool = False,
        now_mono: float = 0.0,
    ) -> TrainingSignal:
        """Compute training-only signal; maintenance, snapshot timeout, and Gather never yield ``busy``."""
        _req_all_bools(
            (
                cold_census_complete,
                has_primary_demand,
                has_active_borrow_demand,
                has_trainable_candidates,
                registry_converged,
                gpu_probe_unknown,
                local_capacity_unknown,
                admission_degraded,
                has_maintenance_obligations,
                has_snapshot_timeout,
                has_infeasible_gather,
                has_publication_pending,
            ),
            "training_signal_flag",
        )
        _k.require_strict_int(capacity_held_count, "capacity_held_count", min_value=0)
        _k.require_strict_int(unreconciled_enabled_binding_count, "unreconciled_enabled_binding_count", min_value=0)
        _req(handoff_snapshot, HandoffFenceSnapshot, "handoff_snapshot", opt=True)
        if observation_error is not None and (
            type(observation_error) is not str or not observation_error or "\x00" in observation_error
        ):
            raise _k.ValidationError("invalid_observation_error", "observation_error must be non-empty NUL-free str.")
        mono = _req_mono(now_mono, "now_mono")
        if busy := _reasons(
            (capacity_held_count > 0, "capacity_held"),
            (handoff_snapshot is not None and handoff_snapshot.pending_count > 0, "launch_handoff_pending"),
            (has_primary_demand, "primary_demand"),
            (has_active_borrow_demand, "active_borrow_demand"),
            (has_trainable_candidates, "trainable_candidates"),
        ):
            return TrainingSignal("busy", tuple(busy), mono)
        unknown = _reasons(
            (not cold_census_complete, "cold_census_incomplete"),
            (self._registry_revision is None, "registry_revision_unknown"),
            (not registry_converged, "registry_not_converged"),
            (handoff_snapshot is None, "handoff_snapshot_unknown"),
            (gpu_probe_unknown, "gpu_probe_unknown"),
            (local_capacity_unknown, "local_capacity_unknown"),
            (admission_degraded, "admission_degraded"),
            (unreconciled_enabled_binding_count > 0, "enabled_bindings_unreconciled"),
            (observation_error is not None, f"observation_error:{observation_error}"),
        )
        return TrainingSignal("unknown" if unknown else "idle", tuple(unknown), mono)


__all__ = (
    "ALL_QUIESCENCE_LANES",
    "DAEMON_COLD_RESCAN_SECONDS",
    "DORMANT_COLD_PROBES_PER_CYCLE",
    "ON_DEMAND_COLD_RESCAN_SECONDS",
    "ColdProbeMode",
    "IdleExitProof",
    "QuiescenceProof",
    "TrainingSignal",
    "TrainingSignalState",
    "WorkingSetManager",
)
