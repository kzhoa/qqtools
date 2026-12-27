"""Single-writer Phase 2 dispatch coordinator for ``qexp.agent``.

Enforces Primary-Before-Borrow with single-round ``BorrowGrant`` cleanup,
``WaitingForIdleExit`` lock-free yielding, ``CommitSendGate`` + ``AuthoritySnapshot``
fencing, degraded ``LocalCommitLane`` circuit breaking, 65+ binding fair rotation,
isolated overdue snapshots, ``#11 LOCAL_BLOCKER`` dedup/acks, ``#12 PublishProgress``
dispatch, and per-tick launch capping. Never drains ``ProjectPort`` or ``LocalCommitLane``.
"""

from __future__ import annotations

import os
import secrets
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, Protocol

from .. import execution as _ex
from .. import isolation as _iso
from .. import kernel as _k
from .. import machine as _m
from .. import storage as _s
from ..execution import ports as _ep
from ..execution import reconciliation as _rec
from ..execution import supervisor as _sup
from ..machine import responsibilities as _mr
from . import local_lanes as _ll
from . import local_probes as _lp
from . import progress_mailbox as _pm
from . import state as _st
from . import sync_adapter as _sa
from . import telemetry as _tm

MAX_LAUNCHES_PER_TICK: Final[int] = 4
RENEWAL_ROTATION_WINDOW: Final[int] = 64
DEFAULT_CLEANUP_DEFERRAL_SECONDS: Final[float] = 5.0
DEFAULT_PORT_IO_TIMEOUT_SECONDS: Final[float] = 0.25
MAX_PORT_SUBMIT_BUDGET_SECONDS: Final[float] = 0.5
SNAPSHOT_TOP_ITEMS_LIMIT: Final[int] = 8
_SUPERVISOR_BACKOFF_CAP_SECONDS: Final[float] = 5.0
_SUPERVISOR_ATTEMPT_OBSERVE_SCOPE: Final[str] = "supervisor_attempt_observe"
_SUPERVISOR_TERMINATION_SIGNAL_SCOPE: Final[str] = "supervisor_termination_signal"
_STALE_MULT: Final[float] = 3.0
_OP, _LCK, _AR = _iso.OperationKind, _st.LocalCommitKind, _tm.AgentReasonCode
_AU, _EF, _TD, _PC = _k.AuthorityStatus, _k.EffectStatus, _k.TxDecisionStatus, _k.PrincipalCapabilities
_DEF_LOCAL_CAPS: Final = (
    _PC.MUTATE_CAPACITY | _PC.SPAWN_RUNNER | _PC.SEND_SIGNAL | _PC.CLEANUP_RECEIPT | _PC.RECONCILE_SETTLED_CLEANUP
)
_DEF_SHARED_CAPS: Final = _k.effective_capabilities(_k.PrincipalKind.WORKER, delegator=_k.PrincipalKind.LIVE_AGENT)
_EMPTY: Final = MappingProxyType({})
_OBS_ID_KEYS: Final[tuple[str, ...]] = (
    "runtime_id",
    "project_id",
    "binding_gen",
    "acquisition_id",
    "task_id",
    "attempt_id",
    "fencing_token",
)
_OBS_CONFLICT_KEYS: Final[frozenset[str]] = frozenset((*_OBS_ID_KEYS, "winner_claimant"))
_WI, _PR = _iso.WorkIntent, _iso.PortRequest
_RESPONSE_PAYLOAD_TYPES: Final[Mapping[_iso.OperationKind, type[Any]]] = MappingProxyType(
    {
        _OP.VALIDATE_AND_RENEW_REGISTRATION: _iso.ValidateAndRenewRegistrationResponsePayload,
        _OP.PUBLISH_MACHINE_SNAPSHOT: _iso.PublishMachineSnapshotResponsePayload,
        _OP.OBSERVE_SCOPE_STATE: _iso.ObserveScopeStateResponsePayload,
        _OP.OBSERVE_CANDIDATES: _iso.ObserveCandidatesResponsePayload,
        _OP.COMMIT_CLAIM: _iso.CommitClaimResponsePayload,
        _OP.AUTHORIZE_LAUNCH: _iso.AuthorizeLaunchResponsePayload,
        _OP.RECONCILE_TX: _iso.ReconcileTxResponsePayload,
        _OP.SYNC_RUNNING_ATTEMPT: _iso.SyncRunningAttemptResponsePayload,
        _OP.COMMIT_TERMINATION_SIGNAL: _iso.CommitTerminationSignalResponsePayload,
        _OP.COMMIT_TERMINAL_ATTEMPT: _iso.CommitTerminalAttemptResponsePayload,
        _OP.ADVANCE_OBLIGATION_STEP: _iso.AdvanceObligationStepResponsePayload,
        _OP.PUBLISH_PROGRESS: _iso.PublishProgressResponsePayload,
    }
)


def _has_valid_response_payload(ev: _iso.PortEvent[Any]) -> bool:
    expected = _RESPONSE_PAYLOAD_TYPES.get(ev.operation_kind)
    return expected is not None and isinstance(ev.payload, expected)


def _safe_exception_detail(exc: BaseException, *, max_chars: int = 240) -> str:
    try:
        raw = str(exc)
    except Exception:  # noqa: BLE001 — broken __str__ must never abort recovery.
        return ""
    if not raw:
        return ""
    cleaned = raw.encode("utf-8", errors="replace").decode("utf-8").replace("\x00", " ").strip()
    return cleaned[:max_chars]


def _same_root(a: os.PathLike[str] | str, b: os.PathLike[str] | str) -> bool:
    return os.path.normpath(os.fspath(a)) == os.path.normpath(os.fspath(b))


RenewalStatus = Literal["idle", "in_flight", "renewed", "unknown", "backed_off", "owner_occupied"]
_AckItem = tuple[_iso.WorkIntent, _iso.PortRequest[Any], _st.LocalCleanupKey]


def _utc() -> str:
    return _k.format_utc_seconds(datetime.now(timezone.utc))


def _budget() -> _k.WorkBudget:
    pol = _k.WorkBudgetPolicy(items_limit=16, operations_limit=64, soft_deadline_ms=50)
    return _k.WorkBudget(pol, clock_ns=time.monotonic_ns)


def _mono(val: float | None, name: str = "now_mono") -> float:
    return time.monotonic() if val is None else _k.require_finite_float(val, name, min_value=0.0)


def _parse_obs_fencing_token(raw: Any) -> _k.FencingToken | None:
    if type(raw) is int:
        tok_i = raw
    elif type(raw) is str and 1 <= len(raw) <= 64 and raw.isascii() and raw.isdigit():
        tok_i = int(raw, 10)
    else:
        return None
    try:
        return _k.FencingToken(tok_i)
    except (ValueError, _k.ValidationError):
        return None


def obligation_is_locally_blocked(payload: _iso.AdvanceObligationStepResponsePayload) -> bool:
    """Return True when an obligation step response indicates local blocking work."""
    return (
        payload.idle_blocking
        or payload.local_cleanup_intent is not None
        or payload.wait_scope
        in (_k.WaitScope.LOCAL_BLOCKER, _k.WaitScope.BUDGET_EXHAUSTED, _k.WaitScope.LOCK_CONTENDED)
    )


def _exec_intent(intent: _iso.LocalCleanupIntent) -> _ep.LocalCleanupIntent:
    return _ep.LocalCleanupIntent(
        obligation_id=intent.obligation_id,
        task_id=intent.task_id,
        cleanup_revision=intent.cleanup_revision,
        required_local_machine=intent.required_local_machine,
        expected_attempt_ids=intent.expected_attempt_ids,
        shared_proof_kind=intent.shared_proof_kind,
        shared_proof_ref=intent.shared_proof_ref,
        shared_proof_digest=intent.shared_proof_digest,
    )


def _req_type(val: object, typ: type[Any], name: str) -> None:
    if type(val) is not typ:
        raise _k.ValidationError(f"invalid_{name}", f"{name} must be {typ.__name__}.")


def _wi(
    bk: _iso.BindingKey,
    svc: _iso.ServiceClass,
    op: _iso.OperationKind,
    fam: str,
    k: str,
    dl: float | None = None,
    *,
    backoff_scope: str | None = None,
) -> _iso.WorkIntent:
    return _WI(bk, svc, op, fam, (bk.project_id.value, k), dl, backoff_scope)


def _supervision_backoff_policy(
    op: _iso.OperationKind, payload: Any, *, external_owner: bool
) -> tuple[str | None, float | None]:
    if not external_owner:
        return (None, None)
    if op is _OP.OBSERVE_SCOPE_STATE and getattr(payload, "scope_kind", None) == "attempt":
        return (_SUPERVISOR_ATTEMPT_OBSERVE_SCOPE, _SUPERVISOR_BACKOFF_CAP_SECONDS)
    if op is _OP.COMMIT_TERMINATION_SIGNAL:
        return (_SUPERVISOR_TERMINATION_SIGNAL_SCOPE, _SUPERVISOR_BACKOFF_CAP_SECONDS)
    return (None, None)


def _submit_fault_subject_key(bk: _iso.BindingKey, backoff_scope: str | None) -> str:
    base = f"{bk.project_id.value}:{bk.binding_gen.value}"
    return base if backoff_scope is None else f"{base}:{backoff_scope}"


def _ok_ev(ev: _iso.PortEvent[Any], cls: type[Any]) -> bool:
    return ev.authority_status is _AU.CURRENT and ev.effect_status is _EF.COMMITTED and isinstance(ev.payload, cls)


def _ev_reason(ev: _iso.PortEvent[Any]) -> str:
    return ev.reason.code if ev.reason is not None else ev.effect_status.value


@dataclass(slots=True)
class _TickCounters:
    local_cleanups_queued: int = 0
    local_cleanups_acked: int = 0
    stale_completions_fenced: int = 0
    idle_preemption_requests: int = 0
    admitted_claims: int = 0


def _claims_conflict(primary: _m.ProvisionalReserveRequest, borrow: _m.ProvisionalReserveRequest) -> bool:
    if primary.lane != borrow.lane:
        return False
    return True if primary.lane == "cpu" else bool(set(primary.gpu_ids or ()) & set(borrow.gpu_ids or ()))


class IdlePreemptionCallback(Protocol):
    """Non-blocking callback invoked when ``WaitingForIdleExit`` requires preemption."""

    def __call__(self, waiting: _m.WaitingForIdleExit) -> None: ...


@dataclass(frozen=True, slots=True)
class ClaimProposal:
    """Proposal queued for ``reserve_provisional -> CommitSendGate -> #5 CommitClaim``."""

    binding_key: _iso.BindingKey
    reserve_request: _m.ProvisionalReserveRequest
    expected_task_rev: _k.ExpectedRevision
    claim_digest: _k.Digest
    borrow_capacity_digest: _k.Digest | None = None
    borrow_grant_ttl_s: float = 5.0

    def __post_init__(self) -> None:
        _req_type(self.binding_key, _iso.BindingKey, "binding_key")
        _req_type(self.reserve_request, _m.ProvisionalReserveRequest, "reserve_request")
        _req_type(self.expected_task_rev, _k.ExpectedRevision, "expected_task_rev")
        _req_type(self.claim_digest, _k.Digest, "claim_digest")
        if self.borrow_capacity_digest is not None:
            _req_type(self.borrow_capacity_digest, _k.Digest, "borrow_capacity_digest")
        if _k.require_finite_float(self.borrow_grant_ttl_s, "borrow_grant_ttl_s", min_value=0.0) <= 0.0:
            raise _k.ValidationError("invalid_borrow_grant_ttl_s", "borrow_grant_ttl_s must be > 0.")


@dataclass(frozen=True, slots=True)
class PendingSendGate:
    """Pending ``CommitSendGate`` awaiting local durable commit completion."""

    op_id: _k.OperationId
    spec: _iso.PendingGateSpec
    request: _iso.PortRequest[Any]
    work_intent: _iso.WorkIntent | None = None


@dataclass(frozen=True, slots=True)
class _ClaimRef:
    acquisition_id: _k.AcquisitionId
    task_id: _k.TaskId
    tx_id: _k.TxId
    claim_digest: _k.Digest
    binding_key: _iso.BindingKey
    claim_rev: _k.ExpectedRevision | None = None
    expected_attempt_id: _k.AttemptId | None = None
    expected_fencing_token: _k.FencingToken | None = None
    tombstone_verify: bool = False


@dataclass(frozen=True, slots=True)
class _PendingAuth:
    acquisition_id: _k.AcquisitionId
    binding_key: _iso.BindingKey
    task_id: _k.TaskId
    attempt_id: _k.AttemptId
    fencing_token: _k.FencingToken
    launch_id: _k.LaunchId
    tx_id: _k.TxId
    expected_task_rev: _k.ExpectedRevision
    authorization_digest: _k.Digest
    expected_local_rev: _k.ExpectedRevision


@dataclass(frozen=True, slots=True)
class _PendingTr:
    op_id: _k.OperationId
    acquisition_id: _k.AcquisitionId
    expected_rev: _k.ExpectedRevision
    transition: Any
    binding_key: _iso.BindingKey
    registry_revision: _k.Revision
    tx_id: _k.TxId
    request_id: _k.RequestId
    expected_pre_state: _m.LocalResponsibilityState | None = None
    clear_reconcile_on_commit: bool = False


@dataclass(slots=True)
class _PortMeta:
    req: _iso.PortRequest[Any]
    boost: bool = False
    ack_key: _st.LocalCleanupKey | None = None
    snap_seq: int | None = None
    acq_id: _k.AcquisitionId | None = None
    claim_rev: _k.ExpectedRevision | None = None
    prog_key: _pm.AttemptKey | None = None
    prog_sample: _pm.ProgressSample | None = None
    gate_key: tuple[_k.OperationId, _k.AcquisitionId] | None = None
    claim_ref: _ClaimRef | None = None
    auth_acq_id: _k.AcquisitionId | None = None
    auth_expected_rev: _k.ExpectedRevision | None = None
    external_owner: bool = False


@dataclass(slots=True)
class RegistrationRenewalHealth:
    """Per-binding registration renewal status tracked without cursor pinning."""

    binding_key: _iso.BindingKey
    status: RenewalStatus = "idle"
    last_attempt_mono: float | None = None
    last_renewed_mono: float | None = None
    consecutive_failures: int = 0
    next_retry_mono: float = 0.0
    blocking_reason: str | None = None


@dataclass(slots=True)
class _SnapTrack:
    seq: int = 0
    act_seq: int | None = None
    act_req: _k.RequestId | None = None
    act_mono: float | None = None
    last_try: float | None = None
    last_ok: float | None = None
    fails: int = 0
    due: float = 0.0
    dirty: bool = False
    overdue: bool = False
    reason: str | None = None
    ep_id: str | None = None
    ep_rev: int = 0


@dataclass(frozen=True, slots=True)
class SnapshotProgressionItem:
    """Bounded per-binding ``PublishMachineSnapshot`` progression entry."""

    binding_key: _iso.BindingKey
    publication_sequence: int
    stage: Literal["idle", "started", "succeeded", "failed"]
    request_id: _k.RequestId | None
    last_attempt_mono: float | None
    last_published_mono: float | None
    consecutive_failures: int
    worker_elapsed_seconds: float
    effective_stale_after_seconds: float
    overdue: bool
    reason_code: str | None = None


@dataclass(frozen=True, slots=True)
class DispatchTickSummary:
    """Immutable summary emitted by ``DispatchCoordinator.run_tick()``."""

    submitted_port_requests: int = 0
    admitted_claims: int = 0
    launched_attempts: int = 0
    borrow_grants_issued: int = 0
    borrow_grants_cleared: int = 0
    local_cleanups_queued: int = 0
    local_cleanups_acked: int = 0
    progress_batches_sent: int = 0
    stale_completions_fenced: int = 0
    snapshot_boosts: int = 0
    snapshot_overdue_count: int = 0
    idle_preemption_requests: int = 0
    renewals_submitted: int = 0
    renewed_bindings: tuple[_iso.BindingKey, ...] = ()
    degraded_admission_active: bool = False
    errors: tuple[str, ...] = ()


def primary_emptiness_proof_valid(
    entry: _st.BindingRuntimeState,
    *,
    registry_revision: _k.Revision | None,
    local_wake_turn: int,
    lane: _k.Lane | Literal["gpu", "cpu"],
    free_gpu_count: int | None = None,
    free_cpu_count: int | None = None,
) -> bool:
    """Single shared validity predicate for ``PrimaryEmptinessProof`` across reactor and dispatch."""
    p = entry.primary_emptiness_proof
    if p is None or entry.scope_vector_digest is None or registry_revision is None:
        return False
    lane_enum = lane if isinstance(lane, _k.Lane) else _k.Lane(lane)
    if p.lane not in (None, lane_enum):
        return False
    got = (p.binding_key, p.registry_revision, p.local_wake_turn, p.scope_vector_digest)
    if got != (entry.binding_key, registry_revision, local_wake_turn, entry.scope_vector_digest):
        return False
    is_cpu = lane_enum is _k.Lane.CPU
    cur_free = free_cpu_count if is_cpu else free_gpu_count
    sampled_free = p.free_cpu_count if is_cpu else p.free_gpu_count
    if p.min_aggregation_needed is not None:
        return cur_free is not None and cur_free < p.min_aggregation_needed
    if sampled_free is not None and cur_free is not None and cur_free > sampled_free:
        return False
    return True


class DispatchCoordinator:
    """Single-writer Phase 2 dispatch coordinator (zero background threads or direct drains)."""

    def __init__(
        self,
        state: _st.ReactorState,
        port: _iso.ProjectPort,
        commit_lane: _ll.LocalCommitLane,
        *,
        ledger: _m.CapacityLedger | None = None,
        arbiter: _iso.ProjectArbiter | None = None,
        send_gate: _iso.CommitSendGate | None = None,
        launcher: _ex.DetachedRunnerLauncher | None = None,
        supervisor: _ex.AttemptSupervisor | None = None,
        progress_reader: _pm.ProgressMailboxReader | None = None,
        fault_store: _tm.FaultStore | None = None,
        machine_name: _k.MachineName | None = None,
        runtime_root: Path | None = None,
        available_gpus: tuple[int, ...] | None = None,
        runner_argv_builder: Callable[..., tuple[str, ...]] | None = None,
        local_capabilities: _k.PrincipalCapabilities = _DEF_LOCAL_CAPS,
        shared_capabilities: _k.PrincipalCapabilities = _DEF_SHARED_CAPS,
        on_idle_preemption_needed: IdlePreemptionCallback | None = None,
        on_degraded_state: Callable[[_st.DegradedAdmissionState], None] | None = None,
        cleanup_deferral_seconds: float = DEFAULT_CLEANUP_DEFERRAL_SECONDS,
        port_io_timeout_seconds: float = DEFAULT_PORT_IO_TIMEOUT_SECONDS,
        clock_mono: Callable[[], float] = time.monotonic,
        clock_utc_fn: Callable[[], str] | None = None,
        request_id_factory: Callable[[], _k.RequestId] | None = None,
        tx_id_factory: Callable[[], _k.TxId] | None = None,
        op_id_factory: Callable[[], _k.OperationId] | None = None,
        acquisition_id_factory: Callable[[], _k.AcquisitionId] | None = None,
        budget_factory: Callable[[], _k.WorkBudget] | None = None,
    ) -> None:
        if type(state) is not _st.ReactorState or not isinstance(commit_lane, _ll.LocalCommitLane):
            raise _k.ValidationError("invalid_dispatch_args", "Expected ReactorState and LocalCommitLane.")
        if ledger is not None and not isinstance(ledger, _m.CapacityLedger):
            raise _k.ValidationError("invalid_ledger", "ledger must be CapacityLedger | None.")
        if on_idle_preemption_needed is not None and not callable(on_idle_preemption_needed):
            raise _k.ValidationError("invalid_preemption_callback", "on_idle_preemption_needed must be callable.")
        if on_degraded_state is not None and not callable(on_degraded_state):
            raise _k.ValidationError("invalid_degraded_state_callback", "on_degraded_state must be callable.")
        io_t = _k.require_finite_float(port_io_timeout_seconds, "port_io_timeout_seconds", min_value=0.0)
        if io_t <= 0.0 or io_t > MAX_PORT_SUBMIT_BUDGET_SECONDS:
            raise _k.ValidationError(
                "invalid_port_io_timeout_seconds",
                f"port_io_timeout_seconds must be in (0, {MAX_PORT_SUBMIT_BUDGET_SECONDS}].",
            )
        resolved_ledger = commit_lane.ledger if ledger is None else ledger
        if not isinstance(resolved_ledger, _m.CapacityLedger):
            raise _k.ValidationError("invalid_ledger", "ledger must be CapacityLedger.")
        self._st, self._port, self._lane, self._ledger = state, port, commit_lane, resolved_ledger
        self._arb, self._gate = arbiter or _iso.ProjectArbiter(), send_gate or _iso.CommitSendGate()
        self._lnch, self._sup, self._preg = launcher, supervisor, progress_reader
        self._faults, self._mach = fault_store, machine_name
        self._runtime_root = runtime_root
        self._available_gpus = available_gpus
        self._runner_argv_builder = runner_argv_builder
        self._lcaps, self._scaps = local_capabilities, shared_capabilities
        self._on_preempt = on_idle_preemption_needed
        self._degraded_observer = on_degraded_state
        self._degraded_owner: Callable[[_st.DegradedAdmissionState], None] | None = None
        self._defer_s = _k.require_finite_float(cleanup_deferral_seconds, "cleanup_deferral_seconds", min_value=0.0)
        self._io_timeout_s, self._mono, self._utc = io_t, clock_mono, clock_utc_fn or _utc
        self._bget = budget_factory or _budget
        self._rid = request_id_factory or (lambda: _k.RequestId(secrets.token_hex(16)))
        self._tx = tx_id_factory or (lambda: _k.TxId(secrets.token_hex(16)))
        self._oid = op_id_factory or (lambda: _k.OperationId(f"dsp-{secrets.token_hex(12)}"))
        self._aid = acquisition_id_factory or (lambda: _k.AcquisitionId(f"acq-{secrets.token_hex(12)}"))
        self._roster: OrderedDict[_iso.BindingKey, None] = OrderedDict()
        self._rhealth: dict[_iso.BindingKey, RegistrationRenewalHealth] = {}
        self._snaps: dict[_iso.BindingKey, _SnapTrack] = {}
        self._reserves: dict[tuple[_k.OperationId, _k.AcquisitionId], ClaimProposal] = {}
        self._gates: dict[tuple[_k.OperationId, _k.AcquisitionId], PendingSendGate] = {}
        self._gate_retry_q: deque[PendingSendGate] = deque()
        self._gate_recover_q: deque[PendingSendGate] = deque()
        self._pending_trs: dict[tuple[_k.OperationId, _k.AcquisitionId], _PendingTr] = {}
        self._tr_retry_q: deque[_PendingTr] = deque()
        self._ready_gates: OrderedDict[
            tuple[_k.OperationId, _k.AcquisitionId], tuple[PendingSendGate, _iso.SendGateTicket]
        ] = OrderedDict()
        self._inflight: dict[_k.RequestId, _PortMeta] = {}
        self._claim_refs: dict[_k.RequestId, _ClaimRef] = {}
        self._claimed_task_revs: dict[_k.AcquisitionId, _k.Revision] = {}
        self._pending_auths: dict[_k.AcquisitionId, _PendingAuth] = {}
        self._awaiting_auth_rev: dict[_k.AcquisitionId, _iso.BindingKey] = {}
        self._handoff_timeouts: dict[_k.AcquisitionId, float] = {}
        self._auth_metas: dict[_k.RequestId, tuple[_k.AcquisitionId, _k.ExpectedRevision]] = {}
        self._external_req_ids: set[_k.RequestId] = set()
        self._on_external_submit_failure: Callable[[_iso.PortRequest[Any], Exception], None] | None = None
        self._ack_keys: dict[_k.RequestId, _st.LocalCleanupKey] = {}
        self._dom_acks: dict[_st.LocalCleanupKey, _ep.LocalCleanupAckEvidence] = {}
        self._synthetic_cleanups: set[_st.LocalCleanupKey] = set()
        self._synthetic_cleanup_defer: dict[tuple[_iso.BindingKey, _k.OperationId], float] = {}
        self._shared_cleanup_defer: dict[tuple[_iso.BindingKey, _k.OperationId], float] = {}
        self._outbox_continuations: dict[_iso.BindingKey, str] = {}
        self._tick_cap_cache: dict[str | None, _k.Digest] = {}
        self._borrow_retries: dict[_k.AcquisitionId, int] = {}
        self._claims: deque[ClaimProposal] = deque()
        self._launches: deque[_ex.LaunchTicket] = deque()
        self._prog_buf: OrderedDict[_pm.AttemptKey, _pm.ProgressSample] = OrderedDict()
        self._prog_retry_after: dict[_pm.AttemptKey, float] = {}
        self._seen_progress_attempts: set[_pm.AttemptKey] = set()
        self._pending_evict_attempts: set[_pm.AttemptKey] = set()
        self._port_q: deque[tuple[_iso.WorkIntent, _iso.PortRequest[Any]]] = deque()
        self._renewed: list[_iso.BindingKey] = []
        self._counts, self._lane_deg, self._err_rev = _TickCounters(), False, 0
        self._submit_faults: dict[
            tuple[_iso.BindingKey, _iso.OperationKind, str | None], tuple[str, int, str, str]
        ] = {}
        self._hang_ep: tuple[str, int] | None = None
        self._hang_rev: int = 0
        self.idle_preemption_requests_total = 0
        self.stale_gate_completions: list[_iso.StaleGateCompletion] = []
        self.pending_tombstone_verifications: dict[_k.AcquisitionId, _m.VerifyTombstoneAndSettleAction] = {}
        self.pending_committed_claim_reconciles: dict[_k.AcquisitionId, _m.ScopedResolution] = {}
        self._primary_demand_fn: Callable[[str], bool] | None = None

    def set_primary_demand_predicate(self, predicate: Callable[[str], bool] | None) -> None:
        """Register a read-only lane-aware predicate reporting confirmed primary demand."""
        if predicate is not None and not callable(predicate):
            raise _k.ValidationError("invalid_primary_demand_predicate", "predicate must be callable or None.")
        self._primary_demand_fn = predicate

    def _fresh_gpu_probe(self, now_mono: float | None = None) -> Any:
        probe = self._st.gpu_probe
        if probe is None or probe.is_unknown:
            return probe
        now = self._mono() if now_mono is None else now_mono
        return probe.expired(now_mono=now, max_age_s=_lp.gpu_probe_max_age_s(self._st.loop_interval_s))

    @property
    def cleanup_deferral_seconds(self) -> float:
        """Return cleanup deferral window in seconds."""
        return self._defer_s

    @cleanup_deferral_seconds.setter
    def cleanup_deferral_seconds(self, value: float) -> None:
        self._defer_s = _k.require_finite_float(value, "cleanup_deferral_seconds", min_value=0.0)

    def has_idle_preemption_callback(self) -> bool:
        """Return True if an idle preemption callback is registered."""
        return self._on_preempt is not None

    def set_idle_preemption_callback(self, callback: IdlePreemptionCallback | None) -> None:
        """Register or clear the idle preemption callback."""
        if callback is not None and not callable(callback):
            raise _k.ValidationError("invalid_preemption_callback", "callback must be callable or None.")
        self._on_preempt = callback

    def take_degraded_latch_ownership(self, owner_handler: Callable[[_st.DegradedAdmissionState], None]) -> bool:
        """Transfer authoritative degraded-admission latching to ``owner_handler``.

        Keeps any constructor-supplied observer callback active after
        ``owner_handler`` runs, and returns ``True`` if this coordinator
        previously latched degradation before ownership transfer.
        """
        if not callable(owner_handler):
            raise _k.ValidationError("invalid_degraded_state_callback", "owner_handler must be callable.")
        had_latch = self._lane_deg
        self._lane_deg = False
        self._degraded_owner = owner_handler
        return had_latch

    def can_observe_candidates(self) -> bool:
        """Return True when autonomous candidate->claim->launch wiring is active."""
        return self._lnch is not None and self._runner_argv_builder is not None and self._runtime_root is not None

    def held_gpu_ids(self) -> tuple[int, ...]:
        """Return currently held local GPU IDs from the read-only occupancy snapshot."""
        return self._ledger.observe_readonly().held_gpu_ids

    def mark_snapshots_due(self, *, now_mono: float) -> None:
        """Schedule an immediate snapshot republish for all tracked bindings."""
        for track in self._snaps.values():
            if track.act_req is not None:
                track.dirty = True
            else:
                track.due = min(track.due, now_mono)
                track.dirty = False

    def _local_capacity_snapshot(self) -> tuple[tuple[int, ...], tuple[int, ...], int, int, bool]:
        """Return ``(usable_gpus, free_gpus, usable_cpus, free_cpus, drain_active)``."""
        occ = self._ledger.observe_readonly()
        cpu_policy = self._ledger.load_cpu_lane_policy()
        usable_cpus = cpu_policy.capacity
        free_cpus = (
            0 if (occ.capacity_uncertain or occ.backpressure_active) else max(0, usable_cpus - occ.held_cpu_slots)
        )
        probe = self._fresh_gpu_probe()
        if self._available_gpus is not None:
            base_gpus = self._available_gpus
        elif probe is not None and not probe.is_unknown:
            base_gpus = probe.visible_gpu_ids
        else:
            base_gpus = ()
        draining = frozenset(probe.draining_gpu_ids) if (probe is not None and not probe.is_unknown) else frozenset()
        non_draining = tuple(g for g in base_gpus if g not in draining)
        if occ.capacity_uncertain or occ.backpressure_active:
            candidate_free: tuple[int, ...] = ()
        else:
            candidate_free = tuple(g for g in non_draining if g not in occ.held_gpu_ids)
        if probe is not None and not probe.is_unknown:
            policy_str = probe.external_vram_policy
            if probe.external_vram is not None:
                preferred, excluded = _m.rank_candidate_gpus_by_vram_policy(
                    candidate_free,
                    probe.external_vram,
                    policy=policy_str,
                    threshold_mib=probe.external_vram_threshold_mib,
                )
            elif probe.external_busy_gpu_ids:
                try:
                    vram_pol = _k.ExternalVramPolicy(policy_str)
                except _k.ValidationError:
                    vram_pol = _k.ExternalVramPolicy.PREFER_CLEAN
                preferred, excluded = _k.order_free_gpus_by_external_vram(
                    candidate_free,
                    busy_gpu_ids=probe.external_busy_gpu_ids,
                    policy=vram_pol,
                    telemetry_available=True,
                )
            else:
                preferred, excluded = candidate_free, ()
        else:
            preferred, excluded = candidate_free, ()
        excluded_set = frozenset(excluded)
        usable_gpus = tuple(g for g in non_draining if g not in excluded_set)
        free_gpus = preferred
        drain_active = bool(draining) or (self._st.stop_requested_signal is not None)
        return (usable_gpus, free_gpus, usable_cpus, free_cpus, drain_active)

    def free_local_capacity(self) -> tuple[tuple[int, ...], int]:
        """Return ``(free_gpu_ids, free_cpu_slots)`` available for new claims."""
        _, free_gpus, _, free_cpus, _ = self._local_capacity_snapshot()
        return (free_gpus, free_cpus)

    def has_pending_local_work(self) -> bool:
        """Return True when any local capacity mutation, ready send gate, or claim proposal is pending."""
        return self._has_inflight_capacity_mutation() or bool(self._ready_gates) or bool(self._claims)

    def pending_and_inflight_port_requests(self) -> tuple[_iso.PortRequest[Any], ...]:
        """Return queued and in-flight ``PortRequest`` objects owned by dispatch."""
        return tuple(req for _, req in self._port_q) + tuple(meta.req for meta in self._inflight.values())

    def live_port_request_ids(self) -> frozenset[_k.RequestId]:
        """Return request IDs currently queued or in flight in dispatch."""
        return frozenset(self._inflight) | frozenset(req.request_id for _, req in self._port_q)

    def claim_reconcile_binding_keys(self) -> frozenset[_iso.BindingKey]:
        """Return binding keys with active claim reconcile/observe references."""
        return frozenset(ref.binding_key for ref in self._claim_refs.values())

    def set_external_submit_failure_callback(
        self, callback: Callable[[_iso.PortRequest[Any], Exception], None] | None
    ) -> None:
        """Register callback notified when an externally owned port request fails submission."""
        if callback is not None and not callable(callback):
            raise _k.ValidationError("invalid_submit_failure_callback", "callback must be callable or None.")
        self._on_external_submit_failure = callback

    def is_claim_in_flight(self, acquisition_id: _k.AcquisitionId) -> bool:
        """Return True while dispatch actively owns a live ``MAY_HAVE_SENT`` or provisional claim."""
        return (
            any(acq == acquisition_id for _, acq in self._reserves)
            or any(acq == acquisition_id for _, acq in self._ready_gates)
            or any(acq == acquisition_id for _, acq in self._gates)
            or any(pend.spec.acquisition_id == acquisition_id for pend in self._gate_retry_q)
            or any(pend.spec.acquisition_id == acquisition_id for pend in self._gate_recover_q)
            or any(meta.acq_id == acquisition_id for meta in self._inflight.values())
            or any(acq == acquisition_id for _, acq in self._pending_trs)
            or any(ptr.acquisition_id == acquisition_id for ptr in self._tr_retry_q)
        )

    def resume_preauth_claim(
        self,
        acquisition_id: _k.AcquisitionId,
        binding_key: _iso.BindingKey,
        *,
        task_rev: _k.Revision | None = None,
    ) -> bool:
        """Resume ``AuthorizeLaunch`` for a verified incumbent ``AUTH_PENDING`` claim after daemon restart."""
        if (
            not self.can_observe_candidates()
            or binding_key not in self._st.bindings
            or acquisition_id in self._pending_auths
            or acquisition_id in self._awaiting_auth_rev
            or self.is_claim_in_flight(acquisition_id)
        ):
            return False
        if task_rev is not None:
            self._claimed_task_revs[acquisition_id] = task_rev
        self._enqueue_authorize_launch(acquisition_id, binding_key)
        return True

    def active_claim_binding_keys(self) -> frozenset[_iso.BindingKey]:
        """Return binding keys with queued claims, in-flight reserves, transitions, or send gates."""
        keys: set[_iso.BindingKey] = {prop.binding_key for prop in self._claims}
        keys.update(prop.binding_key for prop in self._reserves.values())
        keys.update(pending_tr.binding_key for pending_tr in self._pending_trs.values())
        keys.update(gate.spec.binding_key for gate in self._gates.values())
        keys.update(entry[0].spec.binding_key for entry in self._ready_gates.values())
        return frozenset(keys)

    def queued_binding_keys_for_op(self, op_kind: _iso.OperationKind) -> frozenset[_iso.BindingKey]:
        """Return binding keys that already have a queued port request for ``op_kind``."""
        return frozenset(req.binding_key for _, req in self._port_q if req.operation_kind is op_kind)

    def queued_observe_binding_keys(self, *, scope_kinds: frozenset[str] | None = None) -> frozenset[_iso.BindingKey]:
        """Return binding keys with a queued ``ObserveScopeState`` matching ``scope_kinds``."""
        out: set[_iso.BindingKey] = set()
        for _, req in self._port_q:
            if req.operation_kind is not _OP.OBSERVE_SCOPE_STATE:
                continue
            if scope_kinds is None or (
                isinstance(req.payload, _iso.ObserveScopeStateRequestPayload) and req.payload.scope_kind in scope_kinds
            ):
                out.add(req.binding_key)
        return frozenset(out)

    def deferred_cleanup_binding_keys(self, now_mono: float) -> frozenset[_iso.BindingKey]:
        """Return binding keys currently suppressed by shared cleanup deferral."""
        return frozenset(bk for (bk, _), deadline in self._shared_cleanup_defer.items() if now_mono < deadline)

    def pending_reserve_requests(self) -> tuple[_m.ProvisionalReserveRequest, ...]:
        """Return queued and in-flight provisional reserve requests."""
        return tuple(prop.reserve_request for prop in (*self._claims, *self._reserves.values()))

    def grant_backed_reserve_requests(self) -> tuple[_m.ProvisionalReserveRequest, ...]:
        """Return primary proposals and submitted (grant-backed) reserve requests.

        Ungranted borrow proposals retained in ``_claims`` while waiting for
        primary-emptiness proof are excluded so they cannot preempt Idle Jobs.
        """
        out: list[_m.ProvisionalReserveRequest] = [prop.reserve_request for prop in self._reserves.values()]
        for prop in self._claims:
            rr = prop.reserve_request
            if rr.admission_role == "primary" and not rr.admitted_as_borrow:
                out.append(rr)
        return tuple(out)

    def build_port_request(
        self,
        binding_key: _iso.BindingKey,
        op_kind: _iso.OperationKind,
        payload: Any,
        *,
        deadline_mono: float | None = None,
    ) -> _iso.PortRequest[Any]:
        """Build a live-agent ``PortRequest`` bound to ``binding_key``."""
        return self._mk_req(binding_key, op_kind, payload, deadline_mono)

    def _mk_req(
        self, bk: _iso.BindingKey, op: _iso.OperationKind, pl: Any, dl: float | None = None
    ) -> _iso.PortRequest[Any]:
        entry = self._st.bindings[bk]
        rev = self._st.registry_revision or entry.validated_registry_rev or _k.Revision(0)
        return _PR(
            request_id=self._rid(),
            tx_id=self._tx(),
            operation_kind=op,
            binding_key=bk,
            canonical_shared_root=entry.binding.shared_root,
            registry_revision=rev,
            delegator_principal=_k.PrincipalKind.LIVE_AGENT,
            actor_capabilities=self._scaps,
            binding_enabled=entry.binding.enabled,
            source_revisions=_EMPTY,
            payload=pl,
            deadline_mono=dl,
        )

    def _rec_err(
        self,
        errs: list[str],
        label: str,
        exc: Exception,
        subject_key: str = "dispatch",
        *,
        extra_details: Mapping[str, Any] | None = None,
    ) -> _tm.FaultRecord | None:
        errs.append(f"{label}:{type(exc).__name__}")
        if self._faults is None:
            return None
        self._err_rev += 1
        code = f"dispatch_{label.replace(':', '_')}_error"
        det: dict[str, Any] = {"error_type": type(exc).__name__}
        if extra_details:
            det.update(extra_details)
        return self._faults.record(
            code=code, subject_key=subject_key, source_revision=self._err_rev, observed_at=self._utc(), details=det
        )

    def _resolve_submit_fault(
        self,
        bk: _iso.BindingKey,
        op: _iso.OperationKind,
        *,
        backoff_scope: str | None = None,
        resolution_reason: str = "later_success_observed",
    ) -> bool:
        submit_faults = getattr(self, "_submit_faults", None)
        fault_key = (bk, op, backoff_scope)
        tracked = None if submit_faults is None else submit_faults.get(fault_key)
        if tracked is None:
            return False
        if self._faults is None:
            submit_faults.pop(fault_key, None)
            return False
        ep_id, obs_rev, code, subject_key = tracked
        self._err_rev += 1
        resolved = self._faults.resolve(
            episode_id=ep_id,
            code=code,
            subject_key=subject_key,
            expected_observation_rev=obs_rev,
            source_revision=self._err_rev,
            resolved_at=self._utc(),
            resolution_reason=resolution_reason,
        )
        if resolved or not any(
            f.episode_id == ep_id and f.code == code and f.subject_key == subject_key for f in self._faults.active
        ):
            submit_faults.pop(fault_key, None)
        return resolved

    def _record_op_success(
        self, bk: _iso.BindingKey, op: _iso.OperationKind, *, backoff_scope: str | None = None
    ) -> None:
        self._arb.record_success(bk, op, backoff_scope=backoff_scope)
        self._resolve_submit_fault(bk, op, backoff_scope=backoff_scope)

    def _notify_external_submit_failure(self, req: _iso.PortRequest[Any], exc: Exception, errs: list[str]) -> None:
        ext_ids = getattr(self, "_external_req_ids", None)
        if ext_ids is not None:
            ext_ids.discard(req.request_id)
        on_ext_fail = getattr(self, "_on_external_submit_failure", None)
        if on_ext_fail is None:
            return
        try:
            on_ext_fail(req, exc)
        except Exception as cb_exc:  # noqa: BLE001 — callback failure must not abort dispatch or roster sync.
            label = f"external_submit_failure_cb:{req.operation_kind.value}"
            scope, _ = _supervision_backoff_policy(req.operation_kind, req.payload, external_owner=True)
            subject_key = _submit_fault_subject_key(req.binding_key, scope)
            before_len = len(errs)
            try:
                self._rec_err(errs, label, cb_exc, subject_key)
            except Exception:  # noqa: BLE001 — fault recording failure must never abort recovery.
                if len(errs) == before_len:
                    errs.append(f"{label}:{type(cb_exc).__name__}")

    def _enqueue_claim_reconcile_ref(self, ref: _ClaimRef) -> None:
        if ref.binding_key in self._st.bindings:
            reconcile_payload = _iso.ReconcileTxRequestPayload(
                mode="execution_reconcile",
                subject_kind=_k.TxSubjectKind.COMMIT_CLAIM,
                task_id=ref.task_id,
                original_tx_id=ref.tx_id,
                input_digest=ref.claim_digest,
                acquisition_id=ref.acquisition_id,
            )
            req = self._mk_req(ref.binding_key, _OP.RECONCILE_TX, reconcile_payload)
            self._claim_refs[req.request_id] = ref
            self.queue_port_request(req)

    def _enqueue_claim_reconcile(
        self, bk: _iso.BindingKey, req: _iso.PortRequest[Any], acq: _k.AcquisitionId, claim_rev: Any = None
    ) -> None:
        if bk in self._st.bindings and isinstance(pl := req.payload, _iso.CommitClaimRequestPayload):
            self._enqueue_claim_reconcile_ref(_ClaimRef(acq, pl.task_id, req.tx_id, pl.claim_digest, bk, claim_rev))

    def _admit(self, acq: Any, rev: Any, op: _ll.LocalCommitOp, bk: Any, rr: Any, **kw: Any) -> Any:
        st = self._st
        oid = kw.pop("op_id", None) or self._oid()
        dec = self._lane.admit_new_work(
            acq,
            rev,
            op=op,
            op_id=oid,
            owner_instance_id=st.instance_id,
            executor_epoch=st.executor_epoch,
            registry_revision=rr,
            binding_key=bk,
            **kw,
        )
        if not dec.admitted:
            self._latch_deg(dec.degraded_state)
            return None
        return oid if dec.enqueued else None

    def _enqueue_claim_observe(self, ref: _ClaimRef) -> None:
        if ref.binding_key in self._st.bindings and ref.expected_attempt_id is not None:
            obs = _iso.ObserveScopeStateRequestPayload(
                "attempt", task_id=ref.task_id, attempt_id=ref.expected_attempt_id
            )
            req = self._mk_req(ref.binding_key, _OP.OBSERVE_SCOPE_STATE, obs)
            self._claim_refs[req.request_id] = ref
            self.queue_port_request(req)

    def _dispatch_pending_tr(self, ptr: _PendingTr, now: float, errs: list[str] | None = None) -> bool:
        try:
            op = _ll.LocalCommitOp.apply_transition(
                ptr.acquisition_id, ptr.expected_rev, ptr.transition, capabilities=self._lcaps
            )
            ok = self._lane.submit(
                ptr.acquisition_id,
                ptr.expected_rev,
                op=op,
                op_id=ptr.op_id,
                owner_instance_id=self._st.instance_id,
                executor_epoch=self._st.executor_epoch,
                registry_revision=ptr.registry_revision,
                binding_key=ptr.binding_key,
                tx_id=ptr.tx_id,
                request_id=ptr.request_id,
                now_mono=now,
            )
        except Exception as exc:
            self._tr_retry_q.append(ptr)
            self._rec_err(errs if errs is not None else [], "tr_submit", exc, ptr.acquisition_id.value)
            return False
        if ok:
            self._pending_trs[(ptr.op_id, ptr.acquisition_id)] = ptr
            return True
        self._tr_retry_q.append(ptr)
        return False

    def _submit_tr(
        self,
        acq: Any,
        rev: Any,
        tr: Any,
        ev: _iso.PortEvent[Any],
        now: float,
        *,
        expected_pre_state: _m.LocalResponsibilityState | None = None,
        clear_reconcile_on_commit: bool = False,
    ) -> None:
        ptr = _PendingTr(
            self._oid(),
            acq,
            rev,
            tr,
            ev.binding_key,
            ev.registry_revision,
            ev.tx_id,
            ev.request_id,
            expected_pre_state,
            clear_reconcile_on_commit,
        )
        self._dispatch_pending_tr(ptr, now)

    def queue_claim_proposal(self, proposal: ClaimProposal) -> None:
        _req_type(proposal, ClaimProposal, "claim_proposal")
        self._claims.append(proposal)

    def queue_launch_ticket(self, ticket: _ex.LaunchTicket) -> None:
        _req_type(ticket, _ex.LaunchTicket, "launch_ticket")
        self._launches.append(ticket)

    def _enqueue_port_request(
        self, request: _iso.PortRequest[Any], *, intent: _iso.WorkIntent | None, external_owner: bool
    ) -> None:
        if not isinstance(request, _PR):
            raise _k.ValidationError("invalid_port_request", "Expected PortRequest.")
        c, op, bk = _iso.OPERATION_CONTRACTS[request.operation_kind], request.operation_kind, request.binding_key
        if c.requires_send_gate:
            raise _k.ValidationError("commit_claim_requires_send_gate", "Use queue_claim_proposal() for gated ops.")
        scope, _ = _supervision_backoff_policy(op, request.payload, external_owner=external_owner)
        wi = (
            replace(intent, backoff_scope=scope)
            if intent is not None
            else _wi(bk, c.default_service_class, op, op.value, op.value, request.deadline_mono, backoff_scope=scope)
        )
        self._port_q.append((wi, request))
        if external_owner:
            self._external_req_ids.add(request.request_id)

    def queue_port_request(self, request: _iso.PortRequest[Any], *, intent: _iso.WorkIntent | None = None) -> None:
        self._enqueue_port_request(request, intent=intent, external_owner=False)

    def queue_external_port_request(
        self, request: _iso.PortRequest[Any], *, intent: _iso.WorkIntent | None = None
    ) -> None:
        """Queue an externally owned ``PortRequest`` (e.g. ``AgentExecutionSyncSink``) through the arbiter."""
        self._enqueue_port_request(request, intent=intent, external_owner=True)

    def is_obligation_deferred(
        self, obligation_id: _k.OperationId, *, binding_key: _iso.BindingKey | None = None, now_mono: float
    ) -> bool:
        """Return True while repeated shared ``#11`` pulls for ``(binding_key, obligation_id)`` are suppressed."""
        now = _mono(now_mono)
        if binding_key is not None:
            return now < self._shared_cleanup_defer.get((binding_key, obligation_id), 0.0)
        return any(now < dl for (_, oid), dl in self._shared_cleanup_defer.items() if oid == obligation_id)

    def mark_renewal_unknown(self, binding_key: _iso.BindingKey, *, now_mono: float, reason: str = "unknown") -> None:
        """Mark renewal ``unknown`` with backoff without pinning the 64-item rotation cursor."""
        h = self._rhealth.setdefault(binding_key, RegistrationRenewalHealth(binding_key))
        h.status, h.blocking_reason, h.consecutive_failures = "unknown", reason, h.consecutive_failures + 1
        h.next_retry_mono = self._arb.record_failure(
            binding_key, _OP.VALIDATE_AND_RENEW_REGISTRATION, now_mono=_mono(now_mono)
        )

    def renewal_health(self, binding_key: _iso.BindingKey) -> RegistrationRenewalHealth | None:
        return self._rhealth.get(binding_key)

    def renewed_binding_keys(self) -> tuple[_iso.BindingKey, ...]:
        return tuple(bk for bk, h in self._rhealth.items() if h.status == "renewed")

    def snapshot_progression_summary(self, *, now_mono: float) -> tuple[int, int, tuple[SnapshotProgressionItem, ...]]:
        """Return ``(total, overdue_count, top_items)`` isolated per binding (worst-first Top 8)."""
        now, stale = _mono(now_mono), _STALE_MULT * self._st.loop_interval_s
        rows: list[SnapshotProgressionItem] = []
        for bk, track in self._snaps.items():
            elapsed = max(0.0, now - track.act_mono) if track.act_req and track.act_mono is not None else 0.0
            stage: Literal["idle", "started", "succeeded", "failed"] = (
                "started"
                if track.act_req
                else ("failed" if track.fails else ("succeeded" if track.last_ok else "idle"))
            )
            rows.append(
                SnapshotProgressionItem(
                    binding_key=bk,
                    publication_sequence=track.seq,
                    stage=stage,
                    request_id=track.act_req,
                    last_attempt_mono=track.last_try,
                    last_published_mono=track.last_ok,
                    consecutive_failures=track.fails,
                    worker_elapsed_seconds=elapsed,
                    effective_stale_after_seconds=stale,
                    overdue=track.overdue,
                    reason_code=track.reason,
                )
            )
        rows.sort(key=lambda it: (not it.overdue, -it.worker_elapsed_seconds, it.binding_key.project_id.value))
        return (len(rows), sum(it.overdue for it in rows), tuple(rows[:SNAPSHOT_TOP_ITEMS_LIMIT]))

    def current_authority_snapshot(self, bk: _iso.BindingKey) -> _iso.AuthoritySnapshot:
        """Build live ``AuthoritySnapshot`` for ``bk`` from ``ReactorState``."""
        e, st = self._st.bindings.get(bk), self._st
        rev = st.registry_revision or _k.Revision(0)
        return _iso.AuthoritySnapshot(st.instance_id, st.executor_epoch, rev, bk, bool(e and e.binding.enabled))

    def can_admit_borrow(self, lane: _m.Lane) -> bool:
        """Return True iff ALL enabled bindings hold valid two-stage primary emptiness proofs."""
        st, en = self._st, [e for e in self._st.bindings.values() if e.binding.enabled]
        if not en or not st.cold_census_complete or st.registry_revision is None or st.admission_degraded.active:
            return False
        need_cap = any(
            (p := e.primary_emptiness_proof) is not None
            and (p.min_aggregation_needed is not None or p.free_gpu_count is not None or p.free_cpu_count is not None)
            for e in en
        )
        free_gpu_count: int | None = None
        free_cpu_count: int | None = None
        if need_cap and self._ledger is not None:
            free_gpus, free_cpu_count = self.free_local_capacity()
            free_gpu_count = len(free_gpus)
        return all(
            primary_emptiness_proof_valid(
                e,
                registry_revision=st.registry_revision,
                local_wake_turn=st.local_wake_turn,
                lane=lane,
                free_gpu_count=free_gpu_count,
                free_cpu_count=free_cpu_count,
            )
            for e in en
        )

    def _ext_vram_key(self, ext: _m.ExternalVramSnapshot | None) -> str | None:
        if ext is None:
            return None
        mib = {str(k): v for k, v in sorted(ext.per_gpu_external_mib.items())}
        return _s.canonical_json_digest(
            {"m": ext.accounting_mode, "e": list(ext.excluded_idle_gpu_ids), "g": mib, "s": ext.status}
        )

    def _issue_borrow(self, prop: ClaimProposal, now: float) -> _m.BorrowGrant | None:
        r, rev = prop.reserve_request, self._st.registry_revision
        if rev is None or not self.can_admit_borrow(r.lane):
            return None
        dig = prop.borrow_capacity_digest
        if dig is None:
            ckey = self._ext_vram_key(r.external_vram)
            dig = self._tick_cap_cache.get(ckey)
            if dig is None:
                if self._ledger is None:
                    return None
                dig = self._ledger.capacity_digest_readonly(r.external_vram)
                self._tick_cap_cache[ckey] = dig
        expires = max(self._mono(), now) + prop.borrow_grant_ttl_s
        grant = _m.BorrowGrant(
            grant_id=f"bg-{secrets.token_hex(8)}",
            project_id=prop.binding_key.project_id,
            task_id=r.task_id,
            capacity_digest=dig,
            registry_revision=rev,
            expires_mono=expires,
            lane=r.lane,
            gpu_ids=r.gpu_ids,
            cpu_slots=r.cpu_slots,
        )
        self._st.active_borrow_grants[r.lane] = grant
        return grant

    def _proposal_matches_binding(self, prop: ClaimProposal, entry: _st.BindingRuntimeState, rev: _k.Revision) -> bool:
        rr, bk, b = prop.reserve_request, prop.binding_key, entry.binding
        l_rt = self._ledger._runtime_id
        return (
            _same_root(rr.shared_root, b.shared_root)
            and rr.machine_name == b.machine_name
            and (self._mach is None or rr.machine_name == self._mach)
            and bk.runtime_id == b.runtime_id
            and (l_rt is None or b.runtime_id == l_rt)
            and (rr.project_id, rr.binding_generation, rr.expected_registry_revision)
            == (bk.project_id, bk.binding_gen, rev)
        )

    def _has_conflicting_primary(self, borrow: ClaimProposal) -> bool:
        brr = borrow.reserve_request
        pending = (p.reserve_request for p in (*self._claims, *self._reserves.values()))
        return any(rr.admission_role == "primary" and _claims_conflict(rr, brr) for rr in pending)

    def _has_inflight_capacity_mutation(self) -> bool:
        return bool(
            self._reserves
            or self._gates
            or self._gate_recover_q
            or self._gate_retry_q
            or self._pending_trs
            or self._tr_retry_q
        )

    def _verify_durable_record(
        self,
        rec: _m.LocalResponsibilityRecord | None,
        *,
        expected_state: _m.LocalResponsibilityState,
        bk: _iso.BindingKey,
        task_id: _k.TaskId,
        machine_name: _k.MachineName | None = None,
        tx_id: _k.TxId | None = None,
        binding: _m.ProjectBinding | None = None,
        shared_root: str | None = None,
        payload: _iso.CommitClaimRequestPayload | None = None,
    ) -> bool:
        if rec is None or rec.state is not expected_state:
            return False
        ident, res, l_rt = rec.identity, rec.resources, self._ledger._runtime_id
        if (ident.project_id, ident.binding_generation, ident.task_id) != (bk.project_id, bk.binding_gen, task_id):
            return False
        if ident.runtime_id != bk.runtime_id or (l_rt is not None and ident.runtime_id != l_rt):
            return False
        if machine_name is not None and ident.machine_name != machine_name:
            return False
        if binding is not None and (
            ident.runtime_id != binding.runtime_id
            or ident.machine_name != binding.machine_name
            or not _same_root(ident.shared_root, binding.shared_root)
        ):
            return False
        if shared_root is not None and not _same_root(shared_root, ident.shared_root):
            return False
        if tx_id is not None and rec.send_gate.tx_id != tx_id:
            return False
        if payload is not None:
            if payload.machine_name != ident.machine_name or res.lane != payload.lane:
                return False
            if payload.lane == "gpu":
                return (res.gpu_ids or ()) == payload.gpu_ids and payload.cpu_count == 0
            return (res.cpu_slots or 0) == payload.cpu_count and not payload.gpu_ids
        return True

    def _validate_gate_request(
        self, req: _iso.PortRequest[Any], acq: _k.AcquisitionId, bk: Any, tid: Any, mach: Any
    ) -> None:
        if not isinstance(req, _PR) or not isinstance(pl := req.payload, _iso.CommitClaimRequestPayload):
            raise _k.ValidationError("invalid_commit_claim_payload", "Expected PortRequest[CommitClaimRequestPayload].")
        entry = self._st.bindings.get(req.binding_key)
        if entry is None:
            raise _k.ValidationError("unknown_binding_key", "binding_key not in ReactorState.")
        rec = self._ledger.get_responsibility(acq)
        want_mach = self._mach
        checks = (
            (pl.acquisition_id != acq, "acquisition_id_mismatch", "request.payload.acquisition_id != acquisition_id."),
            (bk is not None and req.binding_key != bk, "binding_key_mismatch", "request.binding_key mismatch."),
            (tid is not None and pl.task_id != tid, "task_id_mismatch", "request.payload.task_id mismatch."),
            (mach is not None and pl.machine_name != mach, "machine_name_mismatch", "request.machine_name mismatch."),
            (want_mach is not None and pl.machine_name != want_mach, "machine_name_mismatch", "machine mismatch."),
            (
                not self._verify_durable_record(
                    rec,
                    expected_state=_m.LocalResponsibilityState.RESERVED_UNSENT,
                    bk=req.binding_key,
                    task_id=pl.task_id,
                    machine_name=want_mach,
                    binding=entry.binding,
                    shared_root=req.canonical_shared_root,
                    payload=pl,
                ),
                "durable_reservation_mismatch",
                "durable RESERVED_UNSENT record does not match gate request identity or allocation.",
            ),
        )
        for bad, code, msg in checks:
            if bad:
                raise _k.ValidationError(code, msg)

    def _submit_existing_gate(self, pend: PendingSendGate) -> _k.OperationId | None:
        spec = pend.spec
        op = _ll.LocalCommitOp.commit_send_gate(
            spec.acquisition_id,
            spec.expected_rev,
            capabilities=self._lcaps,
            epoch=spec.executor_epoch,
            tx_id=spec.tx_id,
            request_id=spec.request_id,
        )
        oid = self._admit(
            spec.acquisition_id,
            spec.expected_rev,
            op,
            spec.binding_key,
            spec.registry_revision,
            op_id=pend.op_id,
            tx_id=spec.tx_id,
            request_id=spec.request_id,
        )
        if oid is not None:
            self._gates[(oid, spec.acquisition_id)] = pend
        return oid

    def prepare_and_submit_send_gate(
        self,
        request: _iso.PortRequest[Any],
        *,
        acquisition_id: _k.AcquisitionId,
        expected_rev: _k.ExpectedRevision,
        binding_key: _iso.BindingKey | None = None,
        task_id: _k.TaskId | None = None,
        machine_name: _k.MachineName | None = None,
        now_mono: float | None = None,
        work_intent: _iso.WorkIntent | None = None,
    ) -> _k.OperationId | None:
        """Prepare ``PendingGateSpec`` and submit ``commit_send_gate`` (retaining on degraded lane)."""
        self._validate_gate_request(request, acquisition_id, binding_key, task_id, machine_name)
        st = self._st
        spec = self._gate.prepare_gate_spec(
            request,
            acquisition_id=acquisition_id,
            expected_rev=expected_rev,
            executor_epoch=st.executor_epoch,
            owner_instance_id=st.instance_id,
        )
        norm_intent = None if work_intent is None else replace(work_intent, backoff_scope=None)
        pend = PendingSendGate(self._oid(), spec, request, norm_intent)
        if self._is_deg():
            self._gate_retry_q.append(pend)
            return None
        if (oid := self._submit_existing_gate(pend)) is None:
            self._gate_retry_q.append(pend)
        return oid

    def _submit_claim(self, prop: ClaimProposal, now: float) -> tuple[bool, bool]:
        if self._is_deg() or (entry := self._st.bindings.get(prop.binding_key)) is None or not entry.binding.enabled:
            return (False, False)
        if (rev := self._st.registry_revision) is None:
            return (False, False)
        if not self._proposal_matches_binding(prop, entry, rev):
            acq_bad = prop.reserve_request.acquisition_id or self._aid()
            self._fence_stale(acq_bad, self._tx(), self._rid(), "proposal_identity_mismatch")
            return (False, False)
        is_b = prop.reserve_request.admission_role == "borrow"
        grant = self._issue_borrow(prop, now) if is_b else None
        if is_b and grant is None:
            return (False, False)
        rr = prop.reserve_request
        if rr.lane == "gpu" and self._available_gpus is None:
            probe = self._fresh_gpu_probe(now)
            if probe is not None and probe.is_unknown:
                return (False, False)
        acq = rr.acquisition_id or self._aid()
        rr = rr if rr.acquisition_id is not None else replace(rr, acquisition_id=acq)
        op = _ll.LocalCommitOp.reserve_provisional(rr, capabilities=self._lcaps, borrow_grant=grant)
        if (oid := self._admit(acq, None, op, prop.binding_key, rev)) is None:
            if grant is not None:
                self._st.active_borrow_grants.pop(rr.lane, None)
            return (False, False)
        self._reserves[(oid, acq)] = replace(prop, reserve_request=rr)
        return (True, grant is not None)

    def _fence_stale(self, acq: _k.AcquisitionId, tx: _k.TxId, req: _k.RequestId, detail: str, dec: Any = None) -> None:
        self._st.admission_degraded.stale_completion_count += 1
        self._counts.stale_completions_fenced += 1
        ref = _tm.agent_reason(_AR.LOCAL_COMMIT_STALE_COMPLETION)
        self.stale_gate_completions.append(dec or _iso.StaleGateCompletion(acq, tx, req, ref, True, detail))
        if self._faults is not None:
            det = {"request_id": req.value, "tx_id": tx.value, "detail": detail}
            rev = self._st.admission_degraded.stale_completion_count
            self._faults.record(
                code=_AR.LOCAL_COMMIT_STALE_COMPLETION,
                subject_key=acq.value,
                source_revision=rev,
                observed_at=self._utc(),
                details=det,
            )

    def ingest_local_completion(self, completion: _ll.LocalCommitCompletion, *, now_mono: float | None = None) -> bool:
        """Consume a reactor-drained local completion owned by ``DispatchCoordinator``."""
        _mono(now_mono)
        key = (completion.op_id, completion.commit_key)
        if type(completion.commit_key) is not _k.AcquisitionId:
            return False
        if completion.kind is _LCK.RESERVE_PROVISIONAL and (p := self._reserves.pop(key, None)) is not None:
            if completion.outcome == "committed":
                self._tick_cap_cache.clear()
            self._on_reserve_done(completion.commit_key, p, completion)
            return True
        if completion.kind is _LCK.COMMIT_SEND_GATE and (g := self._gates.pop(key, None)) is not None:
            self._on_gate_done(g, completion)
            return True
        if completion.kind is _LCK.APPLY_TRANSITION and (ptr := self._pending_trs.pop(key, None)) is not None:
            self._on_tr_done(ptr, completion)
            return True
        if completion.outcome == "committed" and completion.kind in (
            _LCK.RELEASE_UNPREPARED_OFFER,
            _LCK.APPLY_TRANSITION,
        ):
            self._tick_cap_cache.clear()
        return False

    def _on_tr_done(self, ptr: _PendingTr, comp: _ll.LocalCommitCompletion) -> None:
        if comp.outcome == "committed":
            self._tick_cap_cache.clear()
            if ptr.clear_reconcile_on_commit:
                self.pending_committed_claim_reconciles.pop(ptr.acquisition_id, None)
            if isinstance(ptr.transition, _mr.SettleTombstonedMayHaveSent):
                self.pending_tombstone_verifications.pop(ptr.acquisition_id, None)
                return
            if isinstance(ptr.transition, _m.MarkClaimCommitted) and self.can_observe_candidates():
                self._enqueue_authorize_launch(ptr.acquisition_id, ptr.binding_key)
            elif isinstance(ptr.transition, _m.MarkLaunchAuthorized) and self.can_observe_candidates():
                self._enqueue_launch_ticket(ptr.acquisition_id, ptr.transition.launch_id)
            return
        if comp.outcome == "busy_yield":
            self._tr_retry_q.append(ptr)
            return
        if comp.outcome == "rejected" and isinstance(comp.payload, _m.TransitionNotFound):
            if isinstance(ptr.transition, _m.MarkClaimCommitted):
                self._rec_err([], "tr_missing_after_claim_commit", RuntimeError("missing"), ptr.acquisition_id.value)
            return
        if comp.outcome in ("conflict", "error"):
            try:
                rec = self._ledger.get_responsibility(ptr.acquisition_id)
            except Exception as exc:
                self._tr_retry_q.append(ptr)
                self._rec_err([], "tr_read", exc, ptr.acquisition_id.value)
                return
            if (
                isinstance(ptr.transition, (_m.MarkClaimProvenNoEffect, _mr.SettleTombstonedMayHaveSent))
                and rec is None
            ):
                if isinstance(ptr.transition, _mr.SettleTombstonedMayHaveSent):
                    self.pending_tombstone_verifications.pop(ptr.acquisition_id, None)
                return
            if isinstance(ptr.transition, _m.MarkClaimCommitted):
                if rec is None:
                    self._rec_err(
                        [], "tr_missing_after_claim_commit", RuntimeError("missing"), ptr.acquisition_id.value
                    )
                    return
                if rec.state not in (
                    _m.LocalResponsibilityState.MAY_HAVE_SENT,
                    _m.LocalResponsibilityState.RESERVED_UNSENT,
                ):
                    if (
                        rec.identity.attempt_id == ptr.transition.attempt_id
                        and rec.identity.fencing_token == ptr.transition.fencing_token
                    ):
                        if ptr.clear_reconcile_on_commit:
                            self.pending_committed_claim_reconciles.pop(ptr.acquisition_id, None)
                    else:
                        self._rec_err(
                            [], "tr_contradictory_claim_state", RuntimeError("mismatch"), ptr.acquisition_id.value
                        )
                    return
            elif rec is None:
                return
            want = ptr.expected_pre_state or (
                _m.LocalResponsibilityState.MAY_HAVE_SENT
                if isinstance(ptr.transition, (_m.MarkClaimProvenNoEffect, _m.MarkClaimCommitted))
                else None
            )
            if want is not None and rec.state is want:
                self._tr_retry_q.append(
                    replace(ptr, op_id=self._oid(), expected_rev=_k.ExpectedRevision(_k.Revision(rec.rev)))
                )
            elif ptr.clear_reconcile_on_commit:
                self._rec_err([], "tr_unexpected_claim_state", RuntimeError(rec.state.value), ptr.acquisition_id.value)

    def _on_reserve_done(self, acq: _k.AcquisitionId, prop: ClaimProposal, comp: _ll.LocalCommitCompletion) -> None:
        if comp.outcome == "busy_yield":
            self._claims.appendleft(prop)
            return
        if (
            comp.outcome == "rejected"
            and prop.reserve_request.admission_role == "borrow"
            and comp.reason is not None
            and comp.reason.code == "borrow_grant_invalid"
            and self._borrow_retries.get(acq, 0) < 1
        ):
            self._borrow_retries[acq] = self._borrow_retries.get(acq, 0) + 1
            self._tick_cap_cache.clear()
            self._claims.appendleft(replace(prop, borrow_capacity_digest=None))
            return
        self._borrow_retries.pop(acq, None)
        if isinstance(comp.payload, _m.WaitingForIdleExit):
            self.idle_preemption_requests_total += 1
            self._counts.idle_preemption_requests += 1
            if self._on_preempt is not None:
                self._on_preempt(comp.payload)
            return
        if comp.outcome != "committed" or not isinstance(comp.payload, _m.ReservedProvisional):
            return
        cur = None if comp.binding_key is None else self.current_authority_snapshot(comp.binding_key)
        got = None if cur is None else (cur.owner_instance_id, cur.executor_epoch, cur.registry_revision)
        want = (comp.owner_instance_id, comp.executor_epoch, comp.registry_revision)
        if cur is None or not cur.binding_enabled or comp.binding_key != prop.binding_key or got != want:
            rec, rr = comp.payload.record, prop.reserve_request
            match = _m.ReservationMatch(
                project_id=rr.project_id,
                binding_generation=rr.binding_generation,
                task_id=rr.task_id,
                lane=rr.lane,
                gpu_ids=rr.gpu_ids,
                cpu_slots=rr.cpu_slots,
            )
            op = _ll.LocalCommitOp.release_unprepared_offer(
                rec.acquisition_id,
                _k.ExpectedRevision(_k.Revision(rec.rev)),
                capabilities=self._lcaps,
                expected=match,
            )
            try:
                self._lane.submit(
                    rec.acquisition_id,
                    _k.ExpectedRevision(_k.Revision(rec.rev)),
                    op=op,
                    op_id=self._oid(),
                    owner_instance_id=self._st.instance_id,
                    executor_epoch=self._st.executor_epoch,
                    registry_revision=comp.registry_revision,
                    binding_key=prop.binding_key,
                    tx_id=self._tx(),
                    request_id=self._rid(),
                    now_mono=self._mono(),
                )
            except Exception as exc:
                self._rec_err([], "release_unprepared_offer_submit", exc, rec.acquisition_id.value)
            self._fence_stale(acq, self._tx(), self._rid(), "authority_changed_after_reserve")
            return
        if prop.binding_key in self._st.bindings:
            rec, rr = comp.payload.record, prop.reserve_request
            claim_payload = _iso.CommitClaimRequestPayload(
                task_id=rr.task_id,
                acquisition_id=rec.acquisition_id,
                machine_name=rr.machine_name,
                lane=rr.lane,
                expected_task_rev=prop.expected_task_rev,
                claim_digest=prop.claim_digest,
                gpu_ids=rr.gpu_ids or (),
                cpu_count=rr.cpu_slots or 0,
                admitted_as_borrow=rr.admitted_as_borrow,
                expected_group_worker_set_epoch=rr.group_worker_set_epoch,
                expected_worker_state_epoch=rr.worker_state_epoch,
            )
            req = self._mk_req(prop.binding_key, _OP.COMMIT_CLAIM, claim_payload)
            rev = _k.ExpectedRevision(_k.Revision(rec.rev))
            sp = _iso.PendingGateSpec(
                acquisition_id=rec.acquisition_id,
                expected_rev=rev,
                tx_id=req.tx_id,
                request_id=req.request_id,
                executor_epoch=comp.executor_epoch,
                registry_revision=comp.registry_revision,
                binding_key=prop.binding_key,
                owner_instance_id=comp.owner_instance_id,
            )
            pend = PendingSendGate(self._oid(), sp, req)
            try:
                self._validate_gate_request(req, rec.acquisition_id, prop.binding_key, rr.task_id, rr.machine_name)
            except (_m.ResponsibilityTransitionError, _s.StorageError, OSError) as exc:
                self._rec_err([], "reserve_gate_read", exc, rec.acquisition_id.value)
                self._gate_retry_q.append(pend)
                return
            if self._is_deg() or self._submit_existing_gate(pend) is None:
                self._gate_retry_q.append(pend)

    def _recover_ambiguous_gate(self, pend: PendingSendGate, errs: list[str]) -> None:
        sp = pend.spec
        try:
            rec = self._ledger.get_responsibility(sp.acquisition_id)
        except Exception as exc:
            self._rec_err(errs, "gate_error_read", exc, sp.acquisition_id.value)
            self._gate_recover_q.append(pend)
            return
        if rec is not None and rec.state is _m.LocalResponsibilityState.RESERVED_UNSENT:
            self._rec_err(errs, "gate_error_retry", RuntimeError("reserved_unsent"), sp.acquisition_id.value)
            upd_sp = replace(sp, expected_rev=_k.ExpectedRevision(_k.Revision(rec.rev)))
            self._gate_retry_q.append(replace(pend, op_id=self._oid(), spec=upd_sp))
            return
        if (
            rec is not None
            and rec.state is _m.LocalResponsibilityState.MAY_HAVE_SENT
            and rec.send_gate is not None
            and rec.send_gate.tx_id == sp.tx_id
        ):
            self._rec_err(errs, "gate_error_reconcile", RuntimeError("may_have_sent"), sp.acquisition_id.value)
            crev = _k.ExpectedRevision(_k.Revision(rec.rev))
            self._enqueue_claim_reconcile(sp.binding_key, pend.request, sp.acquisition_id, claim_rev=crev)
            return
        self._rec_err(errs, "gate_error_unexpected_state", RuntimeError("mismatch"), sp.acquisition_id.value)

    def _on_gate_done(self, pend: PendingSendGate, comp: _ll.LocalCommitCompletion) -> None:
        sp = pend.spec
        is_cutoff = (
            comp.outcome == "rejected"
            and comp.new_rev is None
            and comp.payload is None
            and comp.reason is not None
            and comp.reason.code == _AR.LOCAL_COMMIT_LANE_STALLED.value
        )
        if comp.outcome == "busy_yield" or is_cutoff:
            self._gate_retry_q.append(pend)
            return
        if comp.outcome == "error":
            self._recover_ambiguous_gate(pend, [])
            return
        if comp.outcome != "committed" or not isinstance(comp.payload, _m.SendGateCommitted):
            return
        if comp.binding_key is None or comp.tx_id is None or comp.request_id is None:
            tx_id, req_id = comp.tx_id or sp.tx_id, comp.request_id or sp.request_id
            self._fence_stale(sp.acquisition_id, tx_id, req_id, "gate_completion_missing_identity")
            return
        rev = _k.Revision(comp.payload.record.rev)
        tkt = _iso.SendGateTicket(
            acquisition_id=sp.acquisition_id,
            committed_rev=rev,
            tx_id=comp.tx_id,
            request_id=comp.request_id,
            executor_epoch=comp.executor_epoch,
            registry_revision=comp.registry_revision,
            binding_key=comp.binding_key,
            op_id=comp.op_id,
            owner_instance_id=comp.owner_instance_id,
        )
        dec = self._gate.verify_and_admit(tkt, self.current_authority_snapshot(comp.binding_key), pend.request)
        if isinstance(dec, _iso.StaleGateCompletion):
            self._fence_stale(dec.acquisition_id, dec.tx_id, dec.request_id, dec.detail, dec)
            return
        self._ready_gates[(comp.op_id, sp.acquisition_id)] = (pend, tkt)

    def ingest_port_event(self, event: _iso.PortEvent[Any], *, now_mono: float | None = None) -> bool:
        """Consume a reactor-polled ``PortEvent`` owned by ``DispatchCoordinator``."""
        now, meta = _mono(now_mono), self._inflight.pop(event.request_id, None)
        if meta is None:
            return False
        op = event.operation_kind
        if getattr(meta, "external_owner", False):
            self._external_req_ids.discard(event.request_id)
            b_scope, b_cap = _supervision_backoff_policy(op, meta.req.payload, external_owner=True)
            if (
                event.authority_status is _AU.CURRENT
                and _has_valid_response_payload(event)
                and event.effect_status in (_EF.COMMITTED, _EF.PROVEN_NO_EFFECT)
            ):
                self._record_op_success(event.binding_key, op, backoff_scope=b_scope)
            elif event.effect_status is _EF.UNKNOWN or (
                event.authority_status is _AU.CURRENT and not _has_valid_response_payload(event)
            ):
                self._arb.record_failure(event.binding_key, op, now_mono=now, backoff_scope=b_scope, cap_seconds=b_cap)
            return False
        if op is _OP.VALIDATE_AND_RENEW_REGISTRATION:
            self._on_renewal(event, now)
        elif op is _OP.PUBLISH_MACHINE_SNAPSHOT:
            self._on_snapshot(event, now)
        elif op is _OP.ADVANCE_OBLIGATION_STEP:
            self._on_obligation(event, meta, now)
        elif op is _OP.COMMIT_CLAIM:
            self._on_claim(event, meta, now)
        elif op is _OP.RECONCILE_TX:
            self._on_reconcile(event, meta, now)
        elif op is _OP.OBSERVE_SCOPE_STATE:
            self._on_observe(event, meta, now)
        elif op is _OP.OBSERVE_CANDIDATES:
            self._on_observe_candidates(event, meta, now)
        elif op is _OP.AUTHORIZE_LAUNCH:
            self._on_authorize_launch(event, meta, now)
        elif op is _OP.PUBLISH_PROGRESS:
            self._on_progress(event, meta, now)
        elif (
            event.authority_status is _AU.CURRENT
            and _has_valid_response_payload(event)
            and event.effect_status in (_EF.COMMITTED, _EF.PROVEN_NO_EFFECT)
        ):
            self._record_op_success(event.binding_key, op)
        elif event.effect_status is _EF.UNKNOWN or (
            event.authority_status is _AU.CURRENT and not _has_valid_response_payload(event)
        ):
            self._arb.record_failure(event.binding_key, op, now_mono=now)
        return True

    def _on_renewal(self, ev: _iso.PortEvent[Any], now: float) -> None:
        if ev.binding_key not in self._st.bindings:
            return
        h = self._rhealth.setdefault(ev.binding_key, RegistrationRenewalHealth(ev.binding_key))
        if _ok_ev(ev, _iso.ValidateAndRenewRegistrationResponsePayload) and ev.payload.eligible is True:
            h.status, h.last_renewed_mono, h.consecutive_failures = "renewed", now, 0
            h.next_retry_mono, h.blocking_reason = 0.0, None
            self._record_op_success(ev.binding_key, ev.operation_kind)
            self._renewed.append(ev.binding_key)
            return
        h.status = "unknown" if ev.effect_status is _EF.UNKNOWN else "backed_off"
        h.consecutive_failures, h.blocking_reason = h.consecutive_failures + 1, _ev_reason(ev)
        h.next_retry_mono = self._arb.record_failure(ev.binding_key, ev.operation_kind, now_mono=now)

    def _on_snapshot(self, ev: _iso.PortEvent[Any], now: float) -> None:
        bk = ev.binding_key
        e = self._st.bindings.get(bk)
        if e is None:
            return
        tr = self._snaps.setdefault(bk, _SnapTrack())
        if tr.act_req == ev.request_id:
            tr.act_req = tr.act_mono = tr.act_seq = None
        if not _ok_ev(ev, _iso.PublishMachineSnapshotResponsePayload):
            tr.fails, tr.reason = tr.fails + 1, _ev_reason(ev)
            tr.due = self._arb.record_failure(bk, ev.operation_kind, now_mono=now)
            return
        next_due = now if tr.dirty else now + self._st.loop_interval_s
        tr.fails, tr.last_ok, tr.reason, tr.due, tr.dirty = 0, now, None, next_due, False
        if e is not None:
            e.snapshot_instance_id = self._st.instance_id
        self._record_op_success(bk, ev.operation_kind)
        done = tr.ep_id is None
        if not done and self._faults is not None and tr.ep_id is not None:
            subject_key = f"{bk.project_id.value}:{bk.binding_gen.value}"
            seq = ev.payload.accepted_snapshot_seq.value
            if done := self._faults.resolve(
                episode_id=tr.ep_id,
                code=_AR.PROJECT_SNAPSHOT_OVERDUE,
                expected_observation_rev=tr.ep_rev,
                subject_key=subject_key,
                source_revision=seq,
                resolved_at=self._utc(),
            ):
                tr.ep_id, tr.ep_rev = None, 0
        if done:
            tr.overdue = False
            if e is not None:
                e.snapshot_overdue = False

    def get_outbox_continuation(self, binding_key: _iso.BindingKey) -> str | None:
        """Return the cached bounded outbox continuation JSON string for ``binding_key``."""
        return self._outbox_continuations.get(binding_key)

    def _on_obligation(self, ev: _iso.PortEvent[Any], meta: _PortMeta, now: float) -> None:
        ak = self._ack_keys.pop(ev.request_id, meta.ack_key)
        p = None if ak is None else self._st.pending_local_cleanups.get(ak)
        cur_ok = ev.authority_status is _AU.CURRENT
        ack_verified = False
        if p is not None:
            ack_verified = cur_ok and (
                ev.effect_status is _EF.COMMITTED
                or (
                    ev.effect_status is _EF.PROVEN_NO_EFFECT
                    and isinstance(ev.payload, _iso.AdvanceObligationStepResponsePayload)
                    and ev.payload.progress_scope is _k.ProgressScope.SHARED
                )
            )
            if ack_verified:
                p.stage = "ack_committed_retiring"
                p.defer_until_mono = 0.0
                self._synthetic_cleanups.discard(ak)
                self._counts.local_cleanups_acked += 1
            elif ak in self._synthetic_cleanups:
                self._st.pending_local_cleanups.pop(ak, None)
                self._dom_acks.pop(ak, None)
                self._synthetic_cleanups.discard(ak)
                skey = (ak.binding_key, ak.obligation_id)
                self._shared_cleanup_defer.pop(skey, None)
                self._synthetic_cleanup_defer[skey] = max(
                    self._synthetic_cleanup_defer.get(skey, 0.0), now + self._defer_s
                )
            else:
                p.stage, p.retry_count, p.last_error = "receipt_committed", p.retry_count + 1, ev.reason
                p.defer_until_mono = now + self._defer_s
        if not cur_ok or not isinstance(pl := ev.payload, _iso.AdvanceObligationStepResponsePayload):
            if ev.effect_status is _EF.UNKNOWN or (
                cur_ok and not isinstance(ev.payload, _iso.AdvanceObligationStepResponsePayload)
            ):
                self._arb.record_failure(ev.binding_key, ev.operation_kind, now_mono=now)
            return
        if ev.effect_status in (_EF.COMMITTED, _EF.PROVEN_NO_EFFECT) and (p is None or ack_verified):
            self._record_op_success(ev.binding_key, ev.operation_kind)
        elif ev.effect_status is _EF.UNKNOWN:
            self._arb.record_failure(ev.binding_key, ev.operation_kind, now_mono=now)
        cont = pl.outbox_continuation
        if type(cont) is str and cont:
            self._outbox_continuations[ev.binding_key] = cont
        else:
            self._outbox_continuations.pop(ev.binding_key, None)
        if (e := self._st.bindings.get(ev.binding_key)) is not None:
            locally_blocked = obligation_is_locally_blocked(pl)
            e.outbox_tail_confirmed = not pl.more and not locally_blocked
            e.pending_obligations_blocking_idle = locally_blocked
            obs_rev = pl.outbox_revision
            if e.outbox_tail_confirmed and type(obs_rev) is int:
                e.outbox_revision = obs_rev
            elif not e.outbox_tail_confirmed:
                e.outbox_revision = None
        if pl.wait_scope is _k.WaitScope.LOCAL_BLOCKER and pl.local_cleanup_intent is not None:
            self._dedup_cleanup(ev.binding_key, pl.local_cleanup_intent, now)

    def _on_claim(self, ev: _iso.PortEvent[Any], meta: _PortMeta, now: float) -> None:
        acq, rev, p, op = meta.acq_id, meta.claim_rev, ev.payload, ev.operation_kind
        orig_pl = meta.req.payload if isinstance(meta.req.payload, _iso.CommitClaimRequestPayload) else None
        if ev.authority_status is not _AU.CURRENT:
            if acq is not None:
                self._enqueue_claim_reconcile(ev.binding_key, meta.req, acq, claim_rev=rev)
            return
        if acq is not None and ev.tx_id is not None and ev.tx_id != meta.req.tx_id:
            self._fence_stale(acq, ev.tx_id, ev.request_id, "claim_response_tx_id_mismatch")
            self._enqueue_claim_reconcile(ev.binding_key, meta.req, acq, claim_rev=rev)
            return
        if acq is not None and rev is not None and isinstance(p, _iso.CommitClaimResponsePayload):
            id_ok = p.acquisition_id == acq and orig_pl is not None and p.task_id == orig_pl.task_id
            if not id_ok or (
                p.attempt_id is not None and orig_pl is not None and p.attempt_id.task_id != orig_pl.task_id
            ):
                self._fence_stale(acq, ev.tx_id, ev.request_id, "claim_response_identity_mismatch")
                self._enqueue_claim_reconcile(ev.binding_key, meta.req, acq, claim_rev=rev)
                return
            if ev.effect_status is _EF.COMMITTED and p.decision is _TD.COMMITTED and p.attempt_id and p.fencing_token:
                self._record_op_success(ev.binding_key, op)
                if p.task_rev is not None:
                    self._claimed_task_revs[acq] = p.task_rev
                tr = _m.MarkClaimCommitted(p.attempt_id, p.attempt_id.attempt_number, p.fencing_token, ev.tx_id)
                pre = _m.LocalResponsibilityState.MAY_HAVE_SENT
                return self._submit_tr(acq, rev, tr, ev, now, expected_pre_state=pre)
            if ev.effect_status is _EF.PROVEN_NO_EFFECT and p.decision is _TD.SEALED_REJECTED and p.attempt_id is None:
                self._record_op_success(ev.binding_key, op)
                proof = {"decision": p.decision.value, "request_id": ev.request_id.value, "task_id": p.task_id.value}
                pre = _m.LocalResponsibilityState.MAY_HAVE_SENT
                return self._submit_tr(
                    acq, rev, _m.MarkClaimProvenNoEffect(ev.tx_id, proof), ev, now, expected_pre_state=pre
                )
            if p.decision is _TD.TASK_CLEANED:
                self._record_op_success(ev.binding_key, op)
                self._record_tombstone_hold(acq, orig_pl.task_id, ev.tx_id, orig_pl.claim_digest)
                self._enqueue_claim_reconcile(ev.binding_key, meta.req, acq, claim_rev=rev)
                return
        if acq is not None:
            if ev.effect_status in (_EF.UNKNOWN, _EF.PARTIAL):
                self._arb.record_failure(ev.binding_key, op, now_mono=now)
            self._enqueue_claim_reconcile(ev.binding_key, meta.req, acq, claim_rev=rev)

    def _queue_pending_auth(self, pending: _PendingAuth) -> None:
        if pending.binding_key not in self._st.bindings:
            return
        pl = _iso.AuthorizeLaunchRequestPayload(
            task_id=pending.task_id,
            attempt_id=pending.attempt_id,
            fencing_token=pending.fencing_token,
            launch_id=pending.launch_id,
            acquisition_id=pending.acquisition_id,
            expected_task_rev=pending.expected_task_rev,
            authorization_digest=pending.authorization_digest,
        )
        req = replace(self._mk_req(pending.binding_key, _OP.AUTHORIZE_LAUNCH, pl), tx_id=pending.tx_id)
        self._auth_metas[req.request_id] = (pending.acquisition_id, pending.expected_local_rev)
        self.queue_port_request(req)

    def _enqueue_authorize_launch(self, acq: _k.AcquisitionId, bk: _iso.BindingKey) -> None:
        if bk not in self._st.bindings:
            return
        existing = self._pending_auths.get(acq)
        if existing is not None:
            self._queue_pending_auth(existing)
            return
        try:
            rec = self._ledger.get_responsibility(acq)
        except Exception:
            return
        if (
            rec is None
            or rec.state is not _m.LocalResponsibilityState.AUTH_PENDING
            or rec.identity.attempt_id is None
            or rec.identity.fencing_token is None
        ):
            return
        task_rev = self._claimed_task_revs.pop(acq, None)
        if task_rev is None:
            # Reconciled claim lacked cached task_rev: observe authoritative attempt to recover it.
            self._awaiting_auth_rev[acq] = bk
            self._enqueue_claim_observe(
                _ClaimRef(
                    acquisition_id=acq,
                    task_id=rec.identity.task_id,
                    tx_id=rec.send_gate.tx_id or self._tx(),
                    claim_digest=_k.Digest("0" * 64),
                    binding_key=bk,
                    expected_attempt_id=rec.identity.attempt_id,
                    expected_fencing_token=rec.identity.fencing_token,
                )
            )
            return
        launch_id = _k.LaunchId(f"lnch-{secrets.token_hex(12)}")
        auth_tx_id = self._tx()
        auth_digest = _k.Digest(
            _s.canonical_json_digest(
                {
                    "task_id": rec.identity.task_id.value,
                    "attempt_id": rec.identity.attempt_id.value,
                    "fencing_token": rec.identity.fencing_token.value,
                    "launch_id": launch_id.value,
                    "acquisition_id": acq.value,
                    "expected_task_rev": task_rev.value,
                }
            )
        )
        pending = _PendingAuth(
            acquisition_id=acq,
            binding_key=bk,
            task_id=rec.identity.task_id,
            attempt_id=rec.identity.attempt_id,
            fencing_token=rec.identity.fencing_token,
            launch_id=launch_id,
            tx_id=auth_tx_id,
            expected_task_rev=_k.ExpectedRevision(task_rev),
            authorization_digest=auth_digest,
            expected_local_rev=_k.ExpectedRevision(_k.Revision(rec.rev)),
        )
        self._pending_auths[acq] = pending
        self._queue_pending_auth(pending)

    def _on_authorize_launch(self, ev: _iso.PortEvent[Any], meta: _PortMeta, now: float) -> None:
        info = self._auth_metas.pop(ev.request_id, None)
        acq = meta.auth_acq_id if meta.auth_acq_id is not None else (info[0] if info is not None else None)
        exp_rev = (
            meta.auth_expected_rev if meta.auth_expected_rev is not None else (info[1] if info is not None else None)
        )
        if acq is None or exp_rev is None or self._runtime_root is None:
            return
        pending = self._pending_auths.get(acq)
        if _ok_ev(ev, _iso.AuthorizeLaunchResponsePayload) and ev.payload.decision is _TD.COMMITTED:
            self._record_op_success(ev.binding_key, ev.operation_kind)
            ev_dir = _ex.attempt_evidence_dir(self._runtime_root, ev.binding_key.project_id, ev.payload.attempt_id)
            try:
                _s.ensure_directory(ev_dir)
            except Exception:
                self._arb.record_failure(ev.binding_key, ev.operation_kind, now_mono=now)
                if pending is not None and pending.binding_key in self._st.bindings:
                    self._queue_pending_auth(pending)
                return
            if ev.payload.launch_handoff_timeout_seconds is not None:
                self._handoff_timeouts[acq] = ev.payload.launch_handoff_timeout_seconds
            tr = _m.MarkLaunchAuthorized(ev.payload.launch_id, evidence_dir_created=True)
            self._submit_tr(
                acq,
                exp_rev,
                tr,
                ev,
                now,
                expected_pre_state=_m.LocalResponsibilityState.AUTH_PENDING,
            )
            self._pending_auths.pop(acq, None)
            return
        if (
            ev.authority_status is _AU.CURRENT
            and ev.effect_status is _EF.PROVEN_NO_EFFECT
            and isinstance(ev.payload, _iso.AuthorizeLaunchResponsePayload)
            and ev.payload.decision is _TD.SEALED_REJECTED
        ):
            self._pending_auths.pop(acq, None)
            self._handoff_timeouts.pop(acq, None)
            self._record_op_success(ev.binding_key, ev.operation_kind)
            reason_str = (
                ev.payload.reason.qualified
                if ev.payload.reason is not None
                else (ev.reason.qualified if ev.reason is not None else "authorize_launch_rejected")
            )
            self._rec_err([], f"authorize_launch_rejected:{reason_str}", RuntimeError(reason_str), acq.value)
            try:
                rec = self._ledger.get_responsibility(acq)
            except Exception:
                rec = None
            if (
                rec is not None
                and rec.state is _m.LocalResponsibilityState.AUTH_PENDING
                and rec.identity.attempt_id is not None
                and rec.identity.fencing_token is not None
                and ev.binding_key in self._st.bindings
            ):
                digest = _k.Digest(
                    _s.canonical_json_digest(
                        {
                            "op": "expire_prelaunch",
                            "project_id": rec.identity.project_id.value,
                            "task_id": rec.identity.task_id.value,
                            "attempt_id": rec.identity.attempt_id.value,
                            "acquisition_id": acq.value,
                            "fencing_token": rec.identity.fencing_token.value,
                            "reason": "authorize_launch_rejected",
                        }
                    )
                )
                req = self._mk_req(
                    ev.binding_key,
                    _OP.COMMIT_TERMINAL_ATTEMPT,
                    _iso.CommitTerminalAttemptRequestPayload(
                        mode="expire_prelaunch",
                        task_id=rec.identity.task_id,
                        attempt_id=rec.identity.attempt_id,
                        fencing_token=rec.identity.fencing_token,
                        transition_digest=digest,
                        acquisition_id=acq,
                        terminal_status="authorize_launch_rejected",
                        terminated_at=self._utc(),
                        expected_task_rev=(
                            None if ev.payload.task_rev is None else _k.ExpectedRevision(ev.payload.task_rev)
                        ),
                    ),
                )
                self.queue_port_request(
                    req,
                    intent=_wi(
                        ev.binding_key,
                        "primary",
                        _OP.COMMIT_TERMINAL_ATTEMPT,
                        "expire_prelaunch",
                        acq.value,
                    ),
                )
            return
        # Lost/UNKNOWN/non-CURRENT AuthorizeLaunch: replay exact tx_id + launch_id idempotently.
        self._arb.record_failure(ev.binding_key, ev.operation_kind, now_mono=now)
        if pending is not None and pending.binding_key in self._st.bindings:
            self._queue_pending_auth(pending)

    def _enqueue_launch_ticket(self, acq: _k.AcquisitionId, launch_id: _k.LaunchId) -> None:
        if self._runner_argv_builder is None or self._runtime_root is None:
            return
        try:
            rec = self._ledger.get_responsibility(acq)
        except Exception:
            return
        if (
            rec is None
            or rec.state is not _m.LocalResponsibilityState.LAUNCH_INTENT
            or rec.identity.attempt_id is None
            or rec.identity.attempt_number is None
            or rec.identity.fencing_token is None
        ):
            return
        ident = rec.identity
        argv = self._runner_argv_builder(
            shared_root=ident.shared_root,
            runtime_root=self._runtime_root,
            runtime_id=ident.runtime_id.value,
            project_id=ident.project_id.value,
            binding_gen=ident.binding_generation.value,
            acquisition_id=rec.acquisition_id.value,
            task_id=ident.task_id.value,
            attempt_id=ident.attempt_id.value,
            attempt_number=ident.attempt_number,
            fencing_token=ident.fencing_token.value,
            launch_id=launch_id.value,
            machine_name=ident.machine_name.value,
        )
        handoff_timeout_s = self._handoff_timeouts.pop(acq, None)
        ticket = _ex.LaunchTicket(
            project_id=ident.project_id,
            task_id=ident.task_id,
            attempt_id=ident.attempt_id,
            acquisition_id=rec.acquisition_id,
            fencing_token=ident.fencing_token,
            launch_id=launch_id,
            argv=argv,
            working_directory=self._runtime_root,
            **({} if handoff_timeout_s is None else {"handoff_timeout_seconds": handoff_timeout_s}),
        )
        self.queue_launch_ticket(ticket)

    def _on_observe_candidates(self, ev: _iso.PortEvent[Any], _meta: _PortMeta, now: float) -> None:
        op = ev.operation_kind
        if ev.authority_status is not _AU.CURRENT or not isinstance(
            pl := ev.payload, _iso.ObserveCandidatesResponsePayload
        ):
            if ev.effect_status is _EF.UNKNOWN or (
                ev.authority_status is _AU.CURRENT and not isinstance(ev.payload, _iso.ObserveCandidatesResponsePayload)
            ):
                self._arb.record_failure(ev.binding_key, op, now_mono=now)
            return
        if pl.gather_maintenance_task_id is not None:
            if (maint_entry := self._st.bindings.get(ev.binding_key)) is not None:
                maint_entry.outbox_tail_confirmed = False
        if ev.effect_status not in (_EF.COMMITTED, _EF.PROVEN_NO_EFFECT):
            if ev.effect_status is _EF.UNKNOWN:
                self._arb.record_failure(ev.binding_key, op, now_mono=now)
            return
        if pl.verdict is _k.ProofVerdict.INCOMPLETE:
            self._record_op_success(ev.binding_key, op)
            return
        if pl.verdict is not _k.ProofVerdict.VERIFIED:
            self._resolve_submit_fault(ev.binding_key, op)
            return
        self._record_op_success(ev.binding_key, op)
        if not self.can_observe_candidates() or not pl.candidate_task_ids:
            return
        entry = self._st.bindings.get(ev.binding_key)
        rev = self._st.registry_revision
        if entry is None or not entry.binding.enabled or rev is None:
            return
        probe = self._fresh_gpu_probe(now)
        active_task_keys = {
            (p.reserve_request.project_id, p.reserve_request.task_id) for p in (*self._claims, *self._reserves.values())
        }
        free_gpus, free_cpus = self.free_local_capacity()
        for tid in pl.candidate_task_ids:
            if (ev.binding_key.project_id, tid) in active_task_keys:
                continue
            raw_spec = pl.candidate_entries.get(tid.value)
            spec = _sa.decode_observe_json_object(raw_spec) if raw_spec is not None else None
            if spec is None:
                continue
            lane_raw = spec.get("lane")
            role_raw = spec.get("admission_role", "primary")
            task_rev_raw = spec.get("task_rev")
            req_gpus = spec.get("requested_gpus", 0)
            req_cpus = spec.get("requested_cpus", 0)
            if (
                lane_raw not in ("gpu", "cpu")
                or role_raw not in ("primary", "borrow")
                or type(task_rev_raw) is not int
                or task_rev_raw < 1
            ):
                continue
            if lane_raw == "gpu":
                if type(req_gpus) is not int or req_gpus < 1 or len(free_gpus) < req_gpus:
                    continue
                assigned_gpus: tuple[int, ...] | None = free_gpus[:req_gpus]
                assigned_cpus: int | None = None
                free_gpus = free_gpus[req_gpus:]
            else:
                if type(req_cpus) is not int or req_cpus < 1 or free_cpus < req_cpus:
                    continue
                assigned_gpus = None
                assigned_cpus = req_cpus
                free_cpus -= req_cpus
            group_raw = spec.get("group_name")
            group_name = _k.GroupName(group_raw) if type(group_raw) is str and group_raw else None
            mach = self._mach or entry.binding.machine_name
            rr = _m.ProvisionalReserveRequest(
                project_id=ev.binding_key.project_id,
                shared_root=Path(entry.binding.shared_root),
                machine_name=mach,
                binding_generation=ev.binding_key.binding_gen,
                task_id=tid,
                group_name=group_name,
                lane=lane_raw,
                gpu_ids=assigned_gpus,
                cpu_slots=assigned_cpus,
                admission_role=role_raw,
                admitted_as_borrow=(role_raw == "borrow"),
                gpu_limit_gpus=spec.get("gpu_limit_gpus") if type(spec.get("gpu_limit_gpus")) is int else None,
                group_worker_set_epoch=(
                    spec.get("group_worker_set_epoch") if type(spec.get("group_worker_set_epoch")) is int else None
                ),
                worker_state_epoch=(
                    spec.get("worker_state_epoch") if type(spec.get("worker_state_epoch")) is int else None
                ),
                expected_registry_revision=rev,
                external_vram=probe.external_vram if probe is not None else None,
                gpu_context=probe.gpu_context if probe is not None else None,
            )
            claim_digest = _k.Digest(
                _s.canonical_json_digest(
                    {
                        "task_id": tid.value,
                        "machine_name": mach.value,
                        "lane": lane_raw,
                        "gpu_ids": list(assigned_gpus or ()),
                        "cpu_slots": assigned_cpus or 0,
                        "expected_task_rev": task_rev_raw,
                    }
                )
            )
            prop = ClaimProposal(
                binding_key=ev.binding_key,
                reserve_request=rr,
                expected_task_rev=_k.ExpectedRevision(_k.Revision(task_rev_raw)),
                claim_digest=claim_digest,
            )
            self.queue_claim_proposal(prop)
            break

    def _record_tombstone_hold(
        self, acq: _k.AcquisitionId, task_id: _k.TaskId, tx_id: _k.TxId, digest: _k.Digest
    ) -> None:
        self.pending_tombstone_verifications[acq] = _m.VerifyTombstoneAndSettleAction(
            acq, task_id, tx_id, digest, _tm.agent_reason(_AR.LOCAL_COMMIT_STALE_COMPLETION)
        )

    def _extract_claim_fencing(self, entries: Any, ref: _ClaimRef) -> tuple[_k.AttemptId, _k.FencingToken] | None:
        if not entries:
            return None
        expected_attempt_key = ref.expected_attempt_id.value if ref.expected_attempt_id is not None else None
        merged = _sa.merge_observe_summary_entries(
            entries,
            attempt_key=expected_attempt_key,
            conflict_keys=_OBS_CONFLICT_KEYS,
        )
        if merged is None:
            return None
        bk = ref.binding_key
        wc_raw = merged.get("winner_claimant")
        src = _sa.decode_observe_json_object(wc_raw) if wc_raw is not None else merged
        if src is None:
            return None
        if wc_raw is not None:
            for key in _OBS_ID_KEYS:
                if key in merged and key in src and merged[key] != src[key]:
                    return None
        want_base = (bk.runtime_id.value, bk.project_id.value, bk.binding_gen.value, ref.acquisition_id.value)
        got_base = (src.get("runtime_id"), src.get("project_id"), src.get("binding_gen"), src.get("acquisition_id"))
        if got_base != want_base:
            return None
        if wc_raw is not None:
            if ("task_id" in src and src["task_id"] != ref.task_id.value) or (
                "task_id" in merged and merged["task_id"] != ref.task_id.value
            ):
                return None
        elif src.get("task_id") != ref.task_id.value:
            return None
        att_s, tok_raw = src.get("attempt_id"), src.get("fencing_token")
        if type(att_s) is not str:
            return None
        tok = _parse_obs_fencing_token(tok_raw)
        if tok is None:
            return None
        try:
            att = _k.AttemptId.parse(att_s)
        except (ValueError, _k.ValidationError):
            return None
        if att.task_id != ref.task_id or (ref.expected_attempt_id is not None and att != ref.expected_attempt_id):
            return None
        if ref.expected_fencing_token is not None and tok != ref.expected_fencing_token:
            return None
        return (att, tok)

    def _step_tombstone_verifications(self, now: float, errs: list[str]) -> None:
        tombstone_fn = getattr(self._sup, "pending_tombstone_verifications", None)
        if self._sup is not None and getattr(self._sup, "is_startup_complete", False) and callable(tombstone_fn):
            try:
                for act in tombstone_fn():
                    if (
                        act.acquisition_id is not None
                        and act.acquisition_id not in self.pending_tombstone_verifications
                    ):
                        self.pending_tombstone_verifications[act.acquisition_id] = act
            except Exception as exc:
                self._rec_err(errs, "tombstone_verify_scan", exc)
        if not self.pending_tombstone_verifications:
            return
        inflight_acqs = {ref.acquisition_id for ref in self._claim_refs.values() if ref.tombstone_verify}
        inflight_acqs.update(acq for _, acq in self._pending_trs)
        inflight_acqs.update(ptr.acquisition_id for ptr in self._tr_retry_q)
        for acq, action in list(self.pending_tombstone_verifications.items()):
            if acq in inflight_acqs:
                continue
            try:
                rec = self._ledger.get_responsibility(acq)
            except Exception as exc:
                self._rec_err(errs, "tombstone_verify_read", exc, acq.value)
                continue
            if rec is None:
                self.pending_tombstone_verifications.pop(acq, None)
                continue
            if rec.state is not _m.LocalResponsibilityState.MAY_HAVE_SENT:
                self.pending_tombstone_verifications.pop(acq, None)
                continue
            if rec.identity.task_id != action.task_id or rec.send_gate.tx_id != action.tx_id:
                continue
            bk = _iso.BindingKey(rec.identity.runtime_id, rec.identity.project_id, rec.identity.binding_generation)
            if bk not in self._st.bindings:
                continue
            obs = _iso.ObserveScopeStateRequestPayload(
                "attempt",
                task_id=action.task_id,
                attempt_id=rec.identity.attempt_id,
            )
            req = self._mk_req(bk, _OP.OBSERVE_SCOPE_STATE, obs)
            self._claim_refs[req.request_id] = _ClaimRef(
                acquisition_id=acq,
                task_id=action.task_id,
                tx_id=action.tx_id,
                claim_digest=action.input_digest,
                binding_key=bk,
                claim_rev=_k.ExpectedRevision(_k.Revision(rec.rev)),
                expected_attempt_id=rec.identity.attempt_id,
                tombstone_verify=True,
            )
            self.queue_port_request(req)

    def _on_tombstone_observe(self, ev: _iso.PortEvent[Any], ref: _ClaimRef, now: float) -> None:
        self._claim_refs.pop(ev.request_id, None)
        op = ev.operation_kind
        action = self.pending_tombstone_verifications.get(ref.acquisition_id)
        if action is None:
            return
        pl = ev.payload
        ok = (
            ev.authority_status is _AU.CURRENT
            and isinstance(pl, _iso.ObserveScopeStateResponsePayload)
            and pl.verdict is _k.ProofVerdict.VERIFIED
        )
        if not ok:
            self._arb.record_failure(ev.binding_key, op, now_mono=now)
            return
        merged = _sa.merge_observe_summary_entries(pl.summary_entries, conflict_keys=_OBS_CONFLICT_KEYS)
        if merged is None:
            return
        is_tombstone = merged.get("task_tombstone") in (True, "true") or merged.get("task_cleaned_tombstone") in (
            True,
            "true",
        )
        obs_task = merged.get("task_id")
        proof_ref = merged.get("shared_proof_ref")
        proof_kind = merged.get("shared_proof_kind")
        proof_digest = _rec.validate_task_tombstone_proof(
            task_tombstone=is_tombstone,
            shared_proof_kind=proof_kind if type(proof_kind) is str or proof_kind is None else None,
            shared_proof_ref=proof_ref if type(proof_ref) is str or proof_ref is None else None,
            shared_proof_digest=merged.get("shared_proof_digest"),
        )
        if proof_digest is None or (obs_task is not None and obs_task != ref.task_id.value):
            return
        assert type(proof_ref) is str
        try:
            rec = self._ledger.get_responsibility(ref.acquisition_id)
        except Exception as exc:
            self._rec_err([], "tombstone_verify_durable_read", exc, ref.acquisition_id.value)
            return
        if rec is None:
            self.pending_tombstone_verifications.pop(ref.acquisition_id, None)
            return
        if (
            rec.state is not _m.LocalResponsibilityState.MAY_HAVE_SENT
            or rec.acquisition_id != ref.acquisition_id
            or rec.identity.task_id != ref.task_id
            or rec.send_gate.tx_id != ref.tx_id
            or (ref.claim_rev is not None and rec.rev != ref.claim_rev.value.value)
            or rec.execution.evidence_dir_created
            or rec.execution.launch_id is not None
            or rec.execution.launch_claimant is not None
            or rec.execution.process_identity is not None
        ):
            return
        if self._runtime_root is None or _sup.has_task_evidence_on_disk(
            self._runtime_root, rec.identity.project_id, rec.identity.task_id
        ):
            return
        self._record_op_success(ev.binding_key, op)
        tr = _mr.SettleTombstonedMayHaveSent(
            acquisition_id=rec.acquisition_id,
            task_id=rec.identity.task_id,
            tx_id=ref.tx_id,
            expected_rev=rec.rev,
            tombstone_proof_ref=proof_ref,
            tombstone_proof_digest=proof_digest,
            reconcile_input_digest=action.input_digest,
            zero_evidence_verified=True,
        )
        self._submit_tr(
            rec.acquisition_id,
            _k.ExpectedRevision(_k.Revision(rec.rev)),
            tr,
            ev,
            now,
            expected_pre_state=_m.LocalResponsibilityState.MAY_HAVE_SENT,
        )

    def _on_observe(self, ev: _iso.PortEvent[Any], meta: _PortMeta, now: float) -> None:
        ref = self._claim_refs.get(ev.request_id) or meta.claim_ref
        op = ev.operation_kind
        if ref is not None and ref.tombstone_verify:
            self._on_tombstone_observe(ev, ref, now)
            return
        if ref is None:
            if (
                ev.authority_status is _AU.CURRENT
                and isinstance(ev.payload, _iso.ObserveScopeStateResponsePayload)
                and ev.effect_status in (_EF.COMMITTED, _EF.PROVEN_NO_EFFECT)
            ):
                if ev.payload.verdict is _k.ProofVerdict.UNVERIFIED:
                    self._resolve_submit_fault(ev.binding_key, op)
                else:
                    self._record_op_success(ev.binding_key, op)
            elif ev.effect_status is _EF.UNKNOWN or (
                ev.authority_status is _AU.CURRENT and not isinstance(ev.payload, _iso.ObserveScopeStateResponsePayload)
            ):
                self._arb.record_failure(ev.binding_key, op, now_mono=now)
            return
        pl = ev.payload
        ok = (
            ev.authority_status is _AU.CURRENT
            and isinstance(pl, _iso.ObserveScopeStateResponsePayload)
            and pl.scope_kind == "attempt"
            and pl.verdict is _k.ProofVerdict.VERIFIED
        )
        extracted = self._extract_claim_fencing(pl.summary_entries, ref) if ok else None
        is_terminal_obs = False
        if extracted is None:
            if ok:
                expected_attempt_key = ref.expected_attempt_id.value if ref.expected_attempt_id is not None else None
                merged_obs = _sa.merge_observe_summary_entries(
                    pl.summary_entries,
                    attempt_key=expected_attempt_key,
                    conflict_keys=_OBS_CONFLICT_KEYS,
                )
                bk = ref.binding_key
                token_ok = True
                if merged_obs is not None and "fencing_token" in merged_obs:
                    obs_tok = _parse_obs_fencing_token(merged_obs["fencing_token"])
                    token_ok = (
                        obs_tok is not None
                        and ref.expected_fencing_token is not None
                        and obs_tok == ref.expected_fencing_token
                    )
                compatible_missing_winner = (
                    merged_obs is not None
                    and "winner_claimant" not in merged_obs
                    and token_ok
                    and all(
                        key not in merged_obs or merged_obs[key] == expected_val
                        for key, expected_val in (
                            ("runtime_id", bk.runtime_id.value),
                            ("project_id", bk.project_id.value),
                            ("binding_gen", bk.binding_gen.value),
                            ("acquisition_id", ref.acquisition_id.value),
                            ("task_id", ref.task_id.value),
                            *((("attempt_id", expected_attempt_key),) if expected_attempt_key is not None else ()),
                        )
                    )
                )
                shared_settled = None if merged_obs is None else merged_obs.get("shared_settled")
                is_terminal_obs = (
                    compatible_missing_winner
                    and merged_obs is not None
                    and (
                        shared_settled in (True, "true")
                        or merged_obs.get("shared_proof_kind")
                        in ("historical_terminal", "unconsumed_closed", "terminal_attempt")
                        or merged_obs.get("terminal_decision") is not None
                        or merged_obs.get("settlement_kind") is not None
                        or merged_obs.get("attempt_phase")
                        in ("succeeded", "failed", "cancelled", "abandoned", "lost", "expired", "timed_out")
                        or merged_obs.get("decision") in ("abandoned", "revoked", "expired")
                    )
                )
                if (
                    compatible_missing_winner
                    and ref.expected_attempt_id is not None
                    and ref.expected_fencing_token is not None
                ):
                    extracted = (ref.expected_attempt_id, ref.expected_fencing_token)
                elif is_terminal_obs:
                    self._claim_refs.pop(ev.request_id, None)
                    self.pending_committed_claim_reconciles.pop(ref.acquisition_id, None)
                    self._awaiting_auth_rev.pop(ref.acquisition_id, None)
                    self._record_op_success(ev.binding_key, op)
                    return
        if extracted is None:
            self._claim_refs.pop(ev.request_id, None)
            self._arb.record_failure(ev.binding_key, op, now_mono=now)
            self._enqueue_claim_observe(ref)
            return
        att_id, tok = extracted
        try:
            rec = self._ledger.get_responsibility(ref.acquisition_id)
        except Exception as exc:
            self._claim_refs.pop(ev.request_id, None)
            self._rec_err([], "observe_durable_read", exc, ref.acquisition_id.value)
            self._arb.record_failure(ev.binding_key, op, now_mono=now)
            self._enqueue_claim_observe(ref)
            return
        self._claim_refs.pop(ev.request_id, None)
        merged_obs = _sa.merge_observe_summary_entries(
            pl.summary_entries,
            attempt_key=att_id.value,
            conflict_keys=_OBS_CONFLICT_KEYS,
        )
        raw_task_rev = None if merged_obs is None else merged_obs.get("task_rev")
        if type(raw_task_rev) is int and raw_task_rev >= 1:
            self._claimed_task_revs[ref.acquisition_id] = _k.Revision(raw_task_rev)
        elif type(raw_task_rev) is str and raw_task_rev.isascii() and raw_task_rev.isdigit() and int(raw_task_rev) >= 1:
            self._claimed_task_revs[ref.acquisition_id] = _k.Revision(int(raw_task_rev, 10))
        if rec is None:
            self._awaiting_auth_rev.pop(ref.acquisition_id, None)
            self._rec_err([], "observe_missing_responsibility", RuntimeError("missing"), ref.acquisition_id.value)
            return
        if rec.state is not _m.LocalResponsibilityState.MAY_HAVE_SENT:
            if (
                rec.state is not _m.LocalResponsibilityState.RESERVED_UNSENT
                and rec.identity.attempt_id == att_id
                and rec.identity.fencing_token == tok
            ):
                self.pending_committed_claim_reconciles.pop(ref.acquisition_id, None)
                if (
                    is_terminal_obs
                    and rec.state is _m.LocalResponsibilityState.AUTH_PENDING
                    and ref.acquisition_id in self._awaiting_auth_rev
                ):
                    self._awaiting_auth_rev.pop(ref.acquisition_id, None)
                    self._claimed_task_revs.pop(ref.acquisition_id, None)
                    self._pending_auths.pop(ref.acquisition_id, None)
                    self._record_op_success(ev.binding_key, op)
                    return
                if (
                    rec.state is _m.LocalResponsibilityState.AUTH_PENDING
                    and ref.acquisition_id in self._awaiting_auth_rev
                    and self.can_observe_candidates()
                ):
                    self._awaiting_auth_rev.pop(ref.acquisition_id, None)
                    self._record_op_success(ev.binding_key, op)
                    if ref.acquisition_id in self._claimed_task_revs:
                        self._enqueue_authorize_launch(ref.acquisition_id, ref.binding_key)
                    else:
                        self._awaiting_auth_rev[ref.acquisition_id] = ref.binding_key
                        self._enqueue_claim_observe(ref)
            else:
                self._awaiting_auth_rev.pop(ref.acquisition_id, None)
                self._rec_err(
                    [], "observe_contradictory_claim_state", RuntimeError("mismatch"), ref.acquisition_id.value
                )
            return
        self._record_op_success(ev.binding_key, op)
        tr = _m.MarkClaimCommitted(att_id, att_id.attempt_number, tok, ref.tx_id)
        pre = _m.LocalResponsibilityState.MAY_HAVE_SENT
        self._submit_tr(
            ref.acquisition_id,
            _k.ExpectedRevision(_k.Revision(rec.rev)),
            tr,
            ev,
            now,
            expected_pre_state=pre,
            clear_reconcile_on_commit=True,
        )

    def _on_reconcile(self, ev: _iso.PortEvent[Any], meta: _PortMeta, now: float) -> None:
        ref = self._claim_refs.get(ev.request_id) or meta.claim_ref
        op = ev.operation_kind
        if ref is None:
            if (
                ev.authority_status is _AU.CURRENT
                and isinstance(ev.payload, _iso.ReconcileTxResponsePayload)
                and ev.effect_status in (_EF.COMMITTED, _EF.PROVEN_NO_EFFECT)
            ):
                self._record_op_success(ev.binding_key, op)
            elif ev.effect_status is _EF.UNKNOWN or (
                ev.authority_status is _AU.CURRENT and not isinstance(ev.payload, _iso.ReconcileTxResponsePayload)
            ):
                self._arb.record_failure(ev.binding_key, op, now_mono=now)
            return
        if ev.authority_status is not _AU.CURRENT or not isinstance(p := ev.payload, _iso.ReconcileTxResponsePayload):
            self._claim_refs.pop(ev.request_id, None)
            self._arb.record_failure(ev.binding_key, op, now_mono=now)
            return self._enqueue_claim_reconcile_ref(ref)
        id_ok = (
            p.subject_kind is _k.TxSubjectKind.COMMIT_CLAIM
            and (p.acquisition_id, p.task_id, p.tx_id) == (ref.acquisition_id, ref.task_id, ref.tx_id)
            and (p.input_digest is None or p.input_digest == ref.claim_digest)
            and (p.attempt_id is None or p.attempt_id.task_id == ref.task_id)
        )
        if not id_ok:
            self._claim_refs.pop(ev.request_id, None)
            self._fence_stale(ref.acquisition_id, ev.tx_id, ev.request_id, "reconcile_response_identity_mismatch")
            self._arb.record_failure(ev.binding_key, op, now_mono=now)
            return self._enqueue_claim_reconcile_ref(ref)
        res = _m.ScopedResolution(
            ev.authority_status,
            ev.effect_status,
            p.subject_kind,
            p.decision,
            p.task_id,
            p.attempt_id,
            p.acquisition_id,
            p.tx_id,
            p.input_digest,
            p.current_disposition,
        )
        if ev.effect_status is _EF.COMMITTED and p.decision is _TD.COMMITTED and p.attempt_id is not None:
            self._claim_refs.pop(ev.request_id, None)
            self._record_op_success(ev.binding_key, op)
            self.pending_committed_claim_reconciles[ref.acquisition_id] = res
            self._enqueue_claim_observe(
                replace(ref, expected_attempt_id=p.attempt_id, expected_fencing_token=p.fencing_token)
            )
            return
        try:
            rec = self._ledger.get_responsibility(ref.acquisition_id)
        except Exception as exc:
            self._claim_refs.pop(ev.request_id, None)
            self._rec_err([], "reconcile_durable_read", exc, ref.acquisition_id.value)
            self._arb.record_failure(ev.binding_key, op, now_mono=now)
            return self._enqueue_claim_reconcile_ref(ref)
        self._claim_refs.pop(ev.request_id, None)
        routed = _m.route_resolution(rec, res)
        if isinstance(routed, _m.ReleaseClaimOfferAction) and rec is not None:
            self._record_op_success(ev.binding_key, op)
            proof = {
                "authority_status": ev.authority_status.value,
                "effect_status": ev.effect_status.value,
                "decision": p.decision.value,
                "tx_id": routed.tx_id.value,
                "input_digest": p.input_digest.value,
            }
            exp_rev, pre = _k.ExpectedRevision(_k.Revision(rec.rev)), _m.LocalResponsibilityState.MAY_HAVE_SENT
            tr = _m.MarkClaimProvenNoEffect(routed.tx_id, proof)
            return self._submit_tr(ref.acquisition_id, exp_rev, tr, ev, now, expected_pre_state=pre)
        if isinstance(routed, _m.VerifyTombstoneAndSettleAction):
            self._record_op_success(ev.binding_key, op)
            self.pending_tombstone_verifications[ref.acquisition_id] = routed
            return
        self._arb.record_failure(ev.binding_key, op, now_mono=now)
        self._enqueue_claim_reconcile_ref(ref)

    def _dedup_cleanup(
        self, bk: _iso.BindingKey, intent: _iso.LocalCleanupIntent, now: float, *, synthetic: bool = False
    ) -> None:
        key = _st.LocalCleanupKey(bk, intent.obligation_id, intent.task_id, intent.cleanup_revision)
        skey = (bk, intent.obligation_id)
        if not synthetic:
            self._synthetic_cleanup_defer.pop(skey, None)
        self._shared_cleanup_defer[skey] = max(self._shared_cleanup_defer.get(skey, 0.0), now + self._defer_s)
        if key in self._st.pending_local_cleanups:
            if not synthetic and key in self._synthetic_cleanups:
                self._synthetic_cleanups.discard(key)
                if self._st.pending_local_cleanups[key].stage != "ack_committed_retiring":
                    self._dom_acks.pop(key, None)
                    self._st.pending_local_cleanups[key] = _st.PendingLocalCleanup(
                        key, intent, "pending_local", None, now
                    )
            return
        for existing_key, existing_p in list(self._st.pending_local_cleanups.items()):
            if (
                existing_key.binding_key == bk
                and existing_key.obligation_id == intent.obligation_id
                and existing_p.stage not in ("ack_in_flight", "ack_committed_retiring")
            ):
                self._st.pending_local_cleanups.pop(existing_key, None)
                self._dom_acks.pop(existing_key, None)
                self._synthetic_cleanups.discard(existing_key)
        self._st.pending_local_cleanups[key] = _st.PendingLocalCleanup(key, intent, "pending_local", None, now)
        if synthetic:
            self._synthetic_cleanups.add(key)
        else:
            self._synthetic_cleanups.discard(key)
        self._counts.local_cleanups_queued += 1

    def _step_operation_bound_cleanups(self, now: float, errs: list[str]) -> None:
        op_cleanup_fn = getattr(self._sup, "pending_operation_bound_cleanups", None)
        if self._sup is None or not getattr(self._sup, "is_startup_complete", False) or not callable(op_cleanup_fn):
            return
        try:
            records = op_cleanup_fn()
        except Exception as exc:
            self._rec_err(errs, "op_bound_cleanup_scan", exc)
            return
        if not records:
            return
        active_obs = {(k.binding_key, k.obligation_id) for k in self._st.pending_local_cleanups}
        grouped: dict[tuple[_iso.BindingKey, _k.OperationId], list[_m.LocalResponsibilityRecord]] = {}
        for rec in records:
            rcpt = rec.cleanup_receipt
            if rcpt is None or rcpt.operation_id is None:
                continue
            bk = _iso.BindingKey(rcpt.runtime_id, rcpt.project_id, rcpt.binding_generation)
            if bk not in self._st.bindings:
                continue
            skey = (bk, rcpt.operation_id)
            if skey in active_obs:
                continue
            grouped.setdefault(skey, []).append(rec)
        for (bk, op_id), group_recs in grouped.items():
            if now < self._shared_cleanup_defer.get((bk, op_id), 0.0) or now < self._synthetic_cleanup_defer.get(
                (bk, op_id), 0.0
            ):
                continue
            first_rcpt = group_recs[0].cleanup_receipt
            assert first_rcpt is not None
            all_attempts = tuple(
                sorted(
                    {r.identity.attempt_id for r in group_recs if r.identity.attempt_id is not None},
                    key=lambda a: a.value,
                )
            )
            intent = _iso.LocalCleanupIntent(
                obligation_id=op_id,
                task_id=first_rcpt.task_id,
                cleanup_revision=_k.Revision(1),
                required_local_machine=group_recs[0].identity.machine_name,
                expected_attempt_ids=all_attempts,
                shared_proof_kind=first_rcpt.shared_proof_kind,
                shared_proof_ref=first_rcpt.shared_proof_ref,
                shared_proof_digest=first_rcpt.shared_proof_digest,
            )
            # Reconstruct into pending_local_cleanups so _step_cleanups runs
            # cleanup.py's aggregate evidence verification/deletion BEFORE
            # emitting a pinned ack with ack_key wired through _on_obligation().
            self._dedup_cleanup(bk, intent, now, synthetic=True)

    def _step_cleanups(self, now: float, errs: list[str]) -> list[_AckItem]:
        self._step_operation_bound_cleanups(now, errs)
        acks: list[_AckItem] = []
        for key, p in list(self._st.pending_local_cleanups.items()):
            if p.stage == "ack_in_flight" or now < p.defer_until_mono:
                continue
            try:
                if p.stage in ("pending_local", "ack_committed_retiring") and self._sup is not None:
                    self._advance_one_cleanup(key, p, now)
                dom = self._dom_acks.get(key)
                if p.stage == "receipt_committed" and dom is not None and key.binding_key in self._st.bindings:
                    bk = key.binding_key
                    draining_only = not self._st.bindings[bk].binding.enabled
                    cleanup_cont = _s.canonical_json_bytes({"cleanup_task_id": p.intent.task_id.value}).decode("utf-8")
                    pl = _sa.build_pinned_cleanup_ack_payload(
                        intent=p.intent,
                        evidence=dom,
                        draining_only=draining_only,
                        outbox_continuation=cleanup_cont,
                    )
                    wi = _wi(bk, "background", _OP.ADVANCE_OBLIGATION_STEP, "cleanup_ack", key.obligation_id.value)
                    acks.append((wi, self._mk_req(bk, _OP.ADVANCE_OBLIGATION_STEP, pl), key))
            except Exception as exc:
                self._rec_err(errs, "local_cleanup", exc, key.obligation_id.value)
        return acks

    def _advance_one_cleanup(self, key: _st.LocalCleanupKey, p: _st.PendingLocalCleanup, now: float) -> None:
        assert self._sup is not None
        done_ack, it, bk = p.stage == "ack_committed_retiring", p.intent, key.binding_key
        out = self._sup.advance_local_cleanup_intent(
            key.project_id,
            _exec_intent(it),
            binding_generation=bk.binding_gen,
            runtime_id=bk.runtime_id,
            shared_ack_committed=done_ack,
            budget=self._bget(),
        )
        if done_ack:
            retired = (
                isinstance(out, _ep.CleanupPendingProgress)
                and out.detail == "retired"
                and not out.remaining_acquisition_ids
            )
            if isinstance(out, _ep.CleanupReadyForAck) or retired:
                for k_done in list(self._st.pending_local_cleanups):
                    if k_done.binding_key == bk and k_done.obligation_id == it.obligation_id:
                        self._st.pending_local_cleanups.pop(k_done, None)
                        self._dom_acks.pop(k_done, None)
                        self._synthetic_cleanups.discard(k_done)
                self._shared_cleanup_defer.pop((bk, it.obligation_id), None)
                self._synthetic_cleanup_defer.pop((bk, it.obligation_id), None)
            else:
                p.defer_until_mono = now + self._defer_s
            return
        if isinstance(out, _ep.CleanupReadyForAck):
            ev = out.evidence
            if isinstance(ev, _ep.LocalAbsenceAttestation):
                dom = ev.to_ack_evidence(
                    obligation_id=it.obligation_id,
                    project_id=key.project_id,
                    task_id=it.task_id,
                    cleanup_revision=it.cleanup_revision,
                    machine_name=it.required_local_machine,
                    completed_at=self._utc(),
                )
            else:
                dom = ev
            self._dom_acks[key], p.ack_evidence = dom, _sa.to_wire_cleanup_ack_evidence(dom, expected_intent=it)
            p.stage, p.defer_until_mono, p.last_error = "receipt_committed", 0.0, None
            self._shared_cleanup_defer.pop((bk, it.obligation_id), None)
            return
        if isinstance(out, (_ep.BlockedOrphanEvidence, _ep.BlockedWriterActive)):
            p.last_error, p.retry_count = out.reason, p.retry_count + 1
        p.defer_until_mono = now + self._defer_s

    def _is_deg(self) -> bool:
        if self._st.admission_degraded.active:
            return True
        deg = self._lane.evaluate_degraded_state()
        if deg.active:
            self._latch_deg(deg)
            return True
        return False

    def _latch_deg(self, deg: _st.DegradedAdmissionState) -> None:
        if self._degraded_owner is not None:
            self._degraded_owner(deg)
        else:
            cur = self._st.admission_degraded
            if deg.active:
                cur.active = True
                cur.reason = deg.reason
                cur.since_mono = deg.since_mono
                cur.stalled_op_id = deg.stalled_op_id
                self._lane_deg = True
            elif self._lane_deg:
                cur.active = False
                cur.reason = None
                cur.since_mono = None
                cur.stalled_op_id = None
                self._lane_deg = False
        if self._degraded_observer is not None:
            self._degraded_observer(deg)

    def _sync_roster(self, errs: list[str] | None = None) -> None:
        ks = set(self._st.bindings)
        conts = getattr(self, "_outbox_continuations", None)
        stores = (self._roster, self._rhealth) if conts is None else (self._roster, self._rhealth, conts)
        for m in stores:
            for old in [k for k in m if k not in ks]:
                m.pop(old, None)
        for old in [k for k in self._snaps if k not in ks]:
            tr = self._snaps.pop(old, None)
            if tr is not None and tr.ep_id is not None and self._faults is not None:
                subject_key = f"{old.project_id.value}:{old.binding_gen.value}"
                source_rev = max(tr.seq, tr.act_seq or 0) + 1
                self._faults.resolve(
                    episode_id=tr.ep_id,
                    code=_AR.PROJECT_SNAPSHOT_OVERDUE,
                    expected_observation_rev=tr.ep_rev,
                    subject_key=subject_key,
                    source_revision=source_rev,
                    resolved_at=self._utc(),
                    resolution_reason="binding_removed",
                )
        submit_faults = getattr(self, "_submit_faults", None)
        if submit_faults is not None:
            for old_bk, old_op, old_scope in [key for key in submit_faults if key[0] not in ks]:
                self._resolve_submit_fault(old_bk, old_op, backoff_scope=old_scope, resolution_reason="binding_removed")
        port_q = getattr(self, "_port_q", None)
        if port_q is not None:
            target_errs = errs if errs is not None else []
            kept: deque[tuple[_iso.WorkIntent, _iso.PortRequest[Any]]] = deque()
            removed_external: list[_iso.PortRequest[Any]] = []
            ext_ids = getattr(self, "_external_req_ids", None)
            auth_metas = getattr(self, "_auth_metas", None)
            claim_refs = getattr(self, "_claim_refs", None)
            for item in port_q:
                req = item[1]
                if req.binding_key in ks:
                    kept.append(item)
                else:
                    if auth_metas is not None:
                        auth_metas.pop(req.request_id, None)
                    if claim_refs is not None:
                        claim_refs.pop(req.request_id, None)
                    if ext_ids is not None and req.request_id in ext_ids:
                        removed_external.append(req)
            self._port_q = kept
            for req in removed_external:
                self._notify_external_submit_failure(req, RuntimeError("binding_removed"), target_errs)
        for bk in self._st.bindings:
            self._roster.setdefault(bk, None)
            self._rhealth.setdefault(bk, RegistrationRenewalHealth(bk))
            self._snaps.setdefault(bk, _SnapTrack())
        self._arb.reconcile_bindings(list(self._roster))

    def _check_overdue(self, now: float) -> int:
        stale, n = _STALE_MULT * self._st.loop_interval_s, 0
        for bk, t in self._snaps.items():
            if t.act_req and t.act_mono is not None and t.act_seq is not None and (now - t.act_mono) >= stale:
                t.overdue = True
                if (e := self._st.bindings.get(bk)) is not None:
                    e.snapshot_overdue = True
                if self._faults is not None and not t.ep_id:
                    det = {"request_id": t.act_req.value, "publication_sequence": t.act_seq}
                    subject_key = f"{bk.project_id.value}:{bk.binding_gen.value}"
                    rec = self._faults.record(
                        code=_AR.PROJECT_SNAPSHOT_OVERDUE,
                        subject_key=subject_key,
                        source_revision=t.act_seq,
                        observed_at=self._utc(),
                        details=det,
                    )
                    if rec is not None:
                        t.ep_id, t.ep_rev = rec.episode_id, rec.observation_rev
            n += int(t.overdue)
        return n

    def select_renewal_window(
        self,
        now_mono: float,
        *,
        in_flight: frozenset[_iso.BindingKey] | None = None,
        limit: int = RENEWAL_ROTATION_WINDOW,
    ) -> tuple[_iso.BindingKey, ...]:
        """Select up to ``limit`` renewal-eligible bindings, rotating past occupied/unknown entries."""
        now, busy = _mono(now_mono), self._busy() if in_flight is None else in_flight
        if not self._roster or limit <= 0:
            return ()
        eligible, skip = [], []
        for bk in tuple(self._roster):
            h = self._rhealth.setdefault(bk, RegistrationRenewalHealth(bk))
            if h.last_renewed_mono is not None and (now - h.last_renewed_mono) < self._st.loop_interval_s:
                skip.append(bk)
            elif bk in busy:
                if h.last_renewed_mono is None or (now - h.last_renewed_mono) >= _STALE_MULT * self._st.loop_interval_s:
                    h.status = h.blocking_reason = "owner_occupied"
                skip.append(bk)
            elif h.status in ("unknown", "backed_off") and (
                now < h.next_retry_mono or (h.status == "unknown" and h.next_retry_mono == 0.0)
            ):
                skip.append(bk)
            elif len(eligible) < limit:
                eligible.append(bk)
        for bk in skip:
            self._roster.move_to_end(bk, last=True)
        return tuple(eligible)

    def _busy(self) -> frozenset[_iso.BindingKey]:
        return frozenset(self._port.in_flight_bindings() | {m.req.binding_key for m in self._inflight.values()})

    def _snap_intents(self, now: float, busy: frozenset[_iso.BindingKey]) -> list[tuple[Any, Any, int, bool]]:
        out, st = [], self._st
        try:
            usable_gpus, free_gpus, usable_cpus, free_cpus, drain_active = self._local_capacity_snapshot()
        except Exception:
            usable_gpus, free_gpus, usable_cpus, free_cpus, drain_active = (), (), 0, 0, False
        probe = self._fresh_gpu_probe(now)
        if self._available_gpus is not None:
            visible_gpu_ids = self._available_gpus
        elif probe is not None and not probe.is_unknown:
            visible_gpu_ids = probe.visible_gpu_ids
        else:
            visible_gpu_ids = usable_gpus
        draining_gpu_ids = probe.draining_gpu_ids if (probe is not None and not probe.is_unknown) else ()
        external_busy_gpu_ids = probe.external_busy_gpu_ids if (probe is not None and not probe.is_unknown) else ()
        external_vram_policy = probe.external_vram_policy if probe is not None else None
        gpu_policy_revision = probe.policy_revision if probe is not None else None
        gpu_policy_source = probe.gpu_view.source if (probe is not None and probe.gpu_view is not None) else None
        if self._available_gpus is not None:
            gpu_discovery_status = (
                probe.gpu_view.discovery_status
                if (
                    probe is not None
                    and probe.gpu_view is not None
                    and probe.gpu_view.discovery_status != "unavailable"
                )
                else "ok"
            )
        else:
            gpu_discovery_status = (
                probe.gpu_view.discovery_status
                if (probe is not None and probe.gpu_view is not None)
                else ("unavailable" if (probe is None or probe.is_unknown) else "ok")
            )
        try:
            occ_reserved = (
                tuple(sorted(self._ledger.observe_readonly().held_gpu_ids)) if self._ledger is not None else ()
            )
        except Exception:
            occ_reserved = tuple(g for g in visible_gpu_ids if g not in free_gpus and g not in draining_gpu_ids)
        for bk, t in self._snaps.items():
            if bk not in busy and t.act_req is None and now >= t.due:
                seq, mach = t.seq + 1, self._mach or st.bindings[bk].binding.machine_name
                stop = st.stop_requested_signal is not None
                pl = _iso.PublishMachineSnapshotRequestPayload(
                    mach,
                    st.instance_id,
                    _k.Revision(seq),
                    stop,
                    self._utc(),
                    usable_gpu_count=len(usable_gpus),
                    free_gpu_count=len(free_gpus),
                    usable_cpu_count=usable_cpus,
                    free_cpu_count=free_cpus,
                    drain_active=drain_active,
                    visible_gpu_ids=visible_gpu_ids,
                    reserved_gpu_ids=occ_reserved,
                    free_gpu_ids=free_gpus,
                    draining_gpu_ids=draining_gpu_ids,
                    external_busy_gpu_ids=external_busy_gpu_ids,
                    external_vram_policy=external_vram_policy,
                    gpu_policy_revision=gpu_policy_revision,
                    gpu_policy_source=gpu_policy_source,
                    gpu_discovery_status=gpu_discovery_status,
                )
                w = _wi(bk, "background", _OP.PUBLISH_MACHINE_SNAPSHOT, "snapshot", "snapshot", t.due)
                out.append((w, self._mk_req(bk, _OP.PUBLISH_MACHINE_SNAPSHOT, pl), seq, t.due <= now))
        return out

    def _on_progress(self, ev: _iso.PortEvent[Any], meta: _PortMeta, now: float) -> None:
        pk = meta.prog_key
        failed = meta.prog_sample
        superseded = (
            failed is not None
            and ev.authority_status is _AU.CURRENT
            and ev.effect_status is _EF.PROVEN_NO_EFFECT
            and isinstance(ev.payload, _iso.PublishProgressResponsePayload)
            and ev.payload.superseded is True
            and (
                ev.payload.accepted_progress_seq >= failed.progress_seq
                or (pk is not None and pk in self._pending_evict_attempts)
            )
        )
        if (ev.authority_status is _AU.CURRENT and ev.effect_status is _EF.COMMITTED) or superseded:
            self._record_op_success(ev.binding_key, ev.operation_kind)
            if pk is not None:
                self._prog_retry_after.pop(pk, None)
            return
        if ev.effect_status is _EF.UNKNOWN:
            self._arb.record_failure(ev.binding_key, ev.operation_kind, now_mono=now)
        if pk is not None and failed is not None:
            if self._preg is not None and self._preg.is_halted_overflow(pk):
                self._prog_retry_after.pop(pk, None)
                return
            current = self._prog_buf.get(pk)
            if current is None or failed.progress_seq > current.progress_seq:
                self._prog_buf[pk] = failed
            self._prog_retry_after[pk] = now + self._defer_s

    def _evict_retired_mailbox_attempts(self, live: Sequence[_pm.LiveAttemptRef]) -> None:
        live_keys = {(ref.project_id, ref.attempt_id) for ref in live}
        self._seen_progress_attempts.update(live_keys)
        if self._sup is not None and hasattr(self._sup, "drain_retired_attempt_keys"):
            self._pending_evict_attempts.update(self._sup.drain_retired_attempt_keys())
        self._pending_evict_attempts.update(self._seen_progress_attempts - live_keys)
        if not self._pending_evict_attempts:
            return
        inflight_keys = {m.prog_key for m in self._inflight.values() if m.prog_key is not None}
        for key in tuple(self._pending_evict_attempts):
            if key in self._prog_buf or key in inflight_keys:
                continue
            if self._preg is not None:
                self._preg.forget_attempt(key)
            self._prog_retry_after.pop(key, None)
            self._pending_evict_attempts.discard(key)
            self._seen_progress_attempts.discard(key)

    def _poll_progress(self, live: Sequence[_pm.LiveAttemptRef]) -> None:
        if self._preg is not None and live:
            for s in self._preg.poll_batch(live, limit=_pm.PROGRESS_BATCH_LIMIT):
                key, prev = (s.project_id, s.attempt_id), self._prog_buf.get((s.project_id, s.attempt_id))
                if not self._preg.is_halted_overflow(key) and (prev is None or s.progress_seq > prev.progress_seq):
                    self._prog_buf[key] = s
        self._evict_retired_mailbox_attempts(live)

    def _prog_intents(self, now: float) -> list[tuple[Any, Any, _pm.AttemptKey, _pm.ProgressSample]]:
        out, by_p = [], {bk.project_id: bk for bk in self._st.bindings}
        ctx = f"{self._st.instance_id.value}:{self._st.startup_sequence}"
        for key, s in list(self._prog_buf.items()):
            if self._preg is not None and self._preg.is_halted_overflow(key):
                self._prog_buf.pop(key, None)
                self._prog_retry_after.pop(key, None)
            elif now < self._prog_retry_after.get(key, 0.0):
                continue
            elif (bk := by_p.get(s.project_id)) is not None:
                raw = _s.canonical_json_bytes(s.payload, record_type="publish_progress").decode("utf-8")
                dig = _k.Digest(_s.canonical_json_digest(s.payload))
                pl = _iso.PublishProgressRequestPayload(
                    s.task_id,
                    s.attempt_id,
                    s.fencing_token,
                    ctx,
                    s.progress_seq,
                    raw,
                    dig,
                    observed_at=s.observed_at,
                )
                w = _wi(bk, "background", _OP.PUBLISH_PROGRESS, "progress", s.attempt_id.value)
                out.append((w, self._mk_req(bk, _OP.PUBLISH_PROGRESS, pl), key, s))
        return out

    def _is_borrow_proof_pending(self, prop: ClaimProposal) -> bool:
        if prop.reserve_request.admission_role != "borrow":
            return False
        if self._primary_demand_fn is not None and self._primary_demand_fn(prop.reserve_request.lane):
            return False
        rev = self._st.registry_revision
        entry = self._st.bindings.get(prop.binding_key)
        if rev is None or entry is None or not entry.binding.enabled:
            return False
        if not self._proposal_matches_binding(prop, entry, rev):
            return False
        return not self.can_admit_borrow(prop.reserve_request.lane)

    def _drain_claim_queues(self, now: float, errs: list[str]) -> tuple[int, bool]:
        for _ in range(len(self._tr_retry_q)):
            ptr = self._tr_retry_q.popleft()
            self._dispatch_pending_tr(ptr, now, errs)
        for _ in range(len(self._gate_recover_q)):
            self._recover_ambiguous_gate(self._gate_recover_q.popleft(), errs)
        deg, b_iss = self._is_deg(), 0
        for _ in range(len(self._gate_retry_q)):
            if deg:
                break
            pend = self._gate_retry_q.popleft()
            sp = pend.spec
            cur = self.current_authority_snapshot(sp.binding_key)
            orig = (sp.owner_instance_id, sp.executor_epoch, sp.registry_revision, sp.binding_key, True)
            live = (
                cur.owner_instance_id,
                cur.executor_epoch,
                cur.registry_revision,
                cur.binding_key,
                cur.binding_enabled,
            )
            if live != orig:
                self._fence_stale(sp.acquisition_id, sp.tx_id, sp.request_id, "gate_retry_authority_changed")
                continue
            try:
                self._validate_gate_request(pend.request, sp.acquisition_id, sp.binding_key, None, None)
                oid = self._submit_existing_gate(pend)
                if oid is None and self._is_deg():
                    self._gate_retry_q.appendleft(pend)
                    return (b_iss, True)
            except (_m.ResponsibilityTransitionError, _s.StorageError, OSError) as exc:
                self._rec_err(errs, "gate_retry_read", exc, sp.acquisition_id.value)
                self._gate_retry_q.append(pend)
            except Exception as exc:
                self._rec_err(errs, "gate_retry", exc, sp.acquisition_id.value)
        if deg or not self._claims:
            return (b_iss, deg)
        primaries = deque(p for p in self._claims if p.reserve_request.admission_role == "primary")
        borrows = deque(p for p in self._claims if p.reserve_request.admission_role == "borrow")
        self._claims.clear()
        for is_borrow, queue in ((False, primaries), (True, borrows)):
            while queue:
                prop = queue.popleft()
                if deg or (
                    is_borrow
                    and (
                        self._has_inflight_capacity_mutation()
                        or self._has_conflicting_primary(prop)
                        or self._is_borrow_proof_pending(prop)
                    )
                ):
                    self._claims.append(prop)
                    continue
                try:
                    ok, iss = self._submit_claim(prop, now)
                    b_iss += int(iss)
                    if not ok and self._is_deg():
                        deg = True
                        self._claims.append(prop)
                except Exception as exc:
                    errs.append(f"claim_proposal:{type(exc).__name__}")
        return (b_iss, deg)

    def _launch_ready(self, errs: list[str]) -> tuple[int, bool]:
        launched = attempts = 0
        while self._lnch is not None and self._launches and attempts < MAX_LAUNCHES_PER_TICK:
            if self._is_deg():
                return (launched, True)
            ticket = self._launches.popleft()
            attempts += 1
            try:
                self._lnch.initiate(ticket, capabilities=self._lcaps)
                launched += 1
            except Exception as exc:
                errs.append(f"launch:{type(exc).__name__}")
        return (launched, self._is_deg())

    def run_tick(
        self,
        *,
        now_mono: float | None = None,
        live_attempts: Sequence[_pm.LiveAttemptRef] = (),
        enable_renewals: bool = True,
        enable_snapshots: bool = True,
        max_port_dispatches: int | None = None,
        capacity_digest: _k.Digest | None = None,
    ) -> DispatchTickSummary:
        """Execute one Phase 2 dispatch tick; clears ``active_borrow_grants`` in ``finally``."""
        if capacity_digest is not None:
            _req_type(capacity_digest, _k.Digest, "capacity_digest")
        now, renewed_batch = _mono(now_mono), tuple(self._renewed)
        self._renewed.clear()
        self._tick_cap_cache.clear()
        if capacity_digest is not None:
            self._tick_cap_cache[None] = capacity_digest
        sub = boosts = ren = prog = lnch = b_iss = overdue = 0
        errs: list[str] = []
        deg, acks = False, []
        try:
            self._sync_roster(errs)
            self._latch_deg(self._lane.evaluate_degraded_state())
            deg = self._st.admission_degraded.active
            for label, fn in (
                ("snapshot_overdue", lambda: self._check_overdue(now)),
                ("progress_poll", lambda: self._poll_progress(live_attempts)),
                ("local_cleanup", lambda: self._step_cleanups(now, errs)),
                ("tombstone_verify", lambda: self._step_tombstone_verifications(now, errs)),
            ):
                try:
                    res = fn()
                    overdue = res if label == "snapshot_overdue" else overdue
                    acks = res if label == "local_cleanup" else acks
                except Exception as exc:
                    self._rec_err(errs, label, exc)
            b_iss, deg = self._drain_claim_queues(now, errs)
            sub, boosts, ren, prog = self._dispatch(
                now, acks, enable_renewals, enable_snapshots, max_port_dispatches, errs
            )
            lnch, deg = self._launch_ready(errs)
        finally:
            cleared = len(self._st.active_borrow_grants)
            self._st.active_borrow_grants.clear()
            self._tick_cap_cache.clear()
        counters = self._counts
        self._counts = _TickCounters()
        return DispatchTickSummary(
            submitted_port_requests=sub,
            admitted_claims=counters.admitted_claims,
            launched_attempts=lnch,
            borrow_grants_issued=b_iss,
            borrow_grants_cleared=cleared,
            local_cleanups_queued=counters.local_cleanups_queued,
            local_cleanups_acked=counters.local_cleanups_acked,
            progress_batches_sent=prog,
            stale_completions_fenced=counters.stale_completions_fenced,
            snapshot_boosts=boosts,
            snapshot_overdue_count=overdue,
            idle_preemption_requests=counters.idle_preemption_requests,
            renewals_submitted=ren,
            renewed_bindings=renewed_batch,
            degraded_admission_active=deg,
            errors=tuple(errs),
        )

    def _collect_candidates(
        self,
        now: float,
        acks: list[_AckItem],
        do_ren: bool,
        do_snap: bool,
        busy: frozenset[_iso.BindingKey],
        errs: list[str],
    ) -> tuple[list[_iso.WorkIntent], dict[int, _PortMeta], dict[int, _iso.PortRequest[Any]]]:
        cands, metas, q_reqs = [], {}, {}

        def _add(w: _iso.WorkIntent, m: _PortMeta, q_req: _iso.PortRequest[Any] | None = None) -> None:
            cands.append(w)
            metas[id(w)] = m
            if q_req is not None:
                q_reqs[id(w)] = q_req

        def _c_ready_gates() -> None:
            for gkey, (pend, tkt) in self._ready_gates.items():
                ok, sp = pend.request.operation_kind, pend.spec
                dl, acq = pend.request.deadline_mono, sp.acquisition_id
                w = pend.work_intent or _wi(tkt.binding_key, "primary", ok, ok.value, acq.value, dl)
                m = _PortMeta(pend.request, acq_id=acq, claim_rev=_k.ExpectedRevision(tkt.committed_rev), gate_key=gkey)
                _add(w, m)

        def _c_port_q() -> None:
            for w, r in self._port_q:
                pl = r.payload
                ob_def = (
                    r.operation_kind is _OP.ADVANCE_OBLIGATION_STEP
                    and isinstance(pl, _iso.AdvanceObligationStepRequestPayload)
                    and not pl.completed_local_cleanup_acks
                    and pl.obligation_id is not None
                    and self.is_obligation_deferred(pl.obligation_id, binding_key=r.binding_key, now_mono=now)
                )
                if not ob_def:
                    auth_info = self._auth_metas.get(r.request_id)
                    _add(
                        w,
                        _PortMeta(
                            r,
                            claim_ref=self._claim_refs.get(r.request_id),
                            auth_acq_id=None if auth_info is None else auth_info[0],
                            auth_expected_rev=None if auth_info is None else auth_info[1],
                            external_owner=r.request_id in self._external_req_ids,
                        ),
                        r,
                    )

        def _c_acks() -> None:
            for w, r, k in acks:
                _add(w, _PortMeta(r, ack_key=k))

        def _c_snaps() -> None:
            for w, r, seq, b in self._snap_intents(now, busy) if do_snap else ():
                _add(w, _PortMeta(r, boost=b, snap_seq=seq))

        def _c_renewals() -> None:
            for bk in self.select_renewal_window(now, in_flight=busy) if do_ren else ():
                mach = self._mach or self._st.bindings[bk].binding.machine_name
                pl = _iso.ValidateAndRenewRegistrationRequestPayload("renew", mach, bk.binding_gen)
                w = _wi(bk, "authority", _OP.VALIDATE_AND_RENEW_REGISTRATION, "renewal", "renew")
                _add(w, _PortMeta(self._mk_req(bk, _OP.VALIDATE_AND_RENEW_REGISTRATION, pl)))

        def _c_prog() -> None:
            for w, r, pk, ps in self._prog_intents(now):
                _add(w, _PortMeta(r, prog_key=pk, prog_sample=ps))

        src_fns = (
            ("ready_gates", _c_ready_gates),
            ("cleanup_acks", _c_acks),
            ("port_q", _c_port_q),
            ("snapshots", _c_snaps),
            ("renewals", _c_renewals),
            ("progress", _c_prog),
        )
        for label, fn in src_fns:
            try:
                fn()
            except Exception as exc:
                self._rec_err(errs, f"collect_{label}", exc)
        return (cands, metas, q_reqs)

    def _drop_queued_req(self, target: _iso.PortRequest[Any]) -> None:
        self._port_q = deque(item for item in self._port_q if item[1] is not target)

    def _sync_pool_hang_fault(self, health: _iso.PoolHealthSnapshot) -> None:
        if self._faults is None:
            return
        active_ep = next(
            (
                ep
                for ep in self._faults.active
                if ep.code == _AR.EXECUTOR_HANG_LIMIT_EXCEEDED.value and ep.subject_key == "worker_pool"
            ),
            None,
        )
        if active_ep is not None:
            self._hang_ep = (active_ep.episode_id, active_ep.observation_rev)
            if type(active_ep.source_revision) is int:
                self._hang_rev = max(self._hang_rev, active_ep.source_revision)
        else:
            self._hang_ep = None
        if health.envelope == "exceeded":
            if self._hang_ep is None:
                self._hang_rev += 1
                details = {
                    "free_slot_count": health.free_slot_count,
                    "overdue_worker_count": health.overdue_worker_count,
                    "foreign_occupied_slot_count": health.foreign_occupied_slot_count,
                    "unreaped_worker_count": health.unreaped_worker_count,
                }
                rec = self._faults.record(
                    code=_AR.EXECUTOR_HANG_LIMIT_EXCEEDED,
                    subject_key="worker_pool",
                    source_revision=self._hang_rev,
                    observed_at=self._utc(),
                    details=details,
                )
                if rec is not None:
                    self._hang_ep = (rec.episode_id, rec.observation_rev)
        elif health.envelope in ("healthy", "degraded") and self._hang_ep is not None:
            self._hang_rev += 1
            if self._faults.resolve(
                episode_id=self._hang_ep[0],
                code=_AR.EXECUTOR_HANG_LIMIT_EXCEEDED,
                subject_key="worker_pool",
                expected_observation_rev=self._hang_ep[1],
                source_revision=self._hang_rev,
                resolved_at=self._utc(),
            ):
                self._hang_ep = None

    def _dispatch(
        self, now: float, acks: list[_AckItem], do_ren: bool, do_snap: bool, cap: int | None, errs: list[str]
    ) -> tuple[int, int, int, int]:
        try:
            health = self._port.health_snapshot(now_mono=now)
            free = health.free_slot_count
            self._sync_pool_hang_fault(health)
        except Exception as exc:
            self._rec_err(errs, "port_health", exc)
            return (0, 0, 0, 0)
        free = free if cap is None else min(free, max(0, cap))
        if free <= 0:
            return (0, 0, 0, 0)
        try:
            busy = self._busy()
        except Exception as exc:
            self._rec_err(errs, "port_in_flight", exc)
            return (0, 0, 0, 0)
        cands, metas, q_reqs = self._collect_candidates(now, acks, do_ren, do_snap, busy, errs)
        try:
            selected = self._arb.select(cands, in_flight=busy, free_slots=free, now_mono=now)
        except Exception as exc:
            self._rec_err(errs, "arbiter_select", exc)
            return (0, 0, 0, 0)
        tick_deadline = max(self._mono(), now) + self._io_timeout_s
        sub = boosts = ren = prog = 0
        for w in selected:
            cur = self._mono()
            if cur >= tick_deadline:
                break
            m, req = metas[id(w)], metas[id(w)].req
            op, bk, q_req = req.operation_kind, req.binding_key, q_reqs.get(id(w))
            gate_tok, pend_acq = None, None
            if m.gate_key is not None:
                pend, tkt = self._ready_gates[m.gate_key]
                try:
                    rec = self._ledger.get_responsibility(pend.spec.acquisition_id)
                except Exception as exc:
                    self._rec_err(errs, "gate_durable_read", exc, pend.spec.acquisition_id.value)
                    continue
                pl, entry = req.payload, self._st.bindings.get(bk)
                dur_ok = (
                    entry is not None
                    and isinstance(pl, _iso.CommitClaimRequestPayload)
                    and self._verify_durable_record(
                        rec,
                        expected_state=_m.LocalResponsibilityState.MAY_HAVE_SENT,
                        bk=bk,
                        task_id=pl.task_id,
                        tx_id=req.tx_id,
                        binding=entry.binding,
                        shared_root=req.canonical_shared_root,
                        payload=pl,
                    )
                )
                if not dur_ok:
                    self._ready_gates.pop(m.gate_key, None)
                    self._fence_stale(
                        pend.spec.acquisition_id, req.tx_id, req.request_id, "durable_gate_identity_mismatch"
                    )
                    continue
                dec = self._gate.verify_and_admit(tkt, self.current_authority_snapshot(tkt.binding_key), req)
                if isinstance(dec, _iso.StaleGateCompletion):
                    self._ready_gates.pop(m.gate_key, None)
                    self._fence_stale(dec.acquisition_id, dec.tx_id, dec.request_id, dec.detail, dec)
                    continue
                cur = self._mono()
                if cur >= tick_deadline:
                    break
                self._ready_gates.pop(m.gate_key, None)
                gate_tok, pend_acq = dec, pend.spec.acquisition_id
            dl = tick_deadline if req.deadline_mono is None else min(tick_deadline, req.deadline_mono)
            sub_req = replace(req, submit_deadline_mono=dl)
            try:
                if dl <= cur:
                    raise TimeoutError("Project request expired before submission")
                self._port.submit(sub_req, gate_token=gate_tok) if gate_tok is not None else self._port.submit(sub_req)
            except Exception as exc:
                ext_owner = bool(getattr(m, "external_owner", False))
                b_scope, b_cap = _supervision_backoff_policy(op, req.payload, external_owner=ext_owner)
                subject_key = _submit_fault_subject_key(bk, b_scope)
                rec: _tm.FaultRecord | None = None
                before_err_len = len(errs)
                try:
                    reason_ref = getattr(exc, "reason", None)
                    detail_msg = _safe_exception_detail(exc)
                    submit_details: dict[str, Any] = {
                        "binding_generation": bk.binding_gen.value,
                        "operation_kind": op.value,
                        "external_owner": ext_owner,
                        "budget_before_submit_ms": max(0, int((dl - cur) * 1000.0)),
                        "budget_after_submit_ms": max(0, int((dl - self._mono()) * 1000.0)),
                    }
                    if op is _OP.OBSERVE_SCOPE_STATE and isinstance(
                        raw_scope_kind := getattr(req.payload, "scope_kind", None), str
                    ):
                        submit_details["scope_kind"] = raw_scope_kind
                    if isinstance(reason_ref, _k.ReasonRef):
                        submit_details["reason_code"] = reason_ref.qualified
                    if exc.__cause__ is not None:
                        submit_details["cause_type"] = type(exc.__cause__).__name__
                    if detail_msg:
                        submit_details["detail"] = detail_msg
                    rec = self._rec_err(
                        errs,
                        f"port_submit:{op.value}",
                        exc,
                        subject_key,
                        extra_details=submit_details,
                    )
                except Exception:  # noqa: BLE001 — telemetry formatting must never abort recovery.
                    try:
                        if len(errs) == before_err_len:
                            rec = self._rec_err(errs, f"port_submit:{op.value}", exc, subject_key)
                        else:
                            rec = None
                    except Exception:  # noqa: BLE001 — fault store failure must never abort recovery.
                        if len(errs) == before_err_len:
                            errs.append(f"port_submit:{op.value}:{type(exc).__name__}")
                        rec = None
                if rec is not None:
                    self._submit_faults[(bk, op, b_scope)] = (
                        rec.episode_id,
                        rec.observation_rev,
                        rec.code,
                        rec.subject_key,
                    )
                self._arb.record_failure(bk, op, now_mono=now, backoff_scope=b_scope, cap_seconds=b_cap)
                if pend_acq is not None:
                    self._enqueue_claim_reconcile(bk, req, pend_acq, claim_rev=m.claim_rev)
                elif ext_owner:
                    if q_req is not None:
                        self._drop_queued_req(q_req)
                    self._notify_external_submit_failure(req, exc, errs)
                elif m.auth_acq_id is not None and m.auth_acq_id in self._pending_auths:
                    if q_req is not None:
                        self._drop_queued_req(q_req)
                    self._auth_metas.pop(req.request_id, None)
                    self._queue_pending_auth(self._pending_auths[m.auth_acq_id])
                elif q_req is not None and m.claim_ref is None:
                    self._drop_queued_req(q_req)
                continue
            if gate_tok is not None:
                self._counts.admitted_claims += 1
            if q_req is not None:
                self._drop_queued_req(q_req)
            self._arb.confirm_dispatched(w, now_mono=now)
            self._inflight[req.request_id], sub = m, sub + 1
            if m.ack_key is not None:
                self._ack_keys[req.request_id] = m.ack_key
                if (p := self._st.pending_local_cleanups.get(m.ack_key)) is not None:
                    p.stage = "ack_in_flight"
            if op is _OP.VALIDATE_AND_RENEW_REGISTRATION:
                ren += 1
                h = self._rhealth.setdefault(bk, RegistrationRenewalHealth(bk))
                h.status, h.last_attempt_mono = "in_flight", now
                if bk in self._roster:
                    self._roster.move_to_end(bk, last=True)
            elif op is _OP.PUBLISH_MACHINE_SNAPSHOT and m.snap_seq is not None:
                t = self._snaps.setdefault(bk, _SnapTrack())
                t.seq = t.act_seq = m.snap_seq
                t.act_req, t.act_mono, t.last_try, t.dirty, boosts = (
                    req.request_id,
                    now,
                    now,
                    False,
                    boosts + int(m.boost),
                )
            elif op is _OP.PUBLISH_PROGRESS and m.prog_key is not None:
                self._prog_buf.pop(m.prog_key, None)
                prog += 1
        return (sub, boosts, ren, prog)


__all__ = (
    "DEFAULT_CLEANUP_DEFERRAL_SECONDS",
    "DEFAULT_PORT_IO_TIMEOUT_SECONDS",
    "MAX_LAUNCHES_PER_TICK",
    "MAX_PORT_SUBMIT_BUDGET_SECONDS",
    "RENEWAL_ROTATION_WINDOW",
    "SNAPSHOT_TOP_ITEMS_LIMIT",
    "ClaimProposal",
    "DispatchCoordinator",
    "DispatchTickSummary",
    "IdlePreemptionCallback",
    "PendingSendGate",
    "RegistrationRenewalHealth",
    "RenewalStatus",
    "SnapshotProgressionItem",
)
