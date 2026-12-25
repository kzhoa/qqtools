"""Unified ``AttemptSupervisor`` orchestration shell across all 10 responsibility states.

All reconciliation decisions stay in ``reconciliation.py``, signal stepping in
``termination.py``, and receipt/evidence cleanup in ``cleanup.py``.
"""

from __future__ import annotations

import os
import stat
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from .. import kernel as _k
from .. import machine as _m
from ..storage.codec import canonical_json_digest
from ..storage.errors import (
    InvalidFileTypeError,
    IoBoundaryViolationError,
    LockOrderViolationError,
    ReadOnlyViolationError,
    RecordSizeError,
    StorageError,
    StrictJsonError,
    SymlinkRejectedError,
)
from ..storage.locks import LockHierarchy
from ..storage.store import DurableStore, open_directory_nofollow
from . import cleanup, errors, evidence, launch_gate, launcher, ports, process_probe, reconciliation, termination
from .launcher import _infer_principal_kind

COLD_START_CENSUS_MAX_RECORDS: Final[int] = 4_096
DEFAULT_LIVE_OBSERVATION_TTL_SECONDS: Final[float] = 5.0
_GUARD_ERRORS: Final = (LockOrderViolationError, IoBoundaryViolationError, ReadOnlyViolationError)
_S = _m.LocalResponsibilityState
_C = _k.PrincipalCapabilities
_HOT_ORDER: Final[dict[_m.LocalResponsibilityState, int]] = {
    _S.TERMINATING: 0,
    _S.LIVE: 1,
    _S.LAUNCH_INTENT: 2,
    _S.AUTH_PENDING: 3,
    _S.MAY_HAVE_SENT: 4,
    _S.RESERVED_UNSENT: 5,
    _S.LAUNCH_UNVERIFIABLE: 6,
}
_OBS_FIELDS: Final = tuple(f.name for f in fields(reconciliation.SharedAttemptObservation))
_OBS_STR_KEYS: Final = frozenset(
    (
        "task_phase",
        "attempt_status",
        "authority_mode",
        "termination_cause",
        "shared_outcome",
        "shared_proof_kind",
        "shared_proof_ref",
        "observed_at",
        "lease_expires_at",
        "lease_renew_at",
    )
)
_OBS_BOOL_KEYS: Final[frozenset[str]] = frozenset(
    {
        "terminate_running",
        "superseded",
        "shared_settled",
        "task_tombstone",
        "launch_consumed",
        "lease_expired",
    }
)
_SAFETY_STATES: Final = frozenset((_S.TERMINATING, _S.LIVE, _S.LAUNCH_INTENT, _S.AUTH_PENDING))
_TERM_DONE: Final = (termination.TerminationState.CONFIRMED, termination.TerminationState.SUPERSEDED)
_TERM_FINAL: Final = ("confirmed", "superseded", "deferred_uncommitted", "invalid")
_CAP_TERM: Final = _C.MUTATE_CAPACITY | _C.SEND_SIGNAL
_SYNC_METHOD: Final[dict[type[Any], str]] = {
    ports.SyncRunningRequest: "submit_sync_running",
    ports.CloseUnconsumedLaunchRequest: "submit_close_unconsumed_launch",
    ports.CommitTerminationSignalRequest: "submit_commit_termination_signal",
    ports.CommitTerminalRequest: "submit_commit_terminal",
    ports.ObserveAttemptRequest: "submit_observe_attempt",
    ports.AckReleaseDueRequest: "submit_ack_release_due",
    ports.ReconcileTxRequest: "submit_reconcile_tx",
}
_DirRow = tuple[str, int | None, str | None]
_ObsEntry = tuple[reconciliation.SharedAttemptObservation, float | None]


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _req_opt(value: object, expected: type[Any], name: str) -> None:
    if value is not None and type(value) is not expected:
        raise _k.ValidationError(f"invalid_{name}", f"{name} must be {expected.__name__} or None.")


def _rotate(items: list[_m.LocalResponsibilityRecord], cursor: int) -> list[_m.LocalResponsibilityRecord]:
    start = cursor % len(items) if items else 0
    return items[start:] + items[:start] if items else []


def has_task_evidence_on_disk(machine_root: Path, project_id: _k.ProjectId, task_id: _k.TaskId) -> bool:
    """Return True if any local evidence directory exists for ``task_id`` or cannot be proven absent."""
    proj_dir = machine_root / "evidence" / project_id.value
    prefix = f"{task_id.value}-attempt-"
    try:
        with open_directory_nofollow(proj_dir) as fd:
            with os.scandir(fd) as it:
                for entry in it:
                    if entry.name == task_id.value or entry.name.startswith(prefix):
                        return True
        return False
    except FileNotFoundError:
        return False
    except (SymlinkRejectedError, InvalidFileTypeError, OSError):
        return True


def _budgeted(budget: _k.WorkBudget, fn: Callable[[], Any], *, item: bool = True) -> tuple[bool, Any]:
    if (res := budget.reserve(max_operations=1)) is None:
        return False, None
    if item:
        budget.consume_item()
    try:
        return True, fn()
    finally:
        res.commit(actual_operations=1, actual_bytes=0)


def _parse_typed(raw: object, cls: type[Any]) -> Any:
    if type(raw) is not str:
        return raw if type(raw) is cls else None
    try:
        return cls.parse(raw) if cls is _k.AttemptId else cls(raw)
    except _k.ValidationError:
        return None


def _parse_obs_field(k: str, v: Any) -> tuple[bool, Any]:
    if k in _OBS_STR_KEYS:
        return (v is None or type(v) is str), v
    if k in _OBS_BOOL_KEYS:
        return (type(v) is bool or (k == "launch_consumed" and v is None)), v
    if k == "release_due":
        return (v is None or isinstance(v, Mapping)), v
    if k == "task_rev":
        if v is None:
            val = None
        elif type(v) is _k.Revision:
            val = v
        elif type(v) is int and not isinstance(v, bool):
            val = _k.Revision(v) if v >= 0 else None
        elif type(v) is str and v.isdigit():
            val = _k.Revision(int(v))
        else:
            val = None
    elif k == "launch_id":
        val = None if v is None else _parse_typed(v, _k.LaunchId)
    elif k == "winner_claimant":
        val = None if v is None else _parse_claimant(v)
    elif k in ("supersede_tx_id", "shared_proof_digest"):
        val = None if v is None else _parse_typed(v, _k.TxId if k == "supersede_tx_id" else _k.Digest)
    elif k == "launch_handoff_timeout_seconds":
        if v is None:
            return True, None
        try:
            raw_f = float(v) if type(v) in (int, float, str) and type(v) is not bool else None
            if raw_f is None:
                return False, None
            return True, _k.require_finite_float(raw_f, k, min_value=0.0)
        except (ValueError, _k.ValidationError):
            return False, None
    else:
        return False, None
    return (v is None or val is not None), val


def _parse_claimant(raw: object) -> _k.LaunchClaimant | None:
    if type(raw) is _k.LaunchClaimant:
        return raw
    try:
        return _k.LaunchClaimant.from_mapping(raw, field_name="winner_claimant")
    except _k.ValidationError:
        return None


@dataclass(slots=True)
class _DirIter:
    label: str
    cm: Any = None
    it: Any = None

    def close(self) -> None:
        it, cm, self.it, self.cm = self.it, self.cm, None, None
        try:
            if it is not None:
                it.close()
        finally:
            if cm is not None:
                cm.__exit__(None, None, None)

    def __del__(self) -> None:
        self.close()


@dataclass(slots=True)
class _OrphanScanState:
    active: bool = False
    proj_dir: _DirIter | None = None
    active_proj: str | None = None
    att_dir: _DirIter | None = None
    orphans: set[str] = field(default_factory=set)
    corrupt: set[str] = field(default_factory=set)

    def close(self) -> None:
        for di in (self.att_dir, self.proj_dir):
            if di is not None:
                di.close()
        self.att_dir = self.proj_dir = None


class AttemptSupervisor:
    """Orchestrates cold-start census, Phase 0 safety stepping, reconciliation, and drain."""

    def __init__(
        self,
        *,
        machine_root: Path,
        instance_id: _k.InstanceId,
        capabilities: _k.PrincipalCapabilities,
        responsibilities: ports.ResponsibilitySink,
        sync_sink: ports.ExecutionSyncSink,
        launcher: launcher.DetachedRunnerLauncher | None = None,
        diagnostics: ports.DiagnosticSink | None = None,
        locks: LockHierarchy | None = None,
        storage: DurableStore | None = None,
        launch_handoff_timeout_seconds: float = 30.0,
        live_observation_ttl_seconds: float = DEFAULT_LIVE_OBSERVATION_TTL_SECONDS,
        release_offer_fn: (
            Callable[[_k.AcquisitionId, _k.ExpectedRevision, _m.ReservationMatch], _m.ReleaseOfferOutcome] | None
        ) = None,
        now_utc_fn: Callable[[], str] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
    ) -> None:
        if (
            not isinstance(machine_root, Path)
            or type(instance_id) is not _k.InstanceId
            or type(capabilities) is not _k.PrincipalCapabilities
        ):
            raise _k.ValidationError("invalid_supervisor_args", "invalid machine_root, instance_id, or capabilities.")
        if launcher is not None and _C.SPAWN_RUNNER not in capabilities:
            raise _k.CapabilityDeniedError(
                principal=_infer_principal_kind(capabilities),
                delegator=None,
                required=_C.SPAWN_RUNNER,
                granted=capabilities,
                operation="AttemptSupervisor",
            )
        t_lim = _k.require_finite_float(launch_handoff_timeout_seconds, "launch_handoff_timeout_seconds", min_value=0.0)
        ttl_s = _k.require_finite_float(live_observation_ttl_seconds, "live_observation_ttl_seconds", min_value=0.0)
        if (now_utc_fn and not callable(now_utc_fn)) or (monotonic_fn and not callable(monotonic_fn)):
            raise _k.ValidationError("invalid_clock_fn", "clock callbacks must be callable or None.")
        self._root, self._instance_id, self._capabilities = machine_root, instance_id, capabilities
        self._responsibilities, self._sync_sink = responsibilities, sync_sink
        self._launcher, self._diagnostics = launcher, diagnostics
        self._locks, self._storage = locks or LockHierarchy(), storage or DurableStore()
        self._handoff_timeout_s, self._live_obs_ttl_s = t_lim, ttl_s
        self._release_offer_fn = release_offer_fn
        self._is_claim_active: Callable[[_k.AcquisitionId], bool] | None = None
        self._now_fn: Callable[[], str] = now_utc_fn or _now_utc
        self._mono_fn: Callable[[], float] = monotonic_fn or time.monotonic
        self._cleanup = cleanup.EvidenceCleanupCoordinator(
            machine_root=self._root, locks=self._locks, storage=self._storage, responsibilities=self._responsibilities
        )
        self._records: dict[_k.AcquisitionId, _m.LocalResponsibilityRecord] = {}
        self._startup_complete = self._admission_backpressure = False
        self._capacity_uncertain = self._refresh_indeterminate = False
        self._orphan_evidence_dirs: tuple[str, ...] = ()
        self._orphan = _OrphanScanState()
        self._obs: dict[_k.AcquisitionId | tuple[_k.ProjectId, _k.AttemptId], _ObsEntry] = {}
        self._reconcile_backoff: dict[_k.AcquisitionId, tuple[int, float]] = {}
        self._pending_sync: dict[_k.RequestId, tuple[Any, ...]] = {}
        self._committed_terms: dict[tuple[_k.ProjectId, _k.AttemptId, str], None] = {}
        self._sigterm_deadlines: dict[tuple[_k.ProjectId, _k.AttemptId, str], float] = {}
        self._pending_terms: dict[_k.AcquisitionId, list[str]] = {}
        self._pending_probes: set[_k.AcquisitionId] = set()
        self._retired_attempt_keys: list[tuple[_k.ProjectId, _k.AttemptId]] = []
        self._safety_cursor, self._cursors, self._tier_phase = 0, [0, 0, 0], 0
        self._flush_first, self._last_quiescent = [True, True], None

    @property
    def is_startup_complete(self) -> bool:
        """Return True only after census and orphan evidence scan both complete."""
        return self._startup_complete

    @property
    def admission_backpressure(self) -> bool:
        """Return True when cold-start census hit or exceeded the 4,096-record cap."""
        return self._admission_backpressure

    @property
    def _is_census_trustworthy(self) -> bool:
        bad = self._admission_backpressure or self._capacity_uncertain or self._refresh_indeterminate
        return self._startup_complete and not bad

    def _can_term(self) -> bool:
        return (self._capabilities.value & _CAP_TERM.value) == _CAP_TERM.value

    def _principal(self) -> _m.CleanupPrincipalLiteral:
        return "live_agent" if _C.MUTATE_CAPACITY in self._capabilities else "cli_drain"

    def _fault(self, code: str, reason: _k.ReasonRef | None = None, details: Mapping[str, Any] | None = None) -> None:
        if self._diagnostics is not None:
            ref = _k.ReasonRef(errors.EXECUTION_REASON_NAMESPACE, code) if reason is None else reason
            self._diagnostics.record_fault(code, ref, details=details)

    def _unlink_local(self, acq_id: _k.AcquisitionId) -> None:
        rec = self._records.pop(acq_id, None)
        self._obs.pop(acq_id, None)
        self._reconcile_backoff.pop(acq_id, None)
        self._pending_terms.pop(acq_id, None)
        self._pending_probes.discard(acq_id)
        if rec is not None and rec.identity.attempt_id is not None:
            att_key = (rec.identity.project_id, rec.identity.attempt_id)
            self._obs.pop(att_key, None)
            self._retired_attempt_keys.append(att_key)
            for dkey in [k for k in self._sigterm_deadlines if k[:2] == att_key]:
                self._sigterm_deadlines.pop(dkey, None)

    def drain_retired_attempt_keys(self) -> tuple[tuple[_k.ProjectId, _k.AttemptId], ...]:
        """Drain and return ``(project_id, attempt_id)`` pairs unlinked since the last drain."""
        if not self._retired_attempt_keys:
            return ()
        items = tuple(self._retired_attempt_keys)
        self._retired_attempt_keys.clear()
        return items

    def _tier_lists(self) -> tuple[list[_m.LocalResponsibilityRecord], ...]:
        hot, warm, cold = [], [], []
        for rec in self._records.values():
            (hot if rec.tier == "HOT" else (warm if rec.tier == "DRAIN_SHARED" else cold)).append(rec)
        hot.sort(key=lambda r: (_HOT_ORDER[r.state], r.acquisition_id.value))
        warm.sort(key=lambda r: r.acquisition_id.value)
        cold.sort(key=lambda r: r.acquisition_id.value)
        return hot, warm, cold

    def _census_status(
        self, complete: bool, total: int, corrupt: tuple[str, ...] | None = None, *, busy: bool = False
    ) -> ports.CensusStatus:
        hot, warm, cold = self._tier_lists()
        bad = tuple(sorted(self._orphan.corrupt)) if corrupt is None else corrupt
        return ports.CensusStatus(
            census_complete=complete,
            total_records=total,
            hot_count=len(hot),
            drain_shared_count=len(warm),
            cleanup_count=len(cold),
            orphan_evidence_dirs=self._orphan_evidence_dirs,
            corrupt_files=bad,
            backpressure_active=self._admission_backpressure,
            capacity_uncertain=self._capacity_uncertain,
            deferred_lock_busy=busy,
        )

    def _open_dir_iter(self, path: Path, label: str) -> _DirIter | None:
        cm, entered = open_directory_nofollow(path), False
        try:
            fd = cm.__enter__()
            entered = True
            return _DirIter(label, cm, os.scandir(fd))
        except FileNotFoundError:
            if entered:
                cm.__exit__(None, None, None)
            return None
        except (SymlinkRejectedError, InvalidFileTypeError, OSError) as exc:
            if entered:
                cm.__exit__(None, None, None)
            self._orphan.corrupt.add(f"{label}:{type(exc).__name__}")
            return None

    def _next_dir_row(self, di: _DirIter) -> _DirRow | None:
        try:
            entry = next(di.it, None)
        except OSError as exc:
            return "", None, type(exc).__name__
        if entry is None:
            return None
        try:
            return entry.name, entry.stat(follow_symlinks=False).st_mode, None
        except FileNotFoundError:
            return "", None, None
        except OSError as exc:
            return entry.name, None, type(exc).__name__

    def _finish_orphan_step(self, *, done: bool) -> bool:
        self._orphan_evidence_dirs = tuple(sorted(self._orphan.orphans))
        if done:
            self._orphan.active = False
        return done

    def _scan_orphan_evidence(self, budget: _k.WorkBudget) -> bool:
        if not self._orphan.active:
            self._orphan.close()
            self._orphan = _OrphanScanState(active=True)
        st, ev_root = self._orphan, self._root / "evidence"
        tracked = {
            (r.identity.project_id.value, r.identity.attempt_id.value)
            for r in self._records.values()
            if r.identity.attempt_id
        }
        while True:
            is_proj = st.active_proj is None
            attr, di = ("proj_dir", st.proj_dir) if is_proj else ("att_dir", st.att_dir)
            if di is None:
                path, label = (
                    (ev_root, "evidence") if is_proj else (ev_root / st.active_proj, f"evidence/{st.active_proj}")
                )  # type: ignore[operator]
                ok, di = _budgeted(budget, lambda p=path, lb=label: self._open_dir_iter(p, lb), item=False)
                if not ok:
                    return self._finish_orphan_step(done=False)
                setattr(st, attr, di)
            ok, row = (True, None) if di is None else _budgeted(budget, lambda d=di: self._next_dir_row(d), item=False)
            if not ok:
                return self._finish_orphan_step(done=False)
            if row is None or (row[0] == "" and row[2] is not None):
                if row is not None and di is not None:
                    st.corrupt.add(f"{di.label}:{row[2]}")
                if di is not None:
                    di.close()
                setattr(st, attr, None)
                if is_proj:
                    return self._finish_orphan_step(done=True)
                st.active_proj = None
                continue
            if row[0] == "":
                continue
            name, mode, err = row
            if err is not None or mode is None or stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
                st.corrupt.add(f"{di.label}/{name}:{err or 'missing'}" if err or mode is None else f"{di.label}/{name}")
            elif is_proj:
                st.active_proj = name
            elif (st.active_proj, name) not in tracked:
                st.orphans.add(f"{st.active_proj}/{name}")

    def preauth_resumable_claims(self) -> tuple[tuple[_k.AcquisitionId, _k.ProjectId, _k.Revision | None], ...]:
        """Return verified incumbent ``AUTH_PENDING`` claims eligible to resume ``AuthorizeLaunch`` after restart."""
        now_utc = self._now_fn() if hasattr(self, "_now_fn") else _now_utc()
        resumable: list[tuple[_k.AcquisitionId, _k.ProjectId, _k.Revision | None]] = []
        for acq, rec in self._records.items():
            if rec.state is not _S.AUTH_PENDING or rec.execution.launch_id is not None:
                continue
            obs_entry = self._obs.get(acq)
            if obs_entry is None:
                continue
            obs = obs_entry[0]
            if (
                obs.observed
                and obs.attempt_status == "claimed"
                and obs.authority_mode in (_k.AuthorityMode.BOUNDED_LEASE.value, _k.AuthorityMode.HOLDER_BOUND.value)
                and obs.launch_id is None
                and obs.launch_consumed is not True
                and not obs.shared_settled
                and (
                    obs.authority_mode == _k.AuthorityMode.HOLDER_BOUND.value
                    or not reconciliation.is_prelaunch_lease_expired(obs, now_utc)
                )
            ):
                resumable.append((acq, rec.identity.project_id, obs.task_rev))
        return tuple(resumable)

    def cold_start_census(self, budget: _k.WorkBudget) -> ports.CensusStatus:
        """Load responsibility census (4,096 cap) and incrementally scan ``evidence/`` for orphans."""
        rc, cap = self._responsibilities.read_census, COLD_START_CENSUS_MAX_RECORDS
        ok, raw = _budgeted(budget, lambda: rc(max_records=cap, blocking=False), item=False)
        if not ok:
            return self._census_status(False, len(self._records))
        if isinstance(raw, _m.BusyLockYield):
            return self._census_status(False, len(self._records), busy=True)
        if not isinstance(raw, _m.CensusSnapshot):
            raise _k.ValidationError("invalid_census_result", f"Unexpected read_census result: {type(raw).__name__}.")
        s = raw.summary
        self._records = {rec.acquisition_id: rec for rec in raw.records}
        self._refresh_indeterminate = False
        over_cap = len(raw.records) >= cap or s.total_records > cap
        self._admission_backpressure = s.backpressure_active or s.capacity_uncertain or over_cap
        scan_done = self._scan_orphan_evidence(budget)
        corrupt = tuple(sorted({*s.corrupt_files, *self._orphan.corrupt}))
        self._capacity_uncertain = s.capacity_uncertain or bool(corrupt)
        if self._orphan_evidence_dirs:
            self._fault("orphan_evidence_dir", details={"orphan_evidence_dirs": self._orphan_evidence_dirs})
        if corrupt:
            self._fault("census_corrupt_files", details={"corrupt_files": corrupt})
        self._startup_complete = s.census_complete and scan_done
        return self._census_status(self._startup_complete, max(s.total_records, len(self._records)), corrupt)

    def _term_ctx(self, p: _k.ProjectId, a: _k.AttemptId) -> dict[str, Any]:
        return {"project_id": p, "attempt_id": a, "locks": self._locks, "storage": self._storage, "blocking": False}

    def _flush_committed_terms(self, budget: _k.WorkBudget) -> tuple[int, bool]:
        if not self._can_term():
            return 0, False
        r, now, deferred = self._root, self._now_fn(), 0
        fn = termination.mark_termination_shared_committed
        for item in list(self._committed_terms):
            ctx = self._term_ctx(item[0], item[1])
            try:
                ok, upd = _budgeted(budget, lambda it=item, c=ctx: fn(r, decision_id=it[2], committed_at=now, **c))
            except _GUARD_ERRORS:
                raise
            except (errors.ExecutionError, StorageError, OSError) as exc:
                self._committed_terms.pop(item, None)
                self._fault("termination_commit_failed", details={"decision_id": item[2], "error": str(exc)})
                continue
            if not ok:
                return deferred, True
            self._committed_terms.pop(item, None)
            if upd is None:
                deferred += 1
                self._committed_terms[item] = None
            else:
                tgt = item[:2]
                for k, rc in self._records.items():
                    if (rc.identity.project_id, rc.identity.attempt_id) == tgt:
                        self._pending_terms.pop(k, None)
                        self._pending_probes.discard(k)
        return deferred, False

    def _flush_order(self, slot: int, has_work: bool, budget: _k.WorkBudget) -> tuple[bool, bool]:
        first = self._flush_first[slot]
        if self._can_term() and self._committed_terms and has_work and budget.can_admit(max_operations=1):
            self._flush_first[slot] = not first
        return (True, False) if first else (False, True)

    def _run_probe(self, rec: _m.LocalResponsibilityRecord, budget: _k.WorkBudget) -> tuple[int, bool]:
        pi, clm = rec.execution.process_identity, rec.execution.launch_claimant
        if pi is None and clm is None:
            self._pending_probes.discard(rec.acquisition_id)
            return 0, False
        fn = process_probe.probe_process_group if pi is not None else process_probe.probe_claimant_process
        if not _budgeted(budget, lambda: fn(pi if pi is not None else clm))[0]:  # type: ignore[arg-type]
            return 0, True
        self._pending_probes.discard(rec.acquisition_id)
        return 1, False

    def _step_safety_record(
        self, rec: _m.LocalResponsibilityRecord, budget: _k.WorkBudget
    ) -> tuple[int, int, int, bool]:
        probed = advanced = deferred = 0
        acq, p, a, stepped = rec.acquisition_id, rec.identity.project_id, rec.identity.attempt_id, False
        if rec.state not in (_S.LIVE, _S.TERMINATING):
            self._pending_probes.discard(acq)
        elif acq in self._pending_probes:
            p_n, exh = self._run_probe(rec, budget)
            return p_n, 0, 0, exh
        eligible = self._can_term() and a is not None and rec.state in (_S.TERMINATING, _S.LIVE)
        pending = self._pending_terms.get(acq) if eligible else self._pending_terms.pop(acq, [])
        if eligible and pending is None:
            ls = termination.list_termination_decisions
            try:
                ok, decs = _budgeted(budget, lambda: ls(self._root, p, a, storage=self._storage), item=False)  # type: ignore[arg-type]
            except (errors.EvidenceCorruptError, OSError) as exc:
                self._fault("termination_scan_failed", details={"attempt_id": a.value, "error": str(exc)})  # type: ignore[union-attr]
                ok, decs = True, ()
            if not ok:
                return 0, 0, 0, True
            cm = termination.SharedCommitmentState.COMMITTED
            pending = [d.decision_id for d in decs if d.shared_commitment is cm and d.state not in _TERM_DONE]
            if pending:
                self._pending_terms[acq] = pending
            else:
                self._pending_probes.add(acq)
        r, now, mono, step_fn = self._root, self._now_fn(), self._mono_fn(), termination.step_termination_signal
        ctx = self._term_ctx(p, a) if eligible and pending else {}
        while eligible and pending:
            did = pending[0]
            try:
                ok, out = _budgeted(
                    budget,
                    lambda d=did: step_fn(
                        r, decision_id=d, now_utc=now, now_mono=mono, sigterm_deadlines=self._sigterm_deadlines, **ctx
                    ),
                )
            except _GUARD_ERRORS:
                raise
            except (errors.ExecutionError, StorageError, OSError) as exc:
                pending.pop(0)
                self._fault("termination_action_failed", details={"decision_id": did, "error": str(exc)})
                continue
            if not ok:
                return probed, advanced, deferred, True
            stepped, busy = True, out.status == "deferred_lock_busy"
            deferred, probed = deferred + int(busy), probed + int(not busy)
            advanced += int(out.status in ("sigterm_sent", "sigkill_sent", "confirmed"))
            if out.status in _TERM_FINAL:
                pending.pop(0)
            else:
                pending.append(pending.pop(0))
                break
        if eligible and not pending:
            self._pending_terms.pop(acq, None)
        if not stepped:
            p_n, exh = self._run_probe(rec, budget)
            return probed + p_n, advanced, deferred, exh
        return probed, advanced, deferred, False

    def step_local_safety_path(self, budget: _k.WorkBudget) -> ports.SafetyStepResult:
        """Phase 0 safety path: probes and signals under Rank 60 only (zero Rank 40/sync calls)."""
        if not budget.can_admit(max_operations=1):
            return ports.SafetyStepResult(budget_exhausted=True)
        cands = sorted(
            (r for r in self._records.values() if r.state in _SAFETY_STATES),
            key=lambda r: (_HOT_ORDER[r.state], r.acquisition_id.value),
        )
        probed_count = 0
        signals_advanced = 0
        deferred_lock_busy = 0
        budget_exhausted = False
        for is_flush in self._flush_order(0, bool(cands), budget):
            if budget_exhausted:
                break
            if is_flush:
                flush_deferred, budget_exhausted = self._flush_committed_terms(budget)
                deferred_lock_busy += flush_deferred
                continue
            for rec in _rotate(cands, self._safety_cursor):
                if not budget.can_admit(max_operations=1):
                    budget_exhausted = True
                    break
                rec_probed, rec_advanced, rec_deferred, budget_exhausted = self._step_safety_record(rec, budget)
                self._safety_cursor = (self._safety_cursor + 1) % len(cands)
                probed_count += rec_probed
                signals_advanced += rec_advanced
                deferred_lock_busy += rec_deferred
                if budget_exhausted:
                    break
        return ports.SafetyStepResult(
            probed_count=probed_count,
            signals_advanced=signals_advanced,
            deferred_lock_busy=deferred_lock_busy,
            budget_exhausted=budget_exhausted,
        )

    def _drain_completed(self) -> tuple[Any, ...]:
        applied = dropped = 0
        unlinked: set[_k.AcquisitionId] = set()
        advanced: dict[_k.AcquisitionId, _m.LocalResponsibilityRecord] = {}
        for ev in self._responsibilities.poll_completed_transitions():
            if type(ev) is not ports.CompletedTransitionEvent:
                continue
            if ev.owner_instance_id != self._instance_id or ev.stale_completion:
                dropped += 1
                continue
            if isinstance(ev.outcome, (_m.RecordUnlinked, _m.TransitionNotFound)):
                self._unlink_local(ev.acquisition_id)
                unlinked.add(ev.acquisition_id)
                applied += 1
            elif ev.record is not None or isinstance(ev.outcome, _m.TransitionApplied):
                if ev.record is not None:
                    self._records[ev.acquisition_id] = advanced[ev.acquisition_id] = ev.record
                applied += int(ev.record is None or ev.outcome is None or isinstance(ev.outcome, _m.TransitionApplied))
        return applied, dropped, unlinked, advanced

    def _store_obs(self, acq: Any, proj: Any, att: Any, obs: Any, mono: float | None = None) -> None:
        if acq is not None:
            self._obs[acq] = (obs, mono)
        if proj is not None and att is not None:
            self._obs[(proj, att)] = (obs, mono)

    def _lookup_obs(self, rec: _m.LocalResponsibilityRecord) -> _ObsEntry | None:
        entry = self._obs.get(rec.acquisition_id)
        if entry is None and rec.identity.attempt_id is not None:
            return self._obs.get((rec.identity.project_id, rec.identity.attempt_id))
        return entry

    def _merge_sync_result(self, res: ports.ExecutionSyncResult, budget: _k.WorkBudget) -> int:
        p, meta = res.payload, self._pending_sync.pop(res.request_id, None)
        acq = meta[0] if meta else _parse_typed(p.get("acquisition_id"), _k.AcquisitionId)
        proj = meta[1] if meta else _parse_typed(p.get("project_id"), _k.ProjectId)
        att = meta[2] if meta else _parse_typed(p.get("attempt_id"), _k.AttemptId)
        op_kind, did = (meta[3], meta[4]) if meta else (p.get("operation_kind"), p.get("decision_id"))
        ok = res.authority_status is _k.AuthorityStatus.CURRENT and res.effect_status is _k.EffectStatus.COMMITTED
        if op_kind == "commit_termination_signal" and ok and proj and att and type(did) is str:
            self._committed_terms[(proj, att, did)] = None
            return self._flush_committed_terms(budget)[0]
        if acq is None and (proj is None or att is None):
            return 0
        prev_entry = self._obs.get(acq if acq is not None else (proj, att))  # type: ignore[arg-type]
        is_obs = op_kind == "observe_attempt"
        obs_map: dict[str, Any] = (
            {} if is_obs or not prev_entry else {n: getattr(prev_entry[0], n) for n in _OBS_FIELDS}
        )

        def clear_obs(fields_map: Mapping[str, Any] | None = None) -> int:
            self._store_obs(acq, proj, att, reconciliation.SharedAttemptObservation(**(fields_map or {})))
            return 0

        if op_kind == "reconcile_tx":
            is_definitive_reconcile = res.authority_status is _k.AuthorityStatus.CURRENT and res.effect_status not in (
                _k.EffectStatus.UNKNOWN,
                _k.EffectStatus.PARTIAL,
            )
            if not is_definitive_reconcile:
                for rk in (
                    "reconcile_authority_status",
                    "reconcile_effect_status",
                    "reconcile_decision",
                    "reconcile_attempt_id",
                    "reconcile_fencing_token",
                ):
                    obs_map.pop(rk, None)
                if acq is not None:
                    prior_failures = self._reconcile_backoff.get(acq, (0, 0.0))[0]
                    failures = prior_failures + 1
                    delay = _k.compute_backoff_delay(
                        failures,
                        initial_seconds=0.5,
                        max_seconds=60.0,
                        jitter_ratio=0.0,
                    )
                    self._reconcile_backoff[acq] = (failures, self._mono_fn() + delay)
                return clear_obs(obs_map | {"observed": False})
            if acq is not None:
                self._reconcile_backoff.pop(acq, None)
            obs_map["reconcile_authority_status"] = res.authority_status
            obs_map["reconcile_effect_status"], obs_map["reconcile_decision"] = res.effect_status, res.decision_status
            if (raw_att := p.get("attempt_id")) is not None and (parsed_att := _parse_typed(raw_att, _k.AttemptId)):
                obs_map["reconcile_attempt_id"] = parsed_att
            if (raw_ft := p.get("fencing_token")) is not None:
                if type(raw_ft) is _k.FencingToken:
                    obs_map["reconcile_fencing_token"] = raw_ft
                elif type(raw_ft) is int and not isinstance(raw_ft, bool) and raw_ft > 0:
                    obs_map["reconcile_fencing_token"] = _k.FencingToken(raw_ft)
        bad_obs = is_obs and (
            res.effect_status in (_k.EffectStatus.UNKNOWN, _k.EffectStatus.PARTIAL)
            or p.get("verdict") != _k.ProofVerdict.VERIFIED.value
            or p.get("scope_kind") != "attempt"
            or p.get("observation_invalid") is True
        )
        if res.authority_status is not _k.AuthorityStatus.CURRENT or bad_obs:
            return clear_obs(None if is_obs else obs_map | {"observed": False})
        if op_kind in (
            "commit_terminal",
            "historical_terminal",
            "close_unconsumed_launch",
            "ack_release_due",
            "commit_termination_signal",
        ) and (not ok or res.decision_status is _k.TxDecisionStatus.SEALED_REJECTED):
            return clear_obs(obs_map | {"observed": False})
        if op_kind == "renew_lease":
            raw_exp = p.get("lease_expires_at")
            valid_exp = type(raw_exp) is str and _k.is_valid_utc_timestamp(raw_exp)
            if not (ok and p.get("accepted") is True and valid_exp):
                return clear_obs(obs_map | {"observed": False})
            raw_renew_at = p.get("lease_renew_at")
            next_renew_at: str | None = None
            needs_refresh = False
            if type(raw_renew_at) is str and _k.is_valid_utc_timestamp(raw_renew_at):
                next_renew_at = raw_renew_at
            elif prev_entry is not None and prev_entry[0].lease_expires_at and prev_entry[0].lease_renew_at:
                margin = _k.parse_utc_strict(prev_entry[0].lease_expires_at) - _k.parse_utc_strict(
                    prev_entry[0].lease_renew_at
                )
                if margin.total_seconds() > 0.0:
                    candidate_dt = _k.parse_utc_strict(raw_exp) - margin
                    if candidate_dt > _k.parse_utc_strict(self._now_fn()):
                        next_renew_at = _k.format_utc_seconds(candidate_dt)
                    else:
                        needs_refresh = True
            obs_map["lease_expires_at"] = raw_exp
            obs_map["lease_renew_at"] = next_renew_at
            if needs_refresh:
                obs_map["observed"] = False
            stamp = prev_entry[1] if prev_entry and obs_map.get("observed") else None
            try:
                self._store_obs(acq, proj, att, reconciliation.SharedAttemptObservation(**obs_map), stamp)
            except _k.ValidationError:
                return clear_obs(obs_map | {"observed": False})
            return 0
        obs_count = 0
        for k, v in p.items():
            if k not in _OBS_FIELDS or k == "observed":
                continue
            ok_val, val = _parse_obs_field(k, v)
            if not ok_val:
                if is_obs:
                    return clear_obs()
                continue
            obs_map[k], obs_count = val, obs_count + 1
        if is_obs and obs_count == 0:
            return clear_obs()
        stamp = None
        if is_obs:
            obs_map["observed"], stamp = True, self._mono_fn()
        elif op_kind == "publish_running" and ok:
            if p.get("accepted") is False:
                return clear_obs(obs_map | {"observed": False})
            if p.get("attempt_status") is None:
                obs_map["attempt_status"] = "running"
            stamp = prev_entry[1] if prev_entry and obs_map.get("observed") else None
        elif op_kind == "expire_prelaunch":
            obs_map["observed"] = False
            stamp = None
        elif op_kind in ("commit_terminal", "historical_terminal", "close_unconsumed_launch") and ok:
            pk = ("shared_proof_kind", "shared_proof_ref", "shared_proof_digest")
            obs_map["observed"] = obs_map.get("shared_settled") is True and all(obs_map.get(k) is not None for k in pk)
            stamp = self._mono_fn() if obs_map["observed"] else None
        elif op_kind == "ack_release_due" and ok and "release_due" not in p:
            obs_map["observed"] = False
        try:
            self._store_obs(acq, proj, att, reconciliation.SharedAttemptObservation(**obs_map), stamp)
        except _k.ValidationError:
            if is_obs:
                clear_obs()
        return 0

    def _refresh_records(self, unlinked: set[Any], advanced: dict[Any, Any]) -> None:
        raw_it = self._responsibilities.iter_responsibilities()
        if isinstance(raw_it, _m.BusyLockYield):
            self._refresh_indeterminate = True
            retained = {k: v for k, v in self._records.items() if k not in unlinked}
            self._records = {**retained, **{k: v for k, v in advanced.items() if k not in unlinked}}
            return
        self._refresh_indeterminate = False
        it = (r for r in raw_it if r.acquisition_id not in unlinked)
        seen = {r.acquisition_id: (n if (n := advanced.get(r.acquisition_id)) and n.rev >= r.rev else r) for r in it}
        self._records = {**{k: v for k, v in advanced.items() if k not in unlinked}, **seen}
        live_ids = set(self._records)
        for stale_acq in [acq for acq in self._reconcile_backoff if acq not in live_ids]:
            self._reconcile_backoff.pop(stale_acq, None)

    def _read_spawn_failed(self, p: _k.ProjectId, a: _k.AttemptId) -> Mapping[str, Any] | None:
        return evidence.read_launch_spawn_failed(self._root, p, a, reader=self._storage.read_json_limited)

    def _load_bundle(self, p: _k.ProjectId, a: _k.AttemptId) -> reconciliation.EvidenceBundle:
        root, ev = self._root, evidence
        names = ("read_intent_pending", "read_launch_aborted", "read_launch_intent", "read_registration", "read_exit")
        try:
            with open_directory_nofollow(ev.attempt_evidence_dir(root, p, a)):
                decs = termination.list_termination_decisions(root, p, a, storage=self._storage)
                spawn_failed = self._read_spawn_failed(p, a)
                return reconciliation.EvidenceBundle(
                    *(getattr(ev, n)(root, p, a) for n in names),
                    decs,
                    spawn_failed=spawn_failed,
                )
        except FileNotFoundError:
            return reconciliation.EvidenceBundle()
        except (SymlinkRejectedError, InvalidFileTypeError, errors.EvidenceCorruptError, OSError):
            return reconciliation.EvidenceBundle(evidence_dir_readable=False, missing_files_proven_enoent=False)

    def _probe_record(self, rec: Any, bundle: Any, obs: Any) -> tuple[Any, Any]:
        reg, ex = bundle.registration, bundle.exit_record
        pi = rec.execution.process_identity or (reg and reg.process_identity) or (ex and ex.process_identity)
        pgid_probe = process_probe.probe_process_group(pi) if pi is not None else None
        clm = (
            rec.execution.launch_claimant
            or (bundle.intent_pending and bundle.intent_pending.claimant)
            or (bundle.intent and bundle.intent.claimant)
            or (obs and obs.winner_claimant)
        )
        if clm is not None:
            return process_probe.probe_claimant_process(clm), pgid_probe
        if pi is not None and pi.wrapper_pid is not None and pi.wrapper_start_ticks is not None:
            wp, w_pid, w_st = process_probe.probe_wrapper_process, pi.wrapper_pid, pi.wrapper_start_ticks
            return wp(host_id=pi.host_id, boot_id=pi.boot_id, pid_ns=pi.pid_ns, pid=w_pid, start_ticks=w_st), pgid_probe
        if (
            rec.state in (_S.AUTH_PENDING, _S.LAUNCH_INTENT)
            and bundle.missing_files_proven_enoent
            and bundle.intent_pending is None
            and bundle.intent is None
            and bundle.registration is None
            and bundle.exit_record is None
            and not self._handoff_active(rec.acquisition_id)
        ):
            return (
                process_probe.ProcessProbeResult(
                    verdict=process_probe.ProbeVerdict.ABSENT,
                    reason=_k.ReasonRef("execution", "no_wrapper_recorded"),
                    exact_state="no_wrapper_recorded",
                ),
                pgid_probe,
            )
        return None, pgid_probe

    def _expire_handoffs(self) -> None:
        if self._launcher is not None:
            self._launcher.handoff_tracker().expire_overdue(self._mono_fn())

    def _handoff_active(self, acquisition_id: _k.AcquisitionId) -> bool:
        if self._launcher is None:
            return False
        self._expire_handoffs()
        if self._launcher.handoff_membership_snapshot().pending_count == 0:
            return False
        h = self._launcher.handoff_tracker().get_handle(acquisition_id)
        return h is not None and h.is_pending

    def _submit_sync(self, rec: _m.LocalResponsibilityRecord, req: reconciliation.SharedSyncRequest) -> int:
        key = ports.sync_operation_key_for_request(req)
        if key in self._sync_sink.inflight_keys():
            return 0
        idn = rec.identity
        row = (rec.acquisition_id, idn.project_id, idn.attempt_id, key.operation_kind, key.decision_id)
        self._pending_sync[getattr(self._sync_sink, _SYNC_METHOD[type(req)])(req).request_id] = row
        return 1

    def _submit_transition(self, act: reconciliation.SubmitResponsibilityTransition) -> int:
        acq, rev, tr = act.acquisition_id, act.expected_rev, act.transition
        op_id = _k.OperationId(
            f"sup-{canonical_json_digest({'acq': acq.value, 'rev': rev.value.value, 'tx': type(tr).__name__, 'code': act.reason.code})[:24]}"
        )
        out = self._responsibilities.submit_transition(acq, rev, tr, capabilities=self._capabilities, op_id=op_id)
        if isinstance(out, ports.TransitionSubmitted):
            return 1
        if isinstance(out, ports.TransitionAppliedImmediate):
            if isinstance(out.outcome, _m.TransitionApplied):
                self._records[acq] = out.outcome.record
                return 1
            if isinstance(out.outcome, (_m.RecordUnlinked, _m.TransitionNotFound)):
                self._unlink_local(acq)
                return 1
        elif isinstance(out, ports.TransitionRejectedImmediate):
            details = {"acquisition_id": acq.value, "detail": out.detail}
            self._fault("responsibility_transition_rejected", out.reason, details)
        return 0

    def _exec_termination(self, act: reconciliation.CreateOrAdvanceTermination, *, allow_local: bool) -> int:
        if not self._can_term():
            return 0
        r, ctx = self._root, self._term_ctx(act.project_id, act.attempt_id)
        now, did, t = self._now_fn(), act.decision_id or "", termination
        try:
            if act.mark_superseded:
                return int(t.mark_termination_superseded(r, decision_id=did, superseded_at=now, **ctx) is None)
            if act.mark_shared_committed:
                return int(t.mark_termination_shared_committed(r, decision_id=did, committed_at=now, **ctx) is None)
            if act.step_signal:
                res = t.step_termination_signal(
                    r,
                    decision_id=did,
                    now_utc=now,
                    now_mono=self._mono_fn(),
                    sigterm_deadlines=self._sigterm_deadlines,
                    **ctx,
                )
                return int(res.status == "deferred_lock_busy")
            if not allow_local:
                return 0
            decision, _ = t.create_or_load_termination_decision(
                r,
                project_id=act.project_id,
                binding_gen=act.binding_gen,
                acquisition_id=act.acquisition_id,
                task_id=act.task_id,
                attempt_id=act.attempt_id,
                fencing_token=act.fencing_token,
                cause=act.cause,
                process_identity=act.process_identity,
                now_utc=now,
                locks=self._locks,
                storage=self._storage,
                blocking=False,
            )
            return int(decision is None)
        except _GUARD_ERRORS:
            raise
        except (errors.ExecutionError, StorageError, OSError) as exc:
            self._fault("termination_action_failed", details={"decision_id": act.decision_id, "error": str(exc)})
            return 0

    def pending_tombstone_verifications(self) -> tuple[_m.VerifyTombstoneAndSettleAction, ...]:
        """Return ``MAY_HAVE_SENT`` records awaiting durable tombstone proof after ``TASK_CLEANED``."""
        out: list[_m.VerifyTombstoneAndSettleAction] = []
        for rec in sorted(self._records.values(), key=lambda r: r.acquisition_id.value):
            if rec.state is not _S.MAY_HAVE_SENT or rec.send_gate.tx_id is None:
                continue
            obs_entry = self._obs.get(rec.acquisition_id)
            if obs_entry is None:
                continue
            obs = obs_entry[0]
            if obs.reconcile_decision is not _k.TxDecisionStatus.TASK_CLEANED:
                continue
            if (
                reconciliation.validate_task_tombstone_proof(
                    task_tombstone=obs.task_tombstone,
                    shared_proof_kind=obs.shared_proof_kind,
                    shared_proof_ref=obs.shared_proof_ref,
                    shared_proof_digest=obs.shared_proof_digest,
                )
                is not None
            ):
                continue
            tx_id = rec.send_gate.tx_id
            in_d = obs.shared_proof_digest or _k.Digest(
                canonical_json_digest(
                    {
                        "acquisition_id": rec.acquisition_id.value,
                        "task_id": rec.identity.task_id.value,
                        "tx_id": tx_id.value,
                    }
                )
            )
            out.append(
                _m.VerifyTombstoneAndSettleAction(
                    acquisition_id=rec.acquisition_id,
                    task_id=rec.identity.task_id,
                    tx_id=tx_id,
                    input_digest=in_d,
                    reason=_k.ReasonRef("machine", "task_cleaned_verify_tombstone"),
                )
            )
        return tuple(out)

    def pending_operation_bound_cleanups(self) -> tuple[_m.LocalResponsibilityRecord, ...]:
        """Return ``CLEANUP_RECEIPT_ISSUED`` records carrying a durable ``operation_id`` receipt."""
        return tuple(
            rec
            for rec in sorted(self._records.values(), key=lambda r: r.acquisition_id.value)
            if rec.state is _S.CLEANUP_RECEIPT_ISSUED
            and rec.cleanup_receipt is not None
            and rec.cleanup_receipt.operation_id is not None
        )

    def _advance_cleanup(
        self,
        rec: _m.LocalResponsibilityRecord,
        fault_code: str,
        *,
        shared_ack_committed: bool = False,
    ) -> tuple[int, int, int]:
        rcpt = rec.cleanup_receipt
        out = self._cleanup.advance_responsibility_cleanup(
            rec,
            capabilities=self._capabilities,
            principal=self._principal(),
            now_utc=self._now_fn(),
            operation_id=(rcpt.operation_id if (rcpt is not None and shared_ack_committed) else None),
            shared_ack_committed=shared_ack_committed,
            blocking=False,
        )
        if isinstance(out, ports.CleanupDeferredLockBusy):
            return 0, 0, 1
        if isinstance(out, ports.CleanupPendingProgress):
            if out.detail == "retired":
                self._unlink_local(rec.acquisition_id)
                return 1, 1, 0
            if out.detail == "cleanup_receipt_issued" and (
                upd := self._responsibilities.read_responsibility(rec.acquisition_id)
            ):
                self._records[rec.acquisition_id] = upd
            return 1, 0, 0
        self._fault(fault_code, out.reason, {"acquisition_id": rec.acquisition_id.value})
        return 0, 0, 0

    def _execute_actions(
        self, rec: Any, actions: tuple[Any, ...], *, emit_shared: bool, allow_local: bool
    ) -> tuple[Any, ...]:
        transitions = sync_sent = cleanups = deferred = 0
        can_mut = allow_local and _C.MUTATE_CAPACITY in self._capabilities
        for act in actions:
            if isinstance(act, reconciliation.NoopWait):
                continue
            if isinstance(act, reconciliation.SealCompensatedClosed) and can_mut:
                ab_rec = evidence.LaunchAbortedRecord(
                    status="COMPENSATED_CLOSED",
                    project_id=act.project_id,
                    task_id=act.task_id,
                    attempt_id=act.attempt_id,
                    acquisition_id=act.acquisition_id,
                    fencing_token=act.fencing_token,
                    launch_id=act.launch_id,
                    runner_nonce=act.runner_nonce,
                    cause=act.cause,
                    revocation_proof=None,
                    sealed_by_instance_id=self._instance_id,
                    created_at=self._now_fn(),
                )
                try:
                    launch_gate.seal_launch_aborted(machine_root=self._root, record=ab_rec, blocking=False)
                except errors.LaunchGateError as exc:
                    deferred += int(exc.code == "launch_gate_busy")
                    if exc.code != "launch_gate_busy":
                        info = {"attempt_id": act.attempt_id.value, "error": exc.code}
                        self._fault("seal_launch_aborted_failed", details=info)
                except _GUARD_ERRORS:
                    raise
                except (errors.ExecutionError, StorageError, OSError) as exc:
                    info = {"attempt_id": act.attempt_id.value, "error": str(exc)}
                    self._fault("launch_gate_seal_failed", details=info)
            elif isinstance(act, reconciliation.CreateOrAdvanceTermination):
                deferred += self._exec_termination(act, allow_local=allow_local)
            elif isinstance(act, reconciliation.SubmitResponsibilityTransition) and allow_local:
                transitions += self._submit_transition(act)
            elif isinstance(act, reconciliation.SubmitSharedSync) and emit_shared:
                sync_sent += self._submit_sync(rec, act.request)
            elif (
                isinstance(act, reconciliation.AdvanceEvidenceCleanup)
                and allow_local
                and (act.operation_id is None or act.shared_ack_verified)
            ):
                c_n, _, d_n = self._advance_cleanup(
                    rec,
                    "evidence_cleanup_blocked",
                    shared_ack_committed=(act.operation_id is not None and act.shared_ack_verified),
                )
                cleanups, deferred = cleanups + c_n, deferred + d_n
            elif isinstance(act, reconciliation.ReleaseUnpreparedOffer) and can_mut:
                r_t, r_d = self._release_offer(act)
                transitions, deferred = transitions + r_t, deferred + r_d
            elif isinstance(act, reconciliation.RecordFault):
                self._fault(act.code, act.reason, {"acquisition_id": rec.acquisition_id.value, "detail": act.detail})
            elif isinstance(act, reconciliation.ResolveFault) and self._diagnostics is not None:
                self._diagnostics.resolve_fault(act.code, detail=act.reason.code)
        return transitions, sync_sent, cleanups, deferred

    def step_sync_and_reconcile(
        self, budget: _k.WorkBudget, *, emit_shared: bool = True, allow_local_commits: bool = True
    ) -> ports.ReconcileStepResult:
        """Drain completions/sync results, expire handoffs, refresh tiers, and reconcile."""
        self._expire_handoffs()
        applied, dropped, unlinked, advanced = self._drain_completed()
        deferred = sum(self._merge_sync_result(r, budget) for r in self._sync_sink.poll_results())
        self._refresh_records(unlinked, advanced)
        raw_tiers = self._tier_lists()
        tiers = [_rotate(t, c) for t, c in zip(raw_tiers, self._cursors)]
        transitions_submitted = 0
        sync_requests_submitted = 0
        cleanups_advanced = 0
        deferred_lock_busy = deferred
        budget_exhausted = False
        for is_flush in self._flush_order(1, any(tiers), budget):
            if budget_exhausted:
                break
            if is_flush:
                flush_deferred, budget_exhausted = self._flush_committed_terms(budget)
                deferred_lock_busy += flush_deferred
                continue
            while any(tiers):
                slot = self._tier_phase
                idx = 0 if slot < 4 else slot - 3
                if not tiers[idx]:
                    idx = next(i for i, t in enumerate(tiers) if t)
                rec = tiers[idx][0]
                ok, step = _budgeted(budget, lambda r=rec: self._reconcile_one(r, emit_shared, allow_local_commits))
                if not ok:
                    budget_exhausted = True
                    break
                tiers[idx].pop(0)
                self._cursors[idx] = (self._cursors[idx] + 1) % len(raw_tiers[idx])
                self._tier_phase = (slot + 1) % 6
                step_transitions, step_sync, step_cleanups, step_deferred = step
                transitions_submitted += step_transitions
                sync_requests_submitted += step_sync
                cleanups_advanced += step_cleanups
                deferred_lock_busy += step_deferred
        if (d := self._diagnostics) is not None:
            summary = self.quiescence_summary()
            if summary.quiescent or self._last_quiescent is not summary.quiescent:
                d.report_authority_quiescent(summary)
                self._last_quiescent = summary.quiescent
        return ports.ReconcileStepResult(
            completions_applied=applied,
            stale_completions_dropped=dropped,
            transitions_submitted=transitions_submitted,
            sync_requests_submitted=sync_requests_submitted,
            cleanups_advanced=cleanups_advanced,
            deferred_lock_busy=deferred_lock_busy,
            budget_exhausted=budget_exhausted,
        )

    def set_active_claim_checker(self, checker: Callable[[_k.AcquisitionId], bool] | None) -> None:
        """Register predicate identifying live in-flight ``CommitClaim`` acquisitions owned by dispatch."""
        if checker is not None and not callable(checker):
            raise _k.ValidationError("invalid_claim_checker", "checker must be callable or None.")
        self._is_claim_active = checker

    def _release_offer(self, act: reconciliation.ReleaseUnpreparedOffer) -> tuple[int, int]:
        if self._release_offer_fn is not None:
            out = self._release_offer_fn(act.acquisition_id, act.expected_rev, act.expected)
        elif hasattr(self._responsibilities, "release_unprepared_offer"):
            out = self._responsibilities.release_unprepared_offer(
                act.acquisition_id,
                act.expected_rev,
                capabilities=self._capabilities,
                expected=act.expected,
            )
        else:
            ledger = _m.CapacityLedger(_m.MachinePaths(self._root))
            out = ledger.release_unprepared_offer(
                act.acquisition_id,
                act.expected_rev,
                capabilities=self._capabilities,
                expected=act.expected,
                blocking=False,
            )
        if isinstance(out, _m.BusyLockYield):
            return 0, 1
        if isinstance(out, (_m.OfferReleased, _m.OfferNotFound)):
            self._unlink_local(act.acquisition_id)
            return 1, 0
        if isinstance(out, _m.OfferCasConflict):
            if (upd := self._responsibilities.read_responsibility(act.acquisition_id)) is not None:
                self._records[act.acquisition_id] = upd
            return 0, 0
        return 0, 0

    def _reconcile_one(
        self, rec: _m.LocalResponsibilityRecord, emit_shared: bool, allow_local: bool
    ) -> tuple[int, int, int, int]:
        if (
            rec.state in (_S.MAY_HAVE_SENT, _S.RESERVED_UNSENT)
            and self._is_claim_active is not None
            and self._is_claim_active(rec.acquisition_id)
        ):
            return 0, 0, 0, 0
        if rec.state is _S.RESERVED_UNSENT and self._is_claim_active is None:
            return 0, 0, 0, 0
        if (
            rec.state is _S.MAY_HAVE_SENT
            and (backoff := self._reconcile_backoff.get(rec.acquisition_id)) is not None
            and self._mono_fn() < backoff[1]
        ):
            return 0, 0, 0, 0
        idn, empty = rec.identity, reconciliation.EvidenceBundle
        if idn.attempt_id is not None:
            bundle = self._load_bundle(idn.project_id, idn.attempt_id)
        elif rec.state is _S.MAY_HAVE_SENT and has_task_evidence_on_disk(self._root, idn.project_id, idn.task_id):
            bundle = empty(missing_files_proven_enoent=False)
        else:
            bundle = empty()
        obs, obs_mono = self._lookup_obs(rec) or (None, None)
        w_probe, p_probe = self._probe_record(rec, bundle, obs)
        should_reread_for_abnormal = (
            bundle.registration is not None
            and bundle.exit_record is None
            and p_probe is not None
            and p_probe.verdict is process_probe.ProbeVerdict.ABSENT
        )
        should_reread_for_spawn_failed = (
            bundle.intent is not None and bundle.registration is None and bundle.spawn_failed is None
        )
        if (
            idn.attempt_id is not None
            and bundle.missing_files_proven_enoent
            and w_probe is not None
            and w_probe.verdict is process_probe.ProbeVerdict.ABSENT
            and (should_reread_for_abnormal or should_reread_for_spawn_failed)
        ):
            # Re-read evidence after verified process absence so a late-written
            # exit.json or launch_spawn_failed.json is observed instead of
            # misclassifying the attempt as abnormal or LAUNCH_UNVERIFIABLE.
            bundle = self._load_bundle(idn.project_id, idn.attempt_id)
        plan = reconciliation.plan_attempt_reconciliation(
            rec,
            evidence=bundle,
            wrapper_probe=w_probe,
            pgid_probe=p_probe,
            shared_obs=obs,
            handoff_active=self._handoff_active(rec.acquisition_id),
            capabilities=self._capabilities,
            now_utc=self._now_fn(),
            launch_handoff_timeout_seconds=self._handoff_timeout_s,
            local_host_scope=self._cleanup._scope_fn(),
        )
        t_n, s_n, c_n, d_n = self._execute_actions(rec, plan.actions, emit_shared=emit_shared, allow_local=allow_local)
        has_obs = obs is not None and obs.observed
        stale = has_obs and (obs_mono is None or self._mono_fn() - obs_mono >= self._live_obs_ttl_s)
        auth_obs = (
            rec.state is _S.AUTH_PENDING
            and bundle.evidence_dir_readable
            and bundle.registration is None
            and bundle.launch_aborted is None
        )
        op_bound_obs = (
            rec.state is _S.CLEANUP_RECEIPT_ISSUED
            and rec.cleanup_receipt is not None
            and rec.cleanup_receipt.operation_id is not None
        )
        need_obs = (
            (rec.state is _S.TERMINATING and (not has_obs or stale))
            or (rec.state is _S.LIVE and t_n == 0 and (not has_obs or stale))
            or (rec.state is _S.EXIT_AWAITING_SHARED and t_n == 0 and (not has_obs or stale))
            or (auth_obs and (not has_obs or stale))
            or (op_bound_obs and (not has_obs or stale))
        )
        can_obs = emit_shared and _C.OBSERVE in self._capabilities and idn.attempt_id is not None
        if can_obs and need_obs and not any(isinstance(a, reconciliation.SubmitSharedSync) for a in plan.actions):
            req = ports.ObserveAttemptRequest(
                idn.project_id, idn.task_id, idn.attempt_id, rec.acquisition_id, idn.fencing_token
            )  # type: ignore[arg-type]
            s_n += self._submit_sync(rec, req)
        return t_n, s_n, c_n, d_n

    def advance_local_cleanup_intent(
        self,
        project_id: _k.ProjectId,
        intent: ports.LocalCleanupIntent,
        *,
        binding_generation: _k.Incarnation,
        runtime_id: _k.RuntimeId,
        shared_ack_committed: bool = False,
        budget: _k.WorkBudget,
    ) -> ports.LocalCleanupStepOutcome:
        """Delegate Ack-before-Retire cleanup and absence attestation to ``cleanup.py``."""
        ok, out = _budgeted(
            budget,
            lambda: self._cleanup.advance_local_cleanup_intent(
                project_id,
                intent,
                runtime_id=runtime_id,
                binding_generation=binding_generation,
                capabilities=self._capabilities,
                principal=self._principal(),
                now_utc=self._now_fn(),
                cold_census_complete=self._is_census_trustworthy,
                shared_ack_committed=shared_ack_committed,
                blocking=False,
            ),
        )
        if ok and shared_ack_committed:
            for acq, rec in list(self._records.items()):
                rcpt = rec.cleanup_receipt
                if (
                    rec.identity.project_id == project_id
                    and rcpt is not None
                    and rcpt.operation_id == intent.obligation_id
                    and self._responsibilities.read_responsibility(acq) is None
                ):
                    self._unlink_local(acq)
        return out if ok else ports.CleanupPendingProgress("budget_exhausted")

    def quiescence_summary(self, project_id: _k.ProjectId | None = None) -> ports.ExecutionQuiescenceSummary:
        """Summarize remaining records across all 10 states plus pending launch handoffs."""
        _req_opt(project_id, _k.ProjectId, "project_id")
        self._expire_handoffs()
        records = [r for r in self._records.values() if project_id is None or r.identity.project_id == project_id]
        counts = {state.value: 0 for state in _S}
        for rec in records:
            counts[rec.state.value] += 1
        ln = self._launcher
        pending = (
            0
            if ln is None
            else (
                ln.handoff_membership_snapshot().pending_count
                if project_id is None
                else sum(h.project_id == project_id for h in ln.handoff_tracker().pending_handles())
            )
        )
        total, hot = len(records), sum(r.tier == "HOT" for r in records)
        q = self._is_census_trustworthy and total == 0 and pending == 0
        return ports.ExecutionQuiescenceSummary(
            quiescent=q,
            total_records=total,
            hot_count=hot,
            exit_awaiting_shared_count=counts[_S.EXIT_AWAITING_SHARED.value],
            shared_settled_count=counts[_S.SHARED_SETTLED.value],
            cleanup_receipt_issued_count=counts[_S.CLEANUP_RECEIPT_ISSUED.value],
            pending_handoff_count=pending,
            launch_unverifiable_count=counts[_S.LAUNCH_UNVERIFIABLE.value],
            state_counts=counts,
        )

    def live_attempt_identities(
        self,
    ) -> tuple[tuple[_k.ProjectId, _k.TaskId, _k.AttemptId, _k.FencingToken], ...]:
        """Return lock-free ``(project_id, task_id, attempt_id, fencing_token)`` tuples for active attempts."""
        out: list[tuple[_k.ProjectId, _k.TaskId, _k.AttemptId, _k.FencingToken]] = []
        for rec in self._records.values():
            if rec.state not in (_S.LAUNCH_INTENT, _S.LIVE, _S.TERMINATING):
                continue
            ident = rec.identity
            if ident.attempt_id is not None and ident.fencing_token is not None:
                out.append((ident.project_id, ident.task_id, ident.attempt_id, ident.fencing_token))
        return tuple(out)

    def drain_settled(
        self, *, project_id: _k.ProjectId | None = None, task_id: _k.TaskId | None = None, budget: _k.WorkBudget
    ) -> ports.DrainSettledResult:
        """Restricted ``CLI_DRAIN`` entrypoint: replays settled cleanup receipts only."""
        _req_opt(project_id, _k.ProjectId, "project_id")
        _req_opt(task_id, _k.TaskId, "task_id")
        _, _, unlinked, advanced = self._drain_completed()
        self._refresh_records(unlinked, advanced)
        cleanups_advanced = 0
        retired_count = 0
        skipped_active_count = 0
        deferred_lock_busy = 0
        budget_exhausted = False
        has_rcpt, has_rec = _C.CLEANUP_RECEIPT in self._capabilities, _C.RECONCILE_SETTLED_CLEANUP in self._capabilities
        for rec in sorted(self._records.values(), key=lambda r: r.acquisition_id.value):
            if (project_id and rec.identity.project_id != project_id) or (task_id and rec.identity.task_id != task_id):
                continue
            rcpt = rec.cleanup_receipt
            settled_ok = rec.state is _S.SHARED_SETTLED and has_rcpt
            rcpt_ok = (
                rec.state is _S.CLEANUP_RECEIPT_ISSUED and has_rcpt and has_rec and not (rcpt and rcpt.operation_id)
            )
            if not (settled_ok or rcpt_ok):
                skipped_active_count += 1
                continue
            ok, out = _budgeted(budget, lambda r=rec: self._advance_cleanup(r, "drain_cleanup_blocked"))
            if not ok:
                budget_exhausted = True
                break
            step_cleanups, step_retired, step_deferred = out
            cleanups_advanced += step_cleanups
            retired_count += step_retired
            deferred_lock_busy += step_deferred
        return ports.DrainSettledResult(
            cleanups_advanced=cleanups_advanced,
            retired_count=retired_count,
            skipped_active_count=skipped_active_count,
            deferred_lock_busy=deferred_lock_busy,
            budget_exhausted=budget_exhausted,
        )


__all__ = (
    "COLD_START_CENSUS_MAX_RECORDS",
    "DEFAULT_LIVE_OBSERVATION_TTL_SECONDS",
    "AttemptSupervisor",
    "has_task_evidence_on_disk",
)
