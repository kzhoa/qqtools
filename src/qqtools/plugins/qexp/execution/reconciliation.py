"""Pure 10-state attempt reconciliation decision engine (zero I/O, OS calls, or locks)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, TypeAlias, cast

from .. import kernel as _k
from .. import machine as _m
from ..machine import responsibilities as _mr
from ..storage.codec import canonical_json_digest, freeze_json_value
from ..storage.errors import StrictJsonError
from . import evidence as _ev
from . import ports as _ports
from . import proofs as _proofs
from . import termination as _term
from .errors import EXECUTION_REASON_NAMESPACE
from .process_probe import ProbeVerdict, ProcessProbeResult

_S = _m.LocalResponsibilityState
_CAP_OBS: Final = _k.PrincipalCapabilities.OBSERVE
_CAP_MUT: Final = _k.PrincipalCapabilities.MUTATE_CAPACITY
_CAP_PUB: Final = _k.PrincipalCapabilities.PUBLISH_EXECUTION_STATE
_CAP_RENEW: Final = _k.PrincipalCapabilities.CLAIM_AND_RENEW
_CAP_TERM: Final = _CAP_MUT | _k.PrincipalCapabilities.SEND_SIGNAL
_CAP_SET: Final = _CAP_MUT | _k.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
_CAP_RCPT: Final = _k.PrincipalCapabilities.CLEANUP_RECEIPT
_CAP_RET: Final = _k.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP | _CAP_RCPT
_PROOF_KINDS: Final = frozenset(
    {"terminal_attempt", "historical_terminal", "unconsumed_closed", "task_cleaned_tombstone", "proven_no_effect"}
)
_OBS_TEXT_FIELDS: Final = (
    "task_phase",
    "attempt_status",
    "authority_mode",
    "termination_cause",
    "shared_outcome",
    "shared_proof_kind",
    "shared_proof_ref",
)


def _reason(code: str) -> _k.ReasonRef:
    return _k.ReasonRef(EXECUTION_REASON_NAMESPACE, code)


def _req(value: object, expected: type[Any], name: str) -> None:
    if type(value) is not expected:
        raise _k.ValidationError("type_mismatch", f"{name} must be {expected.__name__}, got {type(value).__name__}.")


def _check_opt(obj: object, pairs: tuple[tuple[str, type[Any]], ...]) -> None:
    for name, expected in pairs:
        if (val := getattr(obj, name)) is not None:
            _req(val, expected, name)


_EV_OPT = (
    ("intent_pending", _ev.IntentPendingRecord),
    ("launch_aborted", _ev.LaunchAbortedRecord),
    ("intent", _ev.LaunchIntentRecord),
    ("registration", _ev.RegistrationRecord),
    ("exit_record", _ev.ExitRecord),
)
_OBS_OPT = (
    ("task_rev", _k.Revision),
    ("launch_id", _k.LaunchId),
    ("winner_claimant", _k.LaunchClaimant),
    ("supersede_tx_id", _k.TxId),
    ("shared_proof_digest", _k.Digest),
    ("reconcile_decision", _k.TxDecisionStatus),
    ("reconcile_effect_status", _k.EffectStatus),
    ("reconcile_authority_status", _k.AuthorityStatus),
    ("reconcile_attempt_id", _k.AttemptId),
    ("reconcile_fencing_token", _k.FencingToken),
)


def _digest_of(payload: Mapping[str, Any]) -> _k.Digest:
    return _k.Digest(canonical_json_digest(payload))


def _parse_valid_digest(raw: object) -> _k.Digest | None:
    if type(raw) is not str:
        return None
    try:
        return _k.Digest(raw)
    except _k.ValidationError:
        return None


def _absent(probe: ProcessProbeResult | None) -> bool:
    return probe is not None and probe.verdict is ProbeVerdict.ABSENT


def _not_absent(probe: ProcessProbeResult | None) -> bool:
    return probe is not None and probe.verdict is not ProbeVerdict.ABSENT


@dataclass(frozen=True, slots=True)
class EvidenceBundle:
    """In-memory snapshot of an attempt's local evidence directory."""

    intent_pending: _ev.IntentPendingRecord | None = None
    launch_aborted: _ev.LaunchAbortedRecord | None = None
    intent: _ev.LaunchIntentRecord | None = None
    registration: _ev.RegistrationRecord | None = None
    exit_record: _ev.ExitRecord | None = None
    terminations: tuple[_term.TerminationDecision, ...] = ()
    evidence_dir_readable: bool = True
    missing_files_proven_enoent: bool = True
    spawn_failed: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _check_opt(self, _EV_OPT)
        if type(self.terminations) is not tuple:
            raise _k.ValidationError("type_mismatch", "terminations must be a tuple of TerminationDecision.")
        for item in self.terminations:
            _req(item, _term.TerminationDecision, "terminations[]")
        _k.require_strict_bool(self.evidence_dir_readable, "evidence_dir_readable")
        _k.require_strict_bool(self.missing_files_proven_enoent, "missing_files_proven_enoent")
        if self.spawn_failed is not None:
            if not isinstance(self.spawn_failed, Mapping):
                raise _k.ValidationError("type_mismatch", "spawn_failed must be a Mapping or None.")
            object.__setattr__(self, "spawn_failed", freeze_json_value(self.spawn_failed, field_name="spawn_failed"))


@dataclass(frozen=True, slots=True)
class SharedAttemptObservation:
    """Immutable shared ``#3 ObserveScopeState`` / ``#7 ReconcileTx`` observation."""

    observed: bool = False
    task_rev: _k.Revision | None = None
    task_phase: str | None = None
    attempt_status: str | None = None
    launch_id: _k.LaunchId | None = None
    launch_consumed: bool | None = None
    winner_claimant: _k.LaunchClaimant | None = None
    terminate_running: bool = False
    termination_cause: str | None = None
    superseded: bool = False
    supersede_tx_id: _k.TxId | None = None
    shared_settled: bool = False
    shared_outcome: str | None = None
    shared_proof_kind: str | None = None
    shared_proof_ref: str | None = None
    shared_proof_digest: _k.Digest | None = None
    release_due: Mapping[str, Any] | None = None
    reconcile_decision: _k.TxDecisionStatus | None = None
    reconcile_effect_status: _k.EffectStatus | None = None
    reconcile_authority_status: _k.AuthorityStatus | None = None
    task_tombstone: bool = False
    observed_at: str | None = None
    authority_mode: str | None = None
    lease_expires_at: str | None = None
    lease_renew_at: str | None = None
    lease_expired: bool = False
    reconcile_attempt_id: _k.AttemptId | None = None
    reconcile_fencing_token: _k.FencingToken | None = None
    launch_handoff_timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        for flag in (
            "observed",
            "terminate_running",
            "superseded",
            "shared_settled",
            "task_tombstone",
            "lease_expired",
        ):
            _k.require_strict_bool(getattr(self, flag), flag)
        if self.launch_consumed is not None:
            _k.require_strict_bool(self.launch_consumed, "launch_consumed")
        _check_opt(self, _OBS_OPT)
        if self.launch_handoff_timeout_seconds is not None:
            _k.require_finite_float(
                self.launch_handoff_timeout_seconds, "launch_handoff_timeout_seconds", min_value=0.0
            )
        for ts_name in ("observed_at", "lease_expires_at", "lease_renew_at"):
            if (ts_val := getattr(self, ts_name)) is not None:
                _k.parse_utc_strict(ts_val)
        for name in _OBS_TEXT_FIELDS:
            if (val := getattr(self, name)) is not None:
                _k.require_bounded_utf8(val, name, max_bytes=4_096, allow_empty=False, reject_control=False)
        if self.release_due is not None:
            if not isinstance(self.release_due, Mapping):
                raise _k.ValidationError("type_mismatch", "release_due must be a Mapping or None.")
            try:
                object.__setattr__(self, "release_due", freeze_json_value(self.release_due, field_name="release_due"))
            except StrictJsonError as exc:
                raise _k.ValidationError("invalid_release_due", f"release_due: {exc}") from exc


SharedSyncRequest: TypeAlias = (
    _ports.SyncRunningRequest
    | _ports.CloseUnconsumedLaunchRequest
    | _ports.CommitTerminationSignalRequest
    | _ports.CommitTerminalRequest
    | _ports.ObserveAttemptRequest
    | _ports.AckReleaseDueRequest
    | _ports.ReconcileTxRequest
)


@dataclass(frozen=True, slots=True)
class NoopWait:
    reason: _k.ReasonRef
    detail: str = ""


@dataclass(frozen=True, slots=True)
class SealCompensatedClosed:
    project_id: _k.ProjectId
    task_id: _k.TaskId
    attempt_id: _k.AttemptId
    acquisition_id: _k.AcquisitionId
    fencing_token: _k.FencingToken
    launch_id: _k.LaunchId
    runner_nonce: _k.Nonce | None
    cause: str


@dataclass(frozen=True, slots=True)
class SubmitResponsibilityTransition:
    acquisition_id: _k.AcquisitionId
    expected_rev: _k.ExpectedRevision
    transition: _m.ResponsibilityTransition
    reason: _k.ReasonRef


@dataclass(frozen=True, slots=True)
class SubmitSharedSync:
    request: SharedSyncRequest


@dataclass(frozen=True, slots=True)
class CreateOrAdvanceTermination:
    project_id: _k.ProjectId
    binding_gen: _k.Incarnation
    acquisition_id: _k.AcquisitionId
    task_id: _k.TaskId
    attempt_id: _k.AttemptId
    fencing_token: _k.FencingToken
    cause: str
    process_identity: _k.ProcessIdentity
    decision_id: str | None = None
    mark_shared_committed: bool = False
    mark_superseded: bool = False
    step_signal: bool = False


@dataclass(frozen=True, slots=True)
class AdvanceEvidenceCleanup:
    acquisition_id: _k.AcquisitionId
    project_id: _k.ProjectId
    task_id: _k.TaskId
    attempt_id: _k.AttemptId
    operation_id: _k.OperationId | None = None
    shared_ack_verified: bool = False


@dataclass(frozen=True, slots=True)
class RecordFault:
    code: str
    reason: _k.ReasonRef
    detail: str


@dataclass(frozen=True, slots=True)
class ResolveFault:
    code: str
    reason: _k.ReasonRef


@dataclass(frozen=True, slots=True)
class ReleaseUnpreparedOffer:
    acquisition_id: _k.AcquisitionId
    expected_rev: _k.ExpectedRevision
    expected: _m.ReservationMatch
    reason: _k.ReasonRef


ReconcileAction: TypeAlias = (
    NoopWait
    | SealCompensatedClosed
    | SubmitResponsibilityTransition
    | SubmitSharedSync
    | CreateOrAdvanceTermination
    | AdvanceEvidenceCleanup
    | ReleaseUnpreparedOffer
    | RecordFault
    | ResolveFault
)


@dataclass(frozen=True, slots=True)
class ReconcilePlan:
    acquisition_id: _k.AcquisitionId
    state: _m.LocalResponsibilityState
    actions: tuple[ReconcileAction, ...]
    needs_shared_observation: bool = False
    blocked_by_capability: bool = False
    reason: _k.ReasonRef | None = None


@dataclass(frozen=True, slots=True)
class _Ctx:
    rec: _m.LocalResponsibilityRecord
    ev: EvidenceBundle
    w_probe: ProcessProbeResult | None
    p_probe: ProcessProbeResult | None
    obs: SharedAttemptObservation
    handoff: bool
    caps: _k.PrincipalCapabilities
    now: str
    timeout_s: float
    local_host_scope: tuple[_k.HostId, _k.BootId] | None = None

    def has(self, req: _k.PrincipalCapabilities) -> bool:
        return (self.caps.value & req.value) == req.value

    def scope(self) -> dict[str, Any]:
        i = self.rec.identity
        assert i.attempt_id is not None and i.fencing_token is not None
        return {
            "project_id": i.project_id,
            "task_id": i.task_id,
            "attempt_id": i.attempt_id,
            "acquisition_id": self.rec.acquisition_id,
            "fencing_token": i.fencing_token,
        }

    def settled(self) -> tuple[_m.SharedProofKind, str, _k.Digest, str] | None:
        o = self.obs
        kind = "task_cleaned_tombstone" if o.task_tombstone else o.shared_proof_kind
        if not o.shared_settled or not o.shared_proof_ref or not o.shared_proof_digest or kind not in _PROOF_KINDS:
            return None
        return (cast(_m.SharedProofKind, kind), o.shared_proof_ref, o.shared_proof_digest, o.shared_outcome or kind)

    def plan(
        self, *actions: ReconcileAction, obs: bool = False, blk: bool = False, r: _k.ReasonRef | None = None
    ) -> ReconcilePlan:
        first_r = getattr(actions[0], "reason", None) if actions else None
        reason = r or (first_r if type(first_r) is _k.ReasonRef else None)
        return ReconcilePlan(self.rec.acquisition_id, self.rec.state, actions, obs, blk, reason)

    def wait(
        self, code: str, detail: str = "", *, obs: bool = False, blk: bool = False, r: _k.ReasonRef | None = None
    ) -> ReconcilePlan:
        ref = r or _reason(code)
        return self.plan(NoopWait(ref, detail), obs=obs, blk=blk, r=ref)

    def fault(self, code: str, detail: str, r: _k.ReasonRef | None = None) -> ReconcilePlan:
        ref = r or _reason(code)
        if not self.has(_CAP_MUT):
            return self.wait(code, detail, blk=True, r=ref)
        return self.plan(RecordFault(code, ref, detail), NoopWait(ref, detail), r=ref)

    def observe(self, code: str, detail: str, *, blk: bool = False) -> ReconcilePlan:
        ref, i = _reason(code), self.rec.identity
        if not (self.has(_CAP_OBS) and i.attempt_id is not None):
            return self.wait(code, detail, obs=True, blk=True, r=ref)
        req = _ports.ObserveAttemptRequest(
            i.project_id, i.task_id, i.attempt_id, self.rec.acquisition_id, i.fencing_token
        )
        return self.plan(SubmitSharedSync(req), NoopWait(ref, detail), obs=True, blk=blk, r=ref)

    def tr(
        self, transition: _m.ResponsibilityTransition, code: str, r: _k.ReasonRef | None = None
    ) -> SubmitResponsibilityTransition:
        exp = _k.ExpectedRevision(_k.Revision(self.rec.rev))
        return SubmitResponsibilityTransition(self.rec.acquisition_id, exp, transition, r or _reason(code))

    def close_unstarted(self, digest: _k.Digest | None, code: str, allow_settled: bool) -> ReconcilePlan:
        s = self.settled() if allow_settled else None
        tr = (
            _m.MarkUnstartedClosed(digest, True, s[1], s[0], s[2], s[3]) if s else _m.MarkUnstartedClosed(digest, False)
        )
        return self.plan(self.tr(tr, code))

    def close_sync(self, lid: _k.LaunchId, digest: _k.Digest, cause: str) -> ReconcilePlan:
        if not self.has(_CAP_PUB):
            return self.wait("capability_denied", "PUBLISH_EXECUTION_STATE required", blk=True)
        req = _ports.CloseUnconsumedLaunchRequest(**self.scope(), launch_id=lid, aborted_digest=digest, cause=cause)
        return self.plan(SubmitSharedSync(req), r=_reason("close_unconsumed_launch_required"))

    def expire_prelaunch(self, *, reason: str = "prelaunch_lease_expired") -> ReconcilePlan:
        if not self.has(_CAP_PUB):
            return self.wait("capability_denied", "PUBLISH_EXECUTION_STATE required", blk=True)
        scope = self.scope()
        digest = _digest_of(
            {
                "op": "expire_prelaunch",
                "project_id": scope["project_id"].value,
                "task_id": scope["task_id"].value,
                "attempt_id": scope["attempt_id"].value,
                "acquisition_id": scope["acquisition_id"].value,
                "fencing_token": scope["fencing_token"].value,
                "reason": reason,
            }
        )
        req = _ports.CommitTerminalRequest(
            **scope, transition_digest=digest, terminal_status=reason, expire_prelaunch=True
        )
        return self.plan(SubmitSharedSync(req), r=_reason("expire_prelaunch_required"))

    def commit_term(
        self,
        digest: _k.Digest,
        exit_code: int | None,
        status: str | None,
        *,
        signal: int | None = None,
        release_due_effect_id: str | None = None,
    ) -> ReconcilePlan:
        hist = self.rec.execution.detached_historical or self.obs.superseded
        req = _ports.CommitTerminalRequest(
            **self.scope(),
            transition_digest=digest,
            is_historical=hist,
            exit_code=exit_code,
            terminal_status=status,
            terminated_at=self.rec.execution.local_exited_at,
            release_due_effect_id=release_due_effect_id,
            signal=signal,
        )
        return self.plan(SubmitSharedSync(req), r=_reason("commit_terminal_required"))

    def term(self, cause: str, pi: _k.ProcessIdentity, did: str, **flags: bool) -> CreateOrAdvanceTermination:
        bg = self.rec.identity.binding_generation
        return CreateOrAdvanceTermination(
            **self.scope(), binding_gen=bg, cause=cause, process_identity=pi, decision_id=did, **flags
        )

    def seal(self, lid: _k.LaunchId, nonce: _k.Nonce | None, cause: str) -> ReconcilePlan:
        return self.plan(
            SealCompensatedClosed(**self.scope(), launch_id=lid, runner_nonce=nonce, cause=cause), r=_reason(cause)
        )


def _claimant_matches(rec: _m.LocalResponsibilityRecord, clm: _k.LaunchClaimant) -> bool:
    i = rec.identity
    return (
        (clm.runtime_id, clm.project_id, clm.binding_gen, clm.acquisition_id)
        == (i.runtime_id, i.project_id, i.binding_generation, rec.acquisition_id)
        and clm.attempt_id.task_id == i.task_id
        and (i.attempt_id is None or clm.attempt_id == i.attempt_id)
        and (i.fencing_token is None or clm.fencing_token == i.fencing_token)
    )


def _rd_error(rec: _m.LocalResponsibilityRecord, rd: Mapping[str, Any]) -> _k.ReasonRef | None:
    i = rec.identity
    if any(
        k not in rd for k in ("project_id", "task_id", "attempt_id", "acquisition_id", "fencing_token", "effect_id")
    ):
        return _reason("release_due_missing_fields")
    eff, exp_eff = rd["effect_id"], rec.settlement.release_due_effect_id
    bad = (
        (rd["project_id"], rd["task_id"], rd["acquisition_id"])
        != (i.project_id.value, i.task_id.value, rec.acquisition_id.value)
        or (i.attempt_id is not None and rd["attempt_id"] != i.attempt_id.value)
        or type(rd["fencing_token"]) is not int
        or (i.fencing_token is not None and rd["fencing_token"] != i.fencing_token.value)
        or type(eff) is not str
        or not eff
        or (exp_eff is not None and eff != exp_eff)
        or ("acked" in rd and type(rd["acked"]) is not bool)
    )
    return _reason("release_due_identity_mismatch") if bad else None


def _reg_matches_intent(
    rec: _m.LocalResponsibilityRecord, intent: _ev.LaunchIntentRecord, reg: _ev.RegistrationRecord
) -> bool:
    c, pi, i = intent.claimant, reg.process_identity, rec.identity
    return (
        all(
            getattr(reg, k) == getattr(c, k)
            for k in ("attempt_id", "acquisition_id", "fencing_token", "launch_id", "runner_nonce")
        )
        and all(
            getattr(pi, k) == getattr(c, k)
            for k in ("host_id", "boot_id", "pid_ns", "wrapper_pid", "wrapper_start_ticks")
        )
        and all(
            getattr(reg, k) == getattr(intent, k)
            for k in ("task_id", "assigned_gpus", "is_cpu_only", "command", "working_directory")
        )
        and (reg.project_id, reg.machine_name) == (i.project_id, i.machine_name)
    )


def _exit_plan(ctx: _Ctx, code: str, pending: _term.TerminationDecision | None = None) -> ReconcilePlan:
    exit_rec = ctx.ev.exit_record
    assert exit_rec is not None
    chk = _proofs.verify_exit_proof(ctx.rec, ctx.ev.registration, exit_rec)
    if chk.verdict is _proofs.ProofCheckVerdict.INVALID or chk.digest is None:
        return ctx.fault(chk.reason.code if chk.reason else "exit_proof_invalid", "exit.json invalid", chk.reason)
    if not _absent(ctx.p_probe):
        return ctx.wait("awaiting_pgid_absent", "process group must be ABSENT")
    if not _absent(ctx.w_probe):
        return ctx.wait("awaiting_wrapper_absent", "wrapper must be ABSENT")
    if not ctx.has(_CAP_MUT):
        return ctx.wait("capability_denied", "MUTATE_CAPACITY required", blk=True)
    actions: list[ReconcileAction] = (
        [ctx.term(pending.cause, pending.process_identity, pending.decision_id, mark_superseded=True)]
        if pending is not None and ctx.has(_CAP_TERM)
        else []
    )
    proof = {
        "exit_digest": chk.digest.value,
        "observed_exit_code": exit_rec.observed_exit_code,
        "signal": exit_rec.signal,
    }
    return ctx.plan(*actions, ctx.tr(_m.MarkLocalExited(proof, _reason(code)), code), r=_reason(code))


def _is_abnormal_exit_candidate(ctx: _Ctx) -> bool:
    return (
        ctx.ev.registration is not None
        and ctx.ev.exit_record is None
        and ctx.ev.evidence_dir_readable
        and ctx.ev.missing_files_proven_enoent
        and _absent(ctx.w_probe)
        and _absent(ctx.p_probe)
    )


def _spawn_failed_plan(ctx: _Ctx) -> ReconcilePlan:
    sf = ctx.ev.spawn_failed
    assert sf is not None
    ident = ctx.rec.identity
    if sf.get("kind") != "launch_spawn_failed":
        return ctx.fault("spawn_failed_invalid", "invalid spawn_failed marker kind")
    raw_code = sf.get("observed_exit_code")
    if type(raw_code) is not int or raw_code == 0:
        return ctx.fault("spawn_failed_invalid", "spawn_failed requires nonzero strict int observed_exit_code")
    clm = ctx.rec.execution.launch_claimant
    expected_pairs: list[tuple[str, Any]] = [
        ("project_id", ident.project_id.value),
        ("task_id", ident.task_id.value),
        ("acquisition_id", ctx.rec.acquisition_id.value),
    ]
    if ident.attempt_id is not None:
        expected_pairs.append(("attempt_id", ident.attempt_id.value))
    if ident.fencing_token is not None:
        expected_pairs.append(("fencing_token", ident.fencing_token.value))
    if ctx.rec.execution.launch_id is not None:
        expected_pairs.append(("launch_id", ctx.rec.execution.launch_id.value))
    if clm is not None:
        expected_pairs.append(("runner_nonce", clm.runner_nonce.value))
    for field_name, expected in expected_pairs:
        if sf.get(field_name) != expected:
            return ctx.fault("spawn_failed_identity_mismatch", f"spawn_failed.{field_name} mismatch")
    digest = _digest_of(sf)
    proof: dict[str, Any] = {
        "spawn_failed": True,
        "exit_digest": digest.value,
        "observed_exit_code": raw_code,
        "signal": None,
    }
    return ctx.plan(
        ctx.tr(_m.MarkLocalExited(proof, _reason("guardian_spawn_failed")), "guardian_spawn_failed"),
        r=_reason("guardian_spawn_failed"),
    )


def _abnormal_exit_plan(
    ctx: _Ctx,
    code: str,
    pending: _term.TerminationDecision | None = None,
) -> ReconcilePlan:
    reg = ctx.ev.registration
    assert reg is not None
    chk = _proofs.verify_running_proof(ctx.rec, reg)
    if chk.verdict is _proofs.ProofCheckVerdict.INVALID or chk.digest is None:
        return ctx.fault(chk.reason.code if chk.reason else "registration_invalid", "invalid", chk.reason)
    if not ctx.has(_CAP_MUT):
        return ctx.wait("capability_denied", "MUTATE_CAPACITY required", blk=True)
    actions: list[ReconcileAction] = (
        [ctx.term(pending.cause, pending.process_identity, pending.decision_id, mark_superseded=True)]
        if pending is not None and ctx.has(_CAP_TERM)
        else []
    )
    proof: dict[str, Any] = {
        "abnormal_exit": True,
        "exit_code_unknown": True,
        "registration_digest": chk.digest.value,
        "reason_code": code,
    }
    return ctx.plan(*actions, ctx.tr(_m.MarkLocalExited(proof, _reason(code)), code), r=_reason(code))


def validate_task_tombstone_proof(
    *,
    task_tombstone: bool,
    shared_proof_kind: str | None,
    shared_proof_ref: str | None,
    shared_proof_digest: object,
) -> _k.Digest | None:
    """Return validated tombstone ``Digest`` iff durable tombstone proof fields are complete."""
    if (
        not task_tombstone
        or type(shared_proof_ref) is not str
        or not shared_proof_ref
        or shared_proof_kind not in (None, "task_cleaned_tombstone")
    ):
        return None
    if type(shared_proof_digest) is _k.Digest:
        return shared_proof_digest
    if type(shared_proof_digest) is str:
        try:
            return _k.Digest(shared_proof_digest)
        except _k.ValidationError:
            return None
    return None


def _plan_may_have_sent(ctx: _Ctx) -> ReconcilePlan:
    rec, obs, ident, acq = ctx.rec, ctx.obs, ctx.rec.identity, ctx.rec.acquisition_id
    tx_id = rec.send_gate.tx_id
    assert tx_id is not None
    base = {"acquisition_id": acq.value, "task_id": ident.task_id.value, "tx_id": tx_id.value}
    auth, eff, dec = obs.reconcile_authority_status, obs.reconcile_effect_status, obs.reconcile_decision
    if auth is None or eff is None or dec is None:
        if not ctx.has(_CAP_OBS):
            return ctx.wait("capability_denied", "OBSERVE required for ReconcileTx", obs=True, blk=True)
        digest = obs.shared_proof_digest or _digest_of(base)
        req = _ports.ReconcileTxRequest(
            ident.project_id, ident.task_id, _k.TxSubjectKind.COMMIT_CLAIM, tx_id, digest, None, acq
        )
        return ctx.plan(SubmitSharedSync(req), obs=True, r=_reason("reconcile_claim_tx_required"))
    if (auth, eff, dec) == (_k.AuthorityStatus.CURRENT, _k.EffectStatus.COMMITTED, _k.TxDecisionStatus.COMMITTED):
        if not ctx.has(_CAP_MUT):
            return ctx.wait("capability_denied", "MUTATE_CAPACITY required", blk=True)
        if (c := obs.winner_claimant) is not None:
            if not _claimant_matches(rec, c):
                return ctx.fault("claim_identity_mismatch", "winner_claimant mismatches responsibility")
            tr = _m.MarkClaimCommitted(c.attempt_id, c.attempt_id.attempt_number, c.fencing_token, tx_id)
            return ctx.plan(ctx.tr(tr, "claim_committed"))
        if obs.reconcile_attempt_id is not None and obs.reconcile_fencing_token is not None:
            att = obs.reconcile_attempt_id
            if att.task_id != ident.task_id:
                return ctx.fault("claim_identity_mismatch", "reconcile_attempt_id mismatches responsibility task_id")
            if (ident.attempt_id is not None and ident.attempt_id != att) or (
                ident.fencing_token is not None and ident.fencing_token != obs.reconcile_fencing_token
            ):
                return ctx.fault("claim_identity_mismatch", "reconcile identity mismatches responsibility")
            tr = _m.MarkClaimCommitted(att, att.attempt_number, obs.reconcile_fencing_token, tx_id)
            return ctx.plan(ctx.tr(tr, "claim_committed"))
        return ctx.wait("missing_committed_claim_identity", "lacks winner_claimant", obs=True)
    in_d = obs.shared_proof_digest or _digest_of({**base, "decision": dec.value})
    res = _m.ScopedResolution(
        auth,
        eff,
        _k.TxSubjectKind.COMMIT_CLAIM,
        dec,
        ident.task_id,
        None,
        acq,
        tx_id,
        in_d,
        obs.shared_outcome or dec.value,
    )
    routed = _m.route_resolution(rec, res)
    if type(routed) is _m.ReleaseClaimOfferAction:
        if not ctx.has(_CAP_MUT):
            return ctx.wait("capability_denied", "MUTATE_CAPACITY required", blk=True, r=routed.reason)
        proof = {
            "authority_status": auth.value,
            "effect_status": eff.value,
            "decision": dec.value,
            "tx_id": routed.tx_id.value,
            "input_digest": in_d.value,
        }
        return ctx.plan(
            ctx.tr(_m.MarkClaimProvenNoEffect(routed.tx_id, proof), "claim_proven_no_effect", routed.reason)
        )
    if type(routed) is _m.VerifyTombstoneAndSettleAction:
        tombstone_digest = validate_task_tombstone_proof(
            task_tombstone=obs.task_tombstone,
            shared_proof_kind=obs.shared_proof_kind,
            shared_proof_ref=obs.shared_proof_ref,
            shared_proof_digest=obs.shared_proof_digest,
        )
        zero_evidence = (
            not rec.execution.evidence_dir_created
            and rec.execution.launch_id is None
            and rec.execution.launch_claimant is None
            and rec.execution.process_identity is None
            and ctx.ev.evidence_dir_readable
            and ctx.ev.missing_files_proven_enoent
            and ctx.ev.intent_pending is None
            and ctx.ev.launch_aborted is None
            and ctx.ev.intent is None
            and ctx.ev.registration is None
            and ctx.ev.exit_record is None
            and not ctx.ev.terminations
            and ctx.ev.spawn_failed is None
        )
        if tombstone_digest is not None and zero_evidence:
            if not ctx.has(_CAP_SET):
                return ctx.wait("capability_denied", "MUTATE_CAPACITY | RECONCILE_SETTLED_CLEANUP required", blk=True)
            assert obs.shared_proof_ref is not None
            tr = _mr.SettleTombstonedMayHaveSent(
                acquisition_id=rec.acquisition_id,
                task_id=ident.task_id,
                tx_id=tx_id,
                expected_rev=rec.rev,
                tombstone_proof_ref=obs.shared_proof_ref,
                tombstone_proof_digest=tombstone_digest,
                reconcile_input_digest=routed.input_digest,
                zero_evidence_verified=True,
            )
            return ctx.plan(ctx.tr(tr, "task_cleaned_tombstone_settled", routed.reason))
        return ctx.wait("task_cleaned_tombstone_hold", "cannot skip capacity release", r=routed.reason)
    detail = routed.detail if type(routed) is _m.HoldAndReconcileAction else routed.tx_id.value
    return ctx.wait(routed.reason.code, detail, r=routed.reason)


def _plan_prelaunch_aborted(ctx: _Ctx) -> ReconcilePlan:
    aborted, obs = ctx.ev.launch_aborted, ctx.obs
    assert aborted is not None
    chk = _proofs.verify_unstarted_close_proof(ctx.rec, aborted)
    if chk.verdict is _proofs.ProofCheckVerdict.INVALID or chk.digest is None:
        return ctx.fault(
            chk.reason.code if chk.reason else "aborted_proof_invalid", "launch_aborted invalid", chk.reason
        )
    if not ctx.ev.missing_files_proven_enoent:
        return ctx.wait("evidence_metadata_unreadable", "missing files not proven ENOENT")
    if not _absent(ctx.w_probe):
        return ctx.wait("awaiting_wrapper_absent", "wrapper must be ABSENT")
    if not obs.observed:
        return ctx.observe("awaiting_shared_observation", "observe before closing aborted launch")
    if aborted.status == "REVOKED":
        if obs.release_due is not None:
            if (err := _rd_error(ctx.rec, obs.release_due)) is not None:
                return ctx.fault(err.code, "release_due invalid", err)
            return ctx.close_unstarted(
                chk.digest, "revoked_unstarted_closed", obs.release_due.get("acked") is not False
            )
        return (
            ctx.close_unstarted(chk.digest, "revoked_unstarted_settled", True)
            if ctx.settled()
            else ctx.observe("awaiting_release_due", "REVOKED awaits release_due or settlement")
        )
    if obs.release_due is not None:
        if (err := _rd_error(ctx.rec, obs.release_due)) is not None:
            return ctx.fault(err.code, "release_due invalid", err)
        acked = obs.release_due.get("acked") is not False
        if not acked or ctx.settled() is not None:
            return ctx.close_unstarted(
                chk.digest,
                "compensated_unstarted_settled" if acked else "compensated_unstarted_closed",
                acked,
            )
    elif ctx.settled() is not None:
        return ctx.close_unstarted(chk.digest, "compensated_unstarted_settled", True)
    if obs.launch_consumed is False:
        return ctx.close_sync(aborted.launch_id, chk.digest, aborted.cause)
    if obs.launch_consumed is True:
        if obs.winner_claimant and ctx.ev.intent_pending and obs.winner_claimant != ctx.ev.intent_pending.claimant:
            return ctx.fault("winner_claimant_mismatch", "winner_claimant differs from intent_pending")
        return ctx.close_unstarted(chk.digest, "consumed_only_creator_dead_closed", False)
    return ctx.observe("awaiting_launch_consumed_state", "COMPENSATED_CLOSED awaits launch_consumed")


def is_prelaunch_lease_expired(obs: SharedAttemptObservation, now_utc: str) -> bool:
    """Return True when shared observation proves an un-authorized bounded lease is expired."""
    if obs.lease_expired:
        return True
    if obs.lease_expires_at is not None:
        return _k.parse_utc_strict(now_utc) >= _k.parse_utc_strict(obs.lease_expires_at)
    return False


def _plan_prelaunch_lease_renewal(ctx: _Ctx) -> ReconcilePlan | None:
    """Emit pre-launch ``renew_lease`` iff authority is ``bounded_lease`` on a ``claimed`` attempt."""
    obs = ctx.obs
    if not (
        obs.observed
        and obs.attempt_status == "claimed"
        and obs.authority_mode == _k.AuthorityMode.BOUNDED_LEASE.value
        and obs.launch_consumed is not True
        and not obs.shared_settled
        and obs.lease_expires_at is not None
    ):
        return None
    if is_prelaunch_lease_expired(obs, ctx.now):
        return None
    now_dt = _k.parse_utc_strict(ctx.now)
    # Never renew an un-authorized AUTH_PENDING bounded lease past its pre-launch handoff timeout.
    if ctx.rec.state is _S.AUTH_PENDING and ctx.rec.execution.launch_id is None and obs.launch_id is None:
        elapsed = (now_dt - _k.parse_utc_strict(ctx.rec.updated_at)).total_seconds()
        effective_timeout_s = (
            obs.launch_handoff_timeout_seconds if obs.launch_handoff_timeout_seconds is not None else ctx.timeout_s
        )
        if elapsed >= effective_timeout_s:
            return None
    due_at = _k.parse_utc_strict(obs.lease_renew_at or obs.lease_expires_at)
    if now_dt < due_at:
        return None
    if not ctx.has(_CAP_RENEW):
        return ctx.wait("capability_denied", "CLAIM_AND_RENEW required", blk=True)
    # Delegate lease TTL calculation to ProjectStore's persisted LeasePolicy (lease_expires_at=None).
    req = _ports.SyncRunningRequest("renew_lease", **ctx.scope(), lease_expires_at=None)
    return ctx.plan(SubmitSharedSync(req), r=_reason("lease_renewal_required"))


def _plan_prelaunch_empty(ctx: _Ctx) -> ReconcilePlan:
    if not ctx.ev.missing_files_proven_enoent:
        return ctx.wait("evidence_metadata_unreadable", "missing files not proven ENOENT")
    if (renew_plan := _plan_prelaunch_lease_renewal(ctx)) is not None:
        return renew_plan
    if ctx.handoff:
        return ctx.wait("launch_handoff_active", "runner launch handoff is active")
    if (
        ctx.rec.state is _S.AUTH_PENDING
        and ctx.rec.execution.launch_id is None
        and ctx.obs.observed
        and ctx.obs.launch_consumed is not True
    ):
        if ctx.settled() and _absent(ctx.w_probe):
            if ctx.obs.release_due is not None and (err := _rd_error(ctx.rec, ctx.obs.release_due)) is not None:
                return ctx.fault(err.code, "release_due invalid", err)
            allow_settled = ctx.obs.release_due is None or ctx.obs.release_due.get("acked") is not False
            return ctx.close_unstarted(
                None, "unstarted_closed_settled" if allow_settled else "unstarted_closed", allow_settled
            )
        if (
            ctx.obs.launch_id is None
            and ctx.obs.attempt_status == "claimed"
            and ctx.obs.authority_mode == _k.AuthorityMode.BOUNDED_LEASE.value
            and not ctx.obs.shared_settled
            and is_prelaunch_lease_expired(ctx.obs, ctx.now)
        ):
            if not _absent(ctx.w_probe):
                return ctx.wait("wrapper_not_proven_absent", "wrapper probe must be ABSENT")
            return ctx.expire_prelaunch()
    ref_ts = (
        ctx.rec.created_at
        if (ctx.rec.state is _S.LAUNCH_INTENT and not ctx.rec.execution.evidence_dir_created)
        else ctx.rec.updated_at
    )
    effective_timeout_s = (
        ctx.obs.launch_handoff_timeout_seconds if ctx.obs.launch_handoff_timeout_seconds is not None else ctx.timeout_s
    )
    elapsed = (_k.parse_utc_strict(ctx.now) - _k.parse_utc_strict(ref_ts)).total_seconds()
    if elapsed < effective_timeout_s:
        return ctx.wait(
            "launch_handoff_timeout_pending", f"elapsed={elapsed:.3f}s < timeout={effective_timeout_s:.3f}s"
        )
    if not ctx.obs.observed:
        return ctx.observe("awaiting_shared_observation", "observe before sealing timed-out launch")
    if ctx.obs.launch_consumed is True:
        if (winner := ctx.obs.winner_claimant) is None:
            return ctx.observe("missing_winner_claimant", "consumed launch lacks winner_claimant")
        if not _claimant_matches(ctx.rec, winner):
            return ctx.fault("winner_claimant_mismatch", "winner_claimant mismatches responsibility")
        return (
            ctx.seal(winner.launch_id, winner.runner_nonce, "launch_consumed_creator_dead_before_intent")
            if _absent(ctx.w_probe)
            else ctx.wait("consumed_creator_not_proven_absent", "winner_claimant must be ABSENT")
        )
    if not _absent(ctx.w_probe):
        return ctx.wait("wrapper_not_proven_absent", "wrapper probe must be ABSENT")
    if (lid := ctx.rec.execution.launch_id) is None:
        if ctx.settled():
            if ctx.obs.release_due is not None and (err := _rd_error(ctx.rec, ctx.obs.release_due)) is not None:
                return ctx.fault(err.code, "release_due invalid", err)
            allow_settled = ctx.obs.release_due is None or ctx.obs.release_due.get("acked") is not False
            return ctx.close_unstarted(
                None, "unstarted_closed_settled" if allow_settled else "unstarted_closed", allow_settled
            )
        if ctx.rec.state is _S.AUTH_PENDING and ctx.obs.launch_id is not None:
            return ctx.plan(
                ctx.tr(
                    _m.MarkLaunchAuthorized(ctx.obs.launch_id, evidence_dir_created=False),
                    "reconstructed_launch_authorized",
                ),
                r=_reason("reconstruct_launch_authorized"),
            )
        if (
            ctx.rec.state is _S.AUTH_PENDING
            and ctx.obs.observed
            and ctx.obs.launch_id is None
            and ctx.obs.attempt_status == "claimed"
            and ctx.obs.authority_mode == _k.AuthorityMode.HOLDER_BOUND.value
            and not ctx.obs.shared_settled
        ):
            return ctx.expire_prelaunch(reason="holder_prelaunch_timeout")
        return ctx.observe("missing_launch_id_for_seal", "AUTH_PENDING lacks launch_id")
    nonce = None if ctx.rec.execution.launch_claimant is None else ctx.rec.execution.launch_claimant.runner_nonce
    return ctx.seal(lid, nonce, "empty_evidence_handoff_timeout")


def _plan_prelaunch(ctx: _Ctx) -> ReconcilePlan:
    rec, ev = ctx.rec, ctx.ev
    if not ev.evidence_dir_readable:
        return ctx.wait("evidence_metadata_unreadable", "evidence directory is unreadable")
    if not ctx.has(_CAP_MUT):
        return ctx.observe("capability_denied", "MUTATE_CAPACITY required for pre-launch recovery", blk=True)
    chk = _proofs.classify_evidence_consistency(
        rec,
        intent_pending=ev.intent_pending,
        launch_aborted=ev.launch_aborted,
        intent=ev.intent,
        registration=ev.registration,
        exit_record=ev.exit_record,
    )
    if chk.verdict is _proofs.ProofCheckVerdict.INVALID:
        code = chk.reason.code if chk.reason else "evidence_corrupt"
        # Crash between MarkLaunchPending and MarkLive leaves valid registration while AUTH_PENDING.
        if (
            rec.state is _S.AUTH_PENDING
            and code == "unexpected_registration_for_state"
            and ev.intent
            and ev.registration
        ):
            pre = _proofs.classify_evidence_consistency(rec, intent_pending=ev.intent_pending, intent=ev.intent)
            if pre.verdict is not _proofs.ProofCheckVerdict.INVALID and _reg_matches_intent(
                rec, ev.intent, ev.registration
            ):
                return ctx.plan(
                    ctx.tr(_m.MarkLaunchPending((ev.intent_pending or ev.intent).claimant), "launch_pending_bound")
                )
        foreign = ev.intent_pending is not None and (
            (rec.execution.launch_claimant is not None and ev.intent_pending.claimant != rec.execution.launch_claimant)
            or any(type(m) is str and m.startswith("intent_pending.") for m in chk.details.get("mismatches", ()))
        )
        return ctx.fault(
            "foreign_claimant" if foreign else code, "pre-launch inconsistent", None if foreign else chk.reason
        )
    if rec.state is _S.AUTH_PENDING and ev.intent_pending is not None:
        return ctx.plan(ctx.tr(_m.MarkLaunchPending(ev.intent_pending.claimant), "launch_pending_bound"))
    if (reg := ev.registration) is not None:
        reg_chk = _proofs.verify_running_proof(rec, reg)
        if reg_chk.verdict is _proofs.ProofCheckVerdict.INVALID:
            return ctx.fault(
                reg_chk.reason.code if reg_chk.reason else "registration_invalid", "invalid", reg_chk.reason
            )
        return ctx.plan(ctx.tr(_m.MarkLive(reg.process_identity, reg.process_created_at), "registration_verified_live"))
    if ev.launch_aborted is not None:
        return _plan_prelaunch_aborted(ctx)
    if ev.intent is not None:
        if rec.state is _S.AUTH_PENDING:
            return ctx.plan(ctx.tr(_m.MarkLaunchPending(ev.intent.claimant), "launch_pending_bound"))
        if ev.spawn_failed is not None:
            if not _absent(ctx.w_probe):
                return ctx.wait("awaiting_wrapper_exit_for_spawn_failed", "wrapper must be ABSENT")
            return _spawn_failed_plan(ctx)
        if _absent(ctx.w_probe):
            ref = _reason("intent_without_registration_wrapper_dead")
            tr_u = _m.MarkLaunchUnverifiable(_digest_of(ev.intent.to_dict()), ref)
            return ctx.plan(ctx.tr(tr_u, ref.code, ref), r=ref)
        return ctx.wait("awaiting_registration_or_wrapper_exit", "intent exists without registration")
    if ev.intent_pending is not None:
        clm = ev.intent_pending.claimant
        if rec.execution.launch_claimant is None:
            return ctx.plan(ctx.tr(_m.MarkLaunchPending(clm), "launch_pending_bound"))
        if not ev.missing_files_proven_enoent:
            return ctx.wait("evidence_metadata_unreadable", "missing files not proven ENOENT")
        if not _absent(ctx.w_probe):
            if (renew_plan := _plan_prelaunch_lease_renewal(ctx)) is not None:
                return renew_plan
            return ctx.wait("pending_creator_not_proven_absent", "Pending-Only creator is ALIVE or UNKNOWN")
        if ctx.obs.launch_consumed is True and ctx.obs.winner_claimant and ctx.obs.winner_claimant != clm:
            return ctx.fault("winner_claimant_mismatch", "winner_claimant differs from intent_pending")
        return ctx.seal(
            clm.launch_id,
            clm.runner_nonce,
            "launch_consumed_creator_dead_before_intent" if ctx.obs.launch_consumed else "pending_only_creator_dead",
        )
    return _plan_prelaunch_empty(ctx)


def _plan_live(ctx: _Ctx) -> ReconcilePlan:
    rec, obs, ex = ctx.rec, ctx.obs, ctx.rec.execution
    if obs.superseded and not ex.detached_historical:
        if not ctx.has(_CAP_MUT):
            return ctx.wait("capability_denied", "MUTATE_CAPACITY required", blk=True)
        if not obs.supersede_tx_id:
            return ctx.observe("missing_supersede_tx_id", "lacks supersede_tx_id")
        return ctx.plan(ctx.tr(_m.MarkDetachedHistorical(obs.supersede_tx_id), "detached_historical_marked"))
    if ctx.ev.exit_record is not None:
        return _exit_plan(ctx, "process_exited_verified")
    if _is_abnormal_exit_candidate(ctx):
        return _abnormal_exit_plan(ctx, "runner_exited_without_exit_record")
    if ex.detached_historical:
        return ctx.wait("detached_historical_running", "superseded attempt runs until exit")
    if not obs.observed:
        return ctx.observe("awaiting_shared_observation", "observe LIVE before SyncRunning")
    if obs.attempt_status in (None, "starting", "claimed", "pending", "launch_authorized") and not obs.shared_settled:
        if not ctx.has(_CAP_PUB):
            return ctx.wait("capability_denied", "PUBLISH_EXECUTION_STATE required", blk=True)
        d = None if ctx.ev.registration is None else _digest_of(ctx.ev.registration.to_dict())
        req = _ports.SyncRunningRequest(
            "publish_running", **ctx.scope(), process_identity=ex.process_identity, proof_digest=d
        )
        return ctx.plan(SubmitSharedSync(req), r=_reason("sync_running_required"))
    if obs.terminate_running:
        if not ctx.has(_CAP_TERM):
            return ctx.wait("capability_denied", "MUTATE_CAPACITY | SEND_SIGNAL required", blk=True)
        assert ex.process_identity is not None
        cause, scope = obs.termination_cause or "shared_terminate_running", ctx.scope()
        did = _proofs.compute_termination_decision_id(**scope, binding_gen=rec.identity.binding_generation, cause=cause)
        raw_eff = None if obs.release_due is None else obs.release_due.get("effect_id")
        eff_id = raw_eff if type(raw_eff) is str and raw_eff else None
        mark = ctx.tr(_m.MarkTerminating(did, cause, eff_id), "terminate_running_requested")
        return ctx.plan(ctx.term(cause, ex.process_identity, did), mark, r=_reason("terminate_running_requested"))
    return ctx.wait("live_running", "attempt is running and synchronized")


def _plan_terminating(ctx: _Ctx) -> ReconcilePlan:
    ex = ctx.rec.execution
    did = ex.termination_decision_id
    assert did is not None
    dec = next((item for item in ctx.ev.terminations if item.decision_id == did), None)
    if ctx.ev.exit_record is not None:
        pend = dec if dec and dec.state is _term.TerminationState.PENDING else None
        return _exit_plan(ctx, "process_exited_during_termination", pend)
    if _is_abnormal_exit_candidate(ctx):
        pend = dec if dec and dec.state is _term.TerminationState.PENDING else None
        return _abnormal_exit_plan(ctx, "runner_exited_without_exit_record", pend)
    if not ctx.has(_CAP_TERM):
        return ctx.wait("capability_denied", "MUTATE_CAPACITY | SEND_SIGNAL required", blk=True)
    if dec is None:
        if ctx.obs.superseded:
            if not ctx.obs.supersede_tx_id:
                return ctx.observe("missing_supersede_tx_id", "lacks supersede_tx_id")
            if not ex.process_identity or not ex.process_created_at:
                return ctx.wait("missing_process_identity_for_termination", "missing process_identity")
            ref = _reason("termination_superseded")
            return ctx.plan(
                ctx.tr(_m.MarkDetachedHistorical(ctx.obs.supersede_tx_id), "detached_historical_marked", ref),
                r=ref,
            )
        if not ex.process_identity:
            return ctx.wait("missing_process_identity_for_termination", "missing process_identity")
        return ctx.plan(
            ctx.term(ex.termination_reason or "termination_recovery", ex.process_identity, did),
            r=_reason("recreate_termination_decision"),
        )
    if dec.shared_commitment is _term.SharedCommitmentState.PENDING:
        if not ctx.obs.observed:
            return ctx.observe("awaiting_shared_observation", "observe TERMINATING before commit_termination_signal")
        if ctx.obs.superseded:
            if not ctx.obs.supersede_tx_id:
                return ctx.observe("missing_supersede_tx_id", "lacks supersede_tx_id")
            if not ex.process_identity or not ex.process_created_at:
                return ctx.wait("missing_process_identity_for_termination", "missing process_identity")
            ref = _reason("termination_superseded")
            actions: list[ReconcileAction] = []
            if dec.state is _term.TerminationState.PENDING:
                actions.append(ctx.term(dec.cause, dec.process_identity, dec.decision_id, mark_superseded=True))
            actions.append(
                ctx.tr(_m.MarkDetachedHistorical(ctx.obs.supersede_tx_id), "detached_historical_marked", ref)
            )
            return ctx.plan(*actions, r=ref)
        if not ctx.has(_CAP_PUB):
            return ctx.wait("capability_denied", "PUBLISH_EXECUTION_STATE required", blk=True)
        ref = _reason("commit_termination_signal")
        req = _ports.CommitTerminationSignalRequest(
            **ctx.scope(),
            signal_kind="cancel_request",
            decision_id=_k.OperationId(dec.decision_id),
            requested_at=dec.created_at,
            reason=ref,
            process_identity=dec.process_identity,
        )
        return ctx.plan(SubmitSharedSync(req), r=ref)
    if dec.state in (_term.TerminationState.CONFIRMED, _term.TerminationState.SUPERSEDED):
        return ctx.wait(f"termination_{dec.state.value}_awaiting_exit_record", "awaiting durable exit.json")
    return ctx.plan(
        ctx.term(dec.cause, dec.process_identity, dec.decision_id, step_signal=True),
        r=_reason("step_termination_signal"),
    )


def _plan_exit_awaiting_shared(ctx: _Ctx) -> ReconcilePlan:
    rec, obs = ctx.rec, ctx.obs
    if not obs.observed:
        return ctx.observe("awaiting_shared_observation", "observe settlement", blk=not ctx.has(_CAP_SET))
    if (rd := obs.release_due) is not None:
        rd_chk = _proofs.verify_release_due_proof(rec, rd)
        if rd_chk.verdict is _proofs.ProofCheckVerdict.INVALID or rd_chk.digest is None:
            return ctx.fault(rd_chk.reason.code if rd_chk.reason else "release_due_invalid", "invalid", rd_chk.reason)
        if rd_chk.verdict is _proofs.ProofCheckVerdict.REPAIRABLE:
            if not ctx.has(_CAP_PUB):
                return ctx.wait("capability_denied", "PUBLISH_EXECUTION_STATE required", blk=True)
            req = _ports.AckReleaseDueRequest(
                **ctx.scope(), release_due_effect_id=str(rd["effect_id"]), transition_digest=rd_chk.digest
            )
            return ctx.plan(SubmitSharedSync(req), r=_reason("ack_release_due_required"))
    raw_eff = None if obs.release_due is None else obs.release_due.get("effect_id")
    eff_id = raw_eff if type(raw_eff) is str and raw_eff else None
    if obs.shared_settled:
        if not ctx.has(_CAP_SET):
            return ctx.wait("capability_denied", "MUTATE_CAPACITY | RECONCILE_SETTLED_CLEANUP required", blk=True)
        if (s := ctx.settled()) is None:
            return ctx.observe("incomplete_shared_settlement_proof", "missing settlement proof fields")
        tr = _m.MarkSharedSettled(
            s[3], s[0], s[1], s[2], eff_id, obs.task_tombstone or s[0] == "task_cleaned_tombstone"
        )
        return ctx.plan(ctx.tr(tr, "shared_settled_verified"))
    if not ctx.has(_CAP_PUB):
        return ctx.wait("capability_denied", "PUBLISH_EXECUTION_STATE required", blk=True)
    proof, ab = rec.execution.local_exit_proof, ctx.ev.launch_aborted
    if proof is not None and proof.get("unstarted_closed") is True:
        if obs.launch_consumed is False:
            raw_d = proof.get("aborted_digest")
            ab_d = _k.Digest(raw_d) if type(raw_d) is str else (_digest_of(ab.to_dict()) if ab else None)
            lid = rec.execution.launch_id or (ab.launch_id if ab else None)
            return (
                ctx.close_sync(lid, ab_d, "unstarted_close_awaiting_shared")
                if (ab_d and lid)
                else ctx.wait("missing_unstarted_close_proof", "missing proof")
            )
        if obs.launch_consumed is None:
            return ctx.observe("awaiting_launch_consumed_state", "observe launch_consumed")
        return ctx.commit_term(
            _digest_of(proof), None, "launch_consumed_creator_dead_before_intent", release_due_effect_id=eff_id
        )
    is_cancelled = (
        obs.terminate_running
        or rec.execution.termination_decision_id is not None
        or rec.execution.termination_reason == "shared_terminate_running"
    )
    if ctx.ev.exit_record is not None:
        chk = _proofs.verify_exit_proof(rec, ctx.ev.registration, ctx.ev.exit_record)
        if chk.verdict is _proofs.ProofCheckVerdict.INVALID or chk.digest is None:
            return ctx.fault(chk.reason.code if chk.reason else "exit_proof_invalid", "exit.json invalid", chk.reason)
        code = ctx.ev.exit_record.observed_exit_code
        term_status = "succeeded" if code == 0 else ("cancelled" if is_cancelled else "failed")
        return ctx.commit_term(
            chk.digest,
            code,
            term_status,
            signal=ctx.ev.exit_record.signal,
            release_due_effect_id=eff_id,
        )
    if proof is not None:
        raw_sig = proof.get("signal")
        sig = raw_sig if type(raw_sig) is int and raw_sig >= 0 else None
        raw_code = proof.get("observed_exit_code")
        raw_exit_digest = proof.get("exit_digest")
        if raw_exit_digest is not None:
            parsed_digest = _parse_valid_digest(raw_exit_digest)
            if parsed_digest is None:
                return ctx.wait("incomplete_local_exit_proof", "local_exit_proof has malformed exit_digest")
            digest = parsed_digest
        else:
            digest = _digest_of(proof)
        is_abnormal = proof.get("abnormal_exit") is True or proof.get("exit_code_unknown") is True
        if is_abnormal:
            if (
                proof.get("abnormal_exit") is not True
                or proof.get("exit_code_unknown") is not True
                or _parse_valid_digest(proof.get("registration_digest")) is None
                or raw_code is not None
            ):
                return ctx.wait(
                    "incomplete_local_exit_proof",
                    "abnormal-exit local_exit_proof is incomplete or contradictory",
                )
            return ctx.commit_term(
                digest,
                None,
                "cancelled" if is_cancelled else "failed",
                signal=sig,
                release_due_effect_id=eff_id,
            )
        if type(raw_code) is int:
            term_status = "succeeded" if raw_code == 0 else ("cancelled" if is_cancelled else "failed")
            return ctx.commit_term(
                digest,
                raw_code,
                term_status,
                signal=sig,
                release_due_effect_id=eff_id,
            )
        return ctx.wait("incomplete_local_exit_proof", "local_exit_proof lacks valid observed_exit_code")
    return ctx.wait("missing_local_exit_proof", "EXIT_AWAITING_SHARED lacks local_exit_proof")


def _plan_shared_settled(ctx: _Ctx) -> ReconcilePlan:
    rec, ev = ctx.rec, ctx.ev
    if not ctx.has(_CAP_RCPT):
        return ctx.wait("capability_denied", "CLEANUP_RECEIPT required", blk=True)
    if not ev.evidence_dir_readable:
        return ctx.wait("evidence_metadata_unreadable", "evidence directory must be readable")
    if ((rec.execution.process_identity or ev.registration) and not _absent(ctx.p_probe)) or _not_absent(ctx.p_probe):
        return ctx.wait("awaiting_pgid_absent", "process group must be ABSENT")
    if ((rec.execution.launch_claimant or ev.intent_pending) and not _absent(ctx.w_probe)) or _not_absent(ctx.w_probe):
        return ctx.wait("awaiting_wrapper_absent", "wrapper must be ABSENT")
    if not (
        ev.launch_aborted
        or ev.intent
        or ev.registration
        or ev.exit_record
        or ctx.obs.launch_consumed is True
        or (ev.intent_pending is None and ev.missing_files_proven_enoent)
    ):
        return ctx.wait("launch_gate_not_sealed", "launch gate is neither sealed nor consumed")
    holders = (
        rec.execution.process_identity,
        rec.execution.launch_claimant,
        ev.intent_pending.claimant if ev.intent_pending else None,
        ev.intent.claimant if ev.intent else None,
        ev.registration.process_identity if ev.registration else None,
        ev.exit_record.process_identity if ev.exit_record else None,
    )
    if (host := next((h for h in holders if h is not None), None)) is not None:
        host_id, boot_id = host.host_id, host.boot_id
    elif ctx.local_host_scope is not None and (
        rec.settlement.shared_proof_kind == "unconsumed_closed"
        or (
            rec.settlement.shared_proof_kind in ("task_cleaned_tombstone", "proven_no_effect", "terminal_attempt")
            and rec.execution.local_exit_proof is not None
            and rec.execution.local_exit_proof.get("unstarted_closed") is True
        )
    ):
        host_id, boot_id = ctx.local_host_scope
    else:
        return ctx.wait("missing_host_boot_identity", "missing host_id and boot_id for receipt")
    st, i = rec.settlement, rec.identity
    assert st.shared_proof_kind and st.shared_proof_ref and st.shared_proof_digest and rec.execution.local_exited_at
    principal: _m.CleanupPrincipalLiteral = "live_agent" if ctx.has(_CAP_MUT) else "cli_drain"
    rid_payload = {
        "acquisition_id": rec.acquisition_id.value,
        "runtime_id": i.runtime_id.value,
        "binding_generation": i.binding_generation.value,
        "shared_proof_digest": st.shared_proof_digest.value,
        "issued_by_principal": principal,
    }
    rid = canonical_json_digest(rid_payload)
    w_proof = _m.WritersQuiescentProof(
        host_id=host_id,
        boot_id=boot_id,
        pgid_absent_verified=True,
        wrapper_absent_verified=True,
        launch_gate_sealed_or_consumed=True,
        verified_at=ctx.now,
    )
    receipt = _m.CleanupReceipt(
        schema_version=2,
        receipt_id=f"rcpt-{rid[:48]}",
        issued_at=ctx.now,
        issued_by_principal=principal,
        runtime_id=i.runtime_id,
        project_id=i.project_id,
        binding_generation=i.binding_generation,
        acquisition_id=rec.acquisition_id,
        task_id=i.task_id,
        attempt_id=i.attempt_id,
        attempt_number=i.attempt_number,
        fencing_token=i.fencing_token,
        operation_id=None,
        shared_proof_kind=st.shared_proof_kind,
        shared_proof_ref=st.shared_proof_ref,
        shared_proof_digest=st.shared_proof_digest,
        capacity_released_at=rec.execution.local_exited_at,
        writers_quiescent_proof=w_proof,
    )
    return ctx.plan(ctx.tr(_m.IssueCleanupReceipt(receipt), "issue_cleanup_receipt"))


def plan_attempt_reconciliation(
    record: _m.LocalResponsibilityRecord,
    *,
    evidence: EvidenceBundle,
    wrapper_probe: ProcessProbeResult | None,
    pgid_probe: ProcessProbeResult | None,
    shared_obs: SharedAttemptObservation | None,
    handoff_active: bool,
    capabilities: _k.PrincipalCapabilities,
    now_utc: str,
    launch_handoff_timeout_seconds: float = 30.0,
    local_host_scope: tuple[_k.HostId, _k.BootId] | None = None,
) -> ReconcilePlan:
    """Compute a pure reconciliation plan across all 10 ``LocalResponsibilityState`` states."""
    _req(record, _m.LocalResponsibilityRecord, "record")
    _req(evidence, EvidenceBundle, "evidence")
    _req(capabilities, _k.PrincipalCapabilities, "capabilities")
    _k.require_strict_bool(handoff_active, "handoff_active")
    _k.parse_utc_strict(now_utc)
    timeout_s = _k.require_finite_float(launch_handoff_timeout_seconds, "launch_handoff_timeout_seconds", min_value=0.0)
    obs = SharedAttemptObservation() if shared_obs is None else shared_obs
    _req(obs, SharedAttemptObservation, "shared_obs")
    if wrapper_probe is not None:
        _req(wrapper_probe, ProcessProbeResult, "wrapper_probe")
    if pgid_probe is not None:
        _req(pgid_probe, ProcessProbeResult, "pgid_probe")
    ctx = _Ctx(
        record,
        evidence,
        wrapper_probe,
        pgid_probe,
        obs,
        handoff_active,
        capabilities,
        now_utc,
        timeout_s,
        local_host_scope,
    )
    s, ex, ident = record.state, record.execution, record.identity
    if s is _S.RESERVED_UNSENT:
        if handoff_active:
            return ctx.wait("reserved_unsent_awaiting_send_gate", "awaiting send gate", blk=not ctx.has(_CAP_MUT))
        if not ctx.has(_CAP_MUT):
            return ctx.wait("capability_denied", "MUTATE_CAPACITY required", blk=True)
        match = _m.ReservationMatch(
            project_id=ident.project_id,
            binding_generation=ident.binding_generation,
            task_id=ident.task_id,
            lane=record.resources.lane,
            gpu_ids=record.resources.gpu_ids,
            cpu_slots=record.resources.cpu_slots,
        )
        reason = _reason("release_orphaned_reserved_unsent")
        return ctx.plan(
            ReleaseUnpreparedOffer(record.acquisition_id, _k.ExpectedRevision(_k.Revision(record.rev)), match, reason),
            r=reason,
        )
    if s is _S.MAY_HAVE_SENT:
        return _plan_may_have_sent(ctx)
    if s in (_S.AUTH_PENDING, _S.LAUNCH_INTENT):
        return _plan_prelaunch(ctx)
    if s is _S.LIVE:
        return _plan_live(ctx)
    if s is _S.LAUNCH_UNVERIFIABLE:
        ref = ex.launch_unverifiable_reason or _reason("launch_unverifiable")
        msg = "permanently holds capacity"
        return (
            ctx.plan(RecordFault("launch_unverifiable", ref, msg), NoopWait(ref, msg), r=ref)
            if ctx.has(_CAP_MUT)
            else ctx.wait(ref.code, msg, blk=True, r=ref)
        )
    if s is _S.TERMINATING:
        return _plan_terminating(ctx)
    if s is _S.EXIT_AWAITING_SHARED:
        return _plan_exit_awaiting_shared(ctx)
    if s is _S.SHARED_SETTLED:
        return _plan_shared_settled(ctx)
    if s is _S.CLEANUP_RECEIPT_ISSUED:
        if not ctx.has(_CAP_RET):
            return ctx.wait("capability_denied", "RECONCILE_SETTLED_CLEANUP | CLEANUP_RECEIPT required", blk=True)
        assert ident.attempt_id is not None and record.cleanup_receipt is not None
        rcpt = record.cleanup_receipt
        shared_ack_verified = False
        if rcpt.operation_id is not None and obs.observed:
            if obs.task_tombstone is True:
                shared_ack_verified = True
            elif (
                obs.shared_settled
                and obs.shared_proof_ref == rcpt.receipt_id
                and obs.shared_proof_digest == rcpt.digest()
            ):
                shared_ack_verified = True
        adv = AdvanceEvidenceCleanup(
            record.acquisition_id,
            ident.project_id,
            ident.task_id,
            ident.attempt_id,
            rcpt.operation_id,
            shared_ack_verified=shared_ack_verified,
        )
        return ctx.plan(adv, r=_reason("advance_evidence_cleanup"))
    raise _k.ValidationError("unknown_state", f"Unsupported LocalResponsibilityState: {s!r}")


__all__ = (
    "AdvanceEvidenceCleanup",
    "CreateOrAdvanceTermination",
    "EvidenceBundle",
    "NoopWait",
    "ReconcileAction",
    "ReconcilePlan",
    "RecordFault",
    "ResolveFault",
    "SealCompensatedClosed",
    "SharedAttemptObservation",
    "SharedSyncRequest",
    "SubmitResponsibilityTransition",
    "SubmitSharedSync",
    "plan_attempt_reconciliation",
    "validate_task_tombstone_proof",
)
