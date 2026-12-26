"""Three L2 ``execution/ports.py`` adapters and pinned cleanup-ack helpers for ``qexp.agent``."""

from __future__ import annotations

import secrets
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any

from .. import isolation as _iso
from .. import kernel as _k
from .. import machine as _m
from .. import storage as _s
from ..execution import ports as _p
from .local_lanes import LocalCommitCompletion, LocalCommitKind, LocalCommitLane, LocalCommitOp
from .telemetry import AgentReasonCode, FaultStore, agent_reason

_CleanupIntentAny = _p.LocalCleanupIntent | _iso.LocalCleanupIntent
_InflightOpKey = tuple[_k.OperationId, _k.AcquisitionId, _k.ExpectedRevision]
_OUTCOMES = (_m.TransitionApplied, _m.TransitionCasConflict, _m.TransitionNotFound, _m.RecordUnlinked, _m.BusyLockYield)
_OBS_CODEC = _s.StrictJsonCodec(max_depth=16)
_OBS_BOOL_KEYS = frozenset(
    (
        "launch_consumed",
        "shared_settled",
        "superseded",
        "task_tombstone",
        "terminate_running",
        "lease_expired",
        "task_missing",
        "attempt_missing",
        "needs_reconcile_tx",
        "stale_fencing",
    )
)
_OBS_JSON_KEYS = frozenset(("winner_claimant", "release_due"))
_OBS_KNOWN_KEYS = (
    _OBS_BOOL_KEYS
    | _OBS_JSON_KEYS
    | frozenset(
        (
            "attempt_status",
            "authority_mode",
            "observed_at",
            "lease_expires_at",
            "lease_renew_at",
            "shared_outcome",
            "shared_proof_kind",
            "shared_proof_ref",
            "task_phase",
            "termination_cause",
            "supersede_tx_id",
            "shared_proof_digest",
        )
    )
)
_BOOL_TOKENS = {"true": True, "false": False}


def decode_observe_json_object(raw: object) -> dict[str, Any] | None:
    """Decode a ``dict`` or strict UTF-8 JSON object string from ``ObserveScopeState`` entries."""
    if isinstance(raw, dict):
        return raw
    if type(raw) is not str:
        return None
    try:
        obj = _OBS_CODEC.decode_bytes(raw.encode("utf-8"), max_bytes=32_768, record_type="observe_entry")
    except (_s.StrictJsonError, _s.RecordSizeError):
        return None
    return obj if isinstance(obj, dict) else None


def merge_observe_summary_entries(
    entries: Mapping[str, Any],
    *,
    attempt_key: str | None = None,
    conflict_keys: frozenset[str] = frozenset(),
    require_str_envelopes: bool = False,
) -> dict[str, Any] | None:
    """Expand ``attempt``/``attempt_key`` JSON envelopes and merge flat ``summary_entries``."""
    if not entries:
        return None
    merged: dict[str, Any] = {}
    env_keys = tuple(key for key in ("attempt", attempt_key) if key and key in entries)

    def _merge_checked(source: Mapping[str, Any]) -> bool:
        for key, value in source.items():
            if key in conflict_keys and key in merged and merged[key] != value:
                return False
            merged[key] = value
        return True

    for key in env_keys:
        raw_envelope = entries[key]
        if require_str_envelopes and type(raw_envelope) is not str:
            return None
        decoded = decode_observe_json_object(raw_envelope)
        if decoded is None or not _merge_checked(decoded):
            return None
    flat_entries = {key: value for key, value in entries.items() if key not in env_keys}
    if not _merge_checked(flat_entries):
        return None
    return merged


def _default_utc_now() -> str:
    return _k.format_utc_seconds(datetime.now(timezone.utc))


def _check_intent(intent: _CleanupIntentAny) -> None:
    if not isinstance(intent, (_p.LocalCleanupIntent, _iso.LocalCleanupIntent)):
        raise _k.ValidationError("invalid_cleanup_intent", f"Expected LocalCleanupIntent, got {type(intent).__name__}.")


def _check_attempts(expected: Sequence[Any], verified: Sequence[Any]) -> None:
    missing = set(expected) - set(verified)
    if missing:
        raise _k.ValidationError(
            "cleanup_ack_attempts_incomplete",
            f"verified_attempt_ids missing expected attempts: {sorted(a.value for a in missing)!r}.",
        )


def to_wire_cleanup_ack_evidence(
    evidence: _p.LocalCleanupAckEvidence, *, expected_intent: _CleanupIntentAny
) -> _iso.LocalCleanupAckEvidence:
    """Convert 10-field cleanup ack evidence to pinned 6-field wire DTO; fail closed on mismatch."""
    _check_intent(expected_intent)
    if not isinstance(evidence, _p.LocalCleanupAckEvidence):
        raise _k.ValidationError("invalid_cleanup_ack_evidence", "Expected execution LocalCleanupAckEvidence.")
    checks = (
        (evidence.obligation_id, expected_intent.obligation_id, "cleanup_ack_obligation_mismatch"),
        (evidence.task_id, expected_intent.task_id, "cleanup_ack_task_mismatch"),
        (evidence.cleanup_revision, expected_intent.cleanup_revision, "cleanup_ack_revision_mismatch"),
        (evidence.machine_name, expected_intent.required_local_machine, "cleanup_ack_machine_mismatch"),
    )
    for got, want, code in checks:
        if got != want:
            raise _k.ValidationError(code, f"{code}: {got!r} != {want!r}.")
    _check_attempts(expected_intent.expected_attempt_ids, evidence.verified_attempt_ids)
    return _iso.LocalCleanupAckEvidence(
        proof_kind=evidence.proof_kind,
        receipt_id=evidence.receipt_id,
        receipt_digest=evidence.receipt_digest,
        cleaned_acquisition_ids=evidence.cleaned_acquisition_ids,
        verified_attempt_ids=evidence.verified_attempt_ids,
        completed_at=evidence.completed_at,
    )


def build_pinned_cleanup_ack_payload(
    *,
    intent: _CleanupIntentAny,
    evidence: _p.LocalCleanupAckEvidence,
    generation: _k.Generation | None = None,
    phase: str | None = None,
    expected_cursor: str | None = None,
    expected_cursor_digest: _k.Digest | None = None,
    expected_progress_rev: _k.Revision | None = None,
    draining_only: bool = False,
    outbox_continuation: str | None = None,
) -> _iso.AdvanceObligationStepRequestPayload:
    """Build a pinned #11 ``task_cleanup`` payload with ``len(completed_local_cleanup_acks) == 1``."""
    wire_ack = to_wire_cleanup_ack_evidence(evidence, expected_intent=intent)
    return _iso.AdvanceObligationStepRequestPayload(
        intent.obligation_id,
        "task_cleanup",
        generation,
        phase,
        expected_cursor,
        expected_cursor_digest,
        expected_progress_rev,
        draining_only,
        (wire_ack,),
        outbox_continuation=outbox_continuation,
    )


def extract_pinned_cleanup_ack_evidence(
    payload: _iso.AdvanceObligationStepRequestPayload, *, expected_intent: _CleanupIntentAny
) -> _p.LocalCleanupAckEvidence:
    """Expand a pinned #11 wire ack payload into the 10-field domain DTO; fail closed on mismatch."""
    _check_intent(expected_intent)
    if not isinstance(payload, _iso.AdvanceObligationStepRequestPayload):
        raise _k.ValidationError("invalid_obligation_payload", "Expected AdvanceObligationStepRequestPayload.")
    if payload.obligation_id != expected_intent.obligation_id:
        raise _k.ValidationError("cleanup_ack_obligation_mismatch", "payload obligation_id does not match intent.")
    if payload.obligation_kind != "task_cleanup":
        raise _k.ValidationError("cleanup_ack_kind_mismatch", "payload obligation_kind must be 'task_cleanup'.")
    if len(payload.completed_local_cleanup_acks) != 1:
        raise _k.ValidationError(
            "cleanup_ack_cardinality_mismatch",
            f"Expected 1 completed_local_cleanup_acks entry, got {len(payload.completed_local_cleanup_acks)}.",
        )
    wire_ack = payload.completed_local_cleanup_acks[0]
    _check_attempts(expected_intent.expected_attempt_ids, wire_ack.verified_attempt_ids)
    return _p.LocalCleanupAckEvidence(
        obligation_id=expected_intent.obligation_id,
        task_id=expected_intent.task_id,
        cleanup_revision=expected_intent.cleanup_revision,
        machine_name=expected_intent.required_local_machine,
        proof_kind=wire_ack.proof_kind,
        receipt_id=wire_ack.receipt_id,
        receipt_digest=wire_ack.receipt_digest,
        cleaned_acquisition_ids=wire_ack.cleaned_acquisition_ids,
        verified_attempt_ids=wire_ack.verified_attempt_ids,
        completed_at=wire_ack.completed_at,
    )


@dataclass(frozen=True, slots=True)
class BindingContext:
    """Resolved per-project binding metadata supplied to ``AgentExecutionSyncSink``."""

    binding_key: _iso.BindingKey
    canonical_shared_root: str
    registry_revision: _k.Revision
    binding_enabled: bool = True

    def __post_init__(self) -> None:
        if type(self.binding_key) is not _iso.BindingKey:
            raise _k.ValidationError("invalid_binding_key", "binding_key must be BindingKey.")
        if type(self.canonical_shared_root) is not str or not self.canonical_shared_root:
            raise _k.ValidationError("invalid_shared_root", "canonical_shared_root must be non-empty str.")
        if type(self.registry_revision) is not _k.Revision or type(self.binding_enabled) is not bool:
            raise _k.ValidationError("invalid_binding_context", "registry_revision/binding_enabled type mismatch.")


def _serialize_val(value: Any) -> Any:
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, _k.ReasonRef):
        return {"namespace": value.namespace, "code": value.code}
    if hasattr(value, "value") and type(value.value) in (str, int, float, bool):
        return value.value
    if isinstance(value, (list, tuple)):
        return [_serialize_val(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _serialize_val(v) for k, v in value.items()}
    return str(value)


def _decode_obs_entries(entries: Mapping[str, str], attempt_key: str | None = None) -> dict[str, Any]:
    merged = merge_observe_summary_entries(entries, attempt_key=attempt_key, require_str_envelopes=True)
    if merged is None:
        return {"observation_invalid": True}
    out: dict[str, Any] = {}
    for key, value in merged.items():
        if key in _OBS_BOOL_KEYS:
            low = value.strip().lower() if type(value) is str else None
            if type(value) is bool or (key == "launch_consumed" and (value is None or low in ("null", "none"))):
                out[key] = value if type(value) is bool else None
            elif low in _BOOL_TOKENS:
                out[key] = _BOOL_TOKENS[low]
            else:
                return {"observation_invalid": True}
        elif key in _OBS_JSON_KEYS:
            if value is None:
                out[key] = None
            elif (decoded := decode_observe_json_object(value)) is not None:
                out[key] = decoded
            else:
                return {"observation_invalid": True}
        else:
            out[key] = value
    return out if any(key in _OBS_KNOWN_KEYS for key in out) else {"observation_invalid": True}


def _port_event_to_sync_result(event: _iso.PortEvent[Any], *, attempt_key: str | None = None) -> _p.ExecutionSyncResult:
    subject_kind: _k.TxSubjectKind | None = None
    decision_status: _k.TxDecisionStatus | None = None
    payload_dict: dict[str, Any] = {}
    raw = event.payload
    if raw is not None and hasattr(raw, "__dataclass_fields__"):
        pairs: Sequence[tuple[str, Any]] = tuple((f.name, getattr(raw, f.name)) for f in fields(raw))
    else:
        pairs = tuple((str(k), v) for k, v in raw.items()) if isinstance(raw, Mapping) else ()
    for name, val in pairs:
        if name == "subject_kind" and isinstance(val, _k.TxSubjectKind):
            subject_kind = val
        elif name == "decision" and isinstance(val, _k.TxDecisionStatus):
            decision_status = val
        payload_dict[name] = _serialize_val(val)
    if (
        isinstance(raw, _iso.ObserveScopeStateResponsePayload)
        and raw.scope_kind == "attempt"
        and raw.verdict is _k.ProofVerdict.VERIFIED
    ):
        payload_dict.update(_decode_obs_entries(raw.summary_entries, attempt_key))
    return _p.ExecutionSyncResult(
        event.request_id,
        event.authority_status,
        event.effect_status,
        subject_kind,
        decision_status,
        event.reason,
        payload_dict,
    )


class AgentExecutionSyncSink(_p.ExecutionSyncSink):
    """Exact 9-method ``ExecutionSyncSink`` mapping onto frozen families #3/#7/#8/#9/#10."""

    def __init__(
        self,
        port: _iso.ProjectPort,
        *,
        binding_resolver: Callable[[_k.ProjectId], BindingContext],
        clock: Callable[[], str] | None = None,
        request_id_factory: Callable[[], _k.RequestId] | None = None,
        tx_id_factory: Callable[[], _k.TxId] | None = None,
    ) -> None:
        if not callable(binding_resolver) or (clock is not None and not callable(clock)):
            raise _k.ValidationError("invalid_sink_callback", "binding_resolver/clock must be callable.")
        self._port = port
        self._submitter: Callable[[_iso.PortRequest[Any]], None] | None = None
        self._binding_resolver = binding_resolver
        self._clock = _default_utc_now if clock is None else clock
        self._new_req_id = request_id_factory or (lambda: _k.RequestId(secrets.token_hex(16)))
        self._new_tx_id = tx_id_factory or (lambda: _k.TxId(secrets.token_hex(16)))
        self._inflight: dict[_k.RequestId, _p.SyncOperationKey] = {}
        self._buffered: deque[_p.ExecutionSyncResult] = deque()

    def set_submitter(self, submitter: Callable[[_iso.PortRequest[Any]], None] | None) -> None:
        """Route submitted ``PortRequest`` instances through an external arbiter queue."""
        if submitter is not None and not callable(submitter):
            raise _k.ValidationError("invalid_submitter", "submitter must be callable or None.")
        self._submitter = submitter

    def fail_submission(
        self,
        request: _iso.PortRequest[Any],
        reason: _k.ReasonRef | None = None,
    ) -> bool:
        """Synthesize an ``UNKNOWN`` event when deferred port submission fails so callers can retry."""
        if request.request_id not in self._inflight:
            return False
        synthetic = _iso.PortEvent(
            request_id=request.request_id,
            tx_id=request.tx_id,
            operation_kind=request.operation_kind,
            binding_key=request.binding_key,
            executor_epoch=self._port.current_epoch or _k.Epoch(1),
            registry_revision=request.registry_revision,
            authority_status=_k.AuthorityStatus.CURRENT,
            effect_status=_k.EffectStatus.UNKNOWN,
            reason=reason or _k.ReasonRef("agent", "deferred_port_submit_failed"),
            payload=None,
            worker_slot=None,
            latency_ms=0.0,
        )
        return self.ingest_event(synthetic)

    def _submit(
        self,
        project_id: _k.ProjectId,
        op_kind: _iso.OperationKind,
        caps: _k.PrincipalCapabilities,
        payload: Any,
        key: _p.SyncOperationKey,
        tx_id: _k.TxId | None = None,
    ) -> _p.SyncTicket:
        ctx = self._binding_resolver(project_id)
        req_id = self._new_req_id()
        req = _iso.PortRequest(
            req_id,
            self._new_tx_id() if tx_id is None else tx_id,
            op_kind,
            ctx.binding_key,
            ctx.canonical_shared_root,
            ctx.registry_revision,
            _k.PrincipalKind.LIVE_AGENT,
            caps,
            ctx.binding_enabled,
            MappingProxyType({}),
            payload,
        )
        if self._submitter is not None:
            self._submitter(req)
        else:
            self._port.submit(req)
        self._inflight[req_id] = key
        return _p.SyncTicket(key=key, request_id=req_id, enqueued_at=self._clock())

    def _submit_terminal(
        self, req: Any, *, mode: _iso.TerminalCommitMode, digest: _k.Digest, **extra: Any
    ) -> _p.SyncTicket:
        op = _iso.OperationKind.COMMIT_TERMINAL_ATTEMPT
        payload = _iso.CommitTerminalAttemptRequestPayload(
            mode=mode,
            task_id=req.task_id,
            attempt_id=req.attempt_id,
            fencing_token=req.fencing_token,
            transition_digest=digest,
            acquisition_id=req.acquisition_id,
            exit_code=extra.get("exit_code"),
            terminal_status=extra.get("status"),
            terminated_at=extra.get("terminated_at"),
            expected_task_rev=req.expected_task_rev,
            release_due_effect_id=extra.get("release_due_effect_id"),
            signal=extra.get("signal"),
        )
        key = _p.sync_operation_key_for_request(req)
        return self._submit(req.project_id, op, _k.PrincipalCapabilities.PUBLISH_EXECUTION_STATE, payload, key)

    def submit_sync_running(self, req: _p.SyncRunningRequest) -> _p.SyncTicket:
        op = _iso.OperationKind.SYNC_RUNNING_ATTEMPT
        caps = (
            _k.PrincipalCapabilities.CLAIM_AND_RENEW
            if req.sync_kind == "renew_lease"
            else _k.PrincipalCapabilities.PUBLISH_EXECUTION_STATE
        )
        payload = _iso.SyncRunningAttemptRequestPayload(
            sync_kind=req.sync_kind,
            task_id=req.task_id,
            attempt_id=req.attempt_id,
            fencing_token=req.fencing_token,
            lease_expires_at=req.lease_expires_at,
            process_identity=req.process_identity,
            expected_task_rev=req.expected_task_rev,
        )
        return self._submit(req.project_id, op, caps, payload, _p.sync_operation_key_for_request(req))

    def submit_close_unconsumed_launch(self, req: _p.CloseUnconsumedLaunchRequest) -> _p.SyncTicket:
        return self._submit_terminal(req, mode="close_unconsumed_launch", digest=req.aborted_digest)

    def submit_commit_termination_signal(self, req: _p.CommitTerminationSignalRequest) -> _p.SyncTicket:
        # Shared RPC #9 checks PUBLISH_EXECUTION_STATE only (never local SEND_SIGNAL).
        op = _iso.OperationKind.COMMIT_TERMINATION_SIGNAL
        payload = _iso.CommitTerminationSignalRequestPayload(
            task_id=req.task_id,
            attempt_id=req.attempt_id,
            fencing_token=req.fencing_token,
            signal_kind=req.signal_kind,
            decision_id=req.decision_id,
            requested_at=req.requested_at,
            reason=req.reason,
            process_identity=req.process_identity,
        )
        key = _p.sync_operation_key_for_request(req)
        return self._submit(req.project_id, op, _k.PrincipalCapabilities.PUBLISH_EXECUTION_STATE, payload, key)

    def submit_commit_terminal(self, req: _p.CommitTerminalRequest) -> _p.SyncTicket:
        mode: _iso.TerminalCommitMode = (
            "expire_prelaunch"
            if req.expire_prelaunch
            else ("historical_terminal" if req.is_historical else "active_terminal")
        )
        return self._submit_terminal(
            req,
            mode=mode,
            digest=req.transition_digest,
            exit_code=req.exit_code,
            status=req.terminal_status,
            terminated_at=req.terminated_at,
            release_due_effect_id=req.release_due_effect_id,
            signal=req.signal,
        )

    def submit_observe_attempt(self, req: _p.ObserveAttemptRequest) -> _p.SyncTicket:
        op = _iso.OperationKind.OBSERVE_SCOPE_STATE
        payload = _iso.ObserveScopeStateRequestPayload("attempt", task_id=req.task_id, attempt_id=req.attempt_id)
        return self._submit(
            req.project_id, op, _k.PrincipalCapabilities.OBSERVE, payload, _p.sync_operation_key_for_request(req)
        )

    def submit_ack_release_due(self, req: _p.AckReleaseDueRequest) -> _p.SyncTicket:
        return self._submit_terminal(
            req,
            mode="ack_release_due",
            digest=req.transition_digest,
            release_due_effect_id=req.release_due_effect_id,
        )

    def submit_reconcile_tx(self, req: _p.ReconcileTxRequest) -> _p.SyncTicket:
        op = _iso.OperationKind.RECONCILE_TX
        payload = _iso.ReconcileTxRequestPayload(
            mode="execution_reconcile",
            subject_kind=req.subject_kind,
            task_id=req.task_id,
            original_tx_id=req.original_tx_id,
            input_digest=req.input_digest,
            attempt_id=req.attempt_id,
            acquisition_id=req.acquisition_id,
        )
        key = _p.sync_operation_key_for_request(req)
        return self._submit(
            req.project_id, op, _k.PrincipalCapabilities.PUBLISH_EXECUTION_STATE, payload, key, tx_id=req.original_tx_id
        )

    def ingest_event(self, event: _iso.PortEvent[Any]) -> bool:
        """Accept a reactor-polled ``PortEvent`` iff owned by this sink's in-flight requests."""
        key = self._inflight.pop(event.request_id, None)
        if key is None:
            return False
        att_key = key.attempt_id.value if key.attempt_id is not None else None
        self._buffered.append(_port_event_to_sync_result(event, attempt_key=att_key))
        return True

    def poll_results(self, *, max_items: int = 64) -> Sequence[_p.ExecutionSyncResult]:
        """Return only results routed via ``ingest_event()`` (never drains the shared port)."""
        return tuple(self._buffered.popleft() for _ in range(min(len(self._buffered), max_items)))

    def inflight_keys(self) -> frozenset[_p.SyncOperationKey]:
        return frozenset(self._inflight.values())


class AgentResponsibilitySink(_p.ResponsibilitySink):
    """Exact 5-method ``ResponsibilitySink`` bridging ``CapacityLedger`` and ``LocalCommitLane``."""

    def __init__(
        self,
        ledger: _m.CapacityLedger,
        commit_lane: LocalCommitLane,
        *,
        owner_instance_id: _k.InstanceId,
        executor_epoch: _k.Epoch,
        registry_revision: _k.Revision,
        binding_resolver: Callable[[_k.ProjectId], _iso.BindingKey | None] | None = None,
        binding_enabled_resolver: Callable[[_iso.BindingKey], bool] | None = None,
    ) -> None:
        if not isinstance(ledger, _m.CapacityLedger) or not isinstance(commit_lane, LocalCommitLane):
            raise _k.ValidationError("invalid_sink_dependency", "Expected CapacityLedger and LocalCommitLane.")
        if (type(owner_instance_id), type(executor_epoch), type(registry_revision)) != (
            _k.InstanceId,
            _k.Epoch,
            _k.Revision,
        ):
            raise _k.ValidationError(
                "invalid_authority_identity", "owner_instance_id/epoch/registry_revision mismatch."
            )
        if binding_enabled_resolver is not None and binding_resolver is None:
            raise _k.ValidationError("invalid_binding_resolvers", "binding_enabled_resolver requires binding_resolver.")
        self._ledger = ledger
        self._commit_lane = commit_lane
        self._owner_instance_id = owner_instance_id
        self._executor_epoch = executor_epoch
        self._registry_revision = registry_revision
        self._binding_resolver = binding_resolver
        self._binding_enabled_resolver = binding_enabled_resolver
        self._inflight_ops: set[_InflightOpKey] = set()
        self._completed: deque[_p.CompletedTransitionEvent] = deque()
        self.stale_completion_count = 0

    def update_authority(self, *, executor_epoch: _k.Epoch, registry_revision: _k.Revision) -> None:
        """Advance current authority generation so late completions surface as ``stale_completion``."""
        if type(executor_epoch) is not _k.Epoch or type(registry_revision) is not _k.Revision:
            raise _k.ValidationError("invalid_authority_identity", "Expected Epoch and Revision.")
        self._executor_epoch = executor_epoch
        self._registry_revision = registry_revision

    def read_census(self, *, max_records: int = 4096, blocking: bool = False) -> _m.CensusSnapshot | _m.BusyLockYield:
        return self._ledger.read_census(max_records=max_records, blocking=blocking)

    def iter_responsibilities(self) -> Iterator[_m.LocalResponsibilityRecord] | _m.BusyLockYield:
        result = self._ledger.list_responsibilities(blocking=False)
        return result if isinstance(result, _m.BusyLockYield) else iter(result)

    def read_responsibility(self, acquisition_id: _k.AcquisitionId) -> _m.LocalResponsibilityRecord | None:
        return self._ledger.get_responsibility(acquisition_id)

    def submit_transition(
        self,
        acquisition_id: _k.AcquisitionId,
        expected_rev: _k.ExpectedRevision,
        transition: _m.ResponsibilityTransition,
        *,
        capabilities: _k.PrincipalCapabilities,
        op_id: _k.OperationId,
        request_id: _k.RequestId | None = None,
    ) -> _p.TransitionSubmitOutcome:
        binding_key: _iso.BindingKey | None = None
        if self._binding_resolver is not None:
            record = self._ledger.get_responsibility(acquisition_id)
            binding_key = self._binding_resolver(record.identity.project_id) if record is not None else None
            if binding_key is None:
                return _p.TransitionRejectedImmediate(
                    op_id,
                    acquisition_id,
                    agent_reason(AgentReasonCode.LOCAL_COMMIT_STALE_COMPLETION),
                    "missing_binding",
                )
        op = LocalCommitOp.apply_transition(acquisition_id, expected_rev, transition, capabilities=capabilities)
        if self._commit_lane.submit(
            acquisition_id,
            expected_rev,
            op_id=op_id,
            owner_instance_id=self._owner_instance_id,
            executor_epoch=self._executor_epoch,
            registry_revision=self._registry_revision,
            binding_key=binding_key,
            op=op,
            request_id=request_id,
        ):
            self._inflight_ops.add((op_id, acquisition_id, expected_rev))
            return _p.TransitionSubmitted(op_id, acquisition_id, expected_rev, request_id)
        return _p.TransitionRejectedImmediate(
            op_id, acquisition_id, agent_reason(AgentReasonCode.LOCAL_COMMIT_LANE_STALLED), "commit_key_busy_or_stopped"
        )

    def _is_stale_completion(self, completion: LocalCommitCompletion) -> bool:
        if (
            completion.owner_instance_id != self._owner_instance_id
            or completion.executor_epoch != self._executor_epoch
            or completion.registry_revision != self._registry_revision
        ):
            return True
        if self._binding_resolver is not None or self._binding_enabled_resolver is not None:
            bk = completion.binding_key
            if bk is None:
                return True
            if self._binding_resolver is not None and self._binding_resolver(bk.project_id) != bk:
                return True
            if self._binding_enabled_resolver is not None and not self._binding_enabled_resolver(bk):
                return True
        return False

    def ingest_completion(self, completion: LocalCommitCompletion) -> bool:
        """Accept a reactor-drained ``APPLY_TRANSITION`` completion iff owned by this sink."""
        if (
            completion.kind is not LocalCommitKind.APPLY_TRANSITION
            or type(completion.commit_key) is not _k.AcquisitionId
            or completion.expected_rev is None
        ):
            return False
        op_key: _InflightOpKey = (completion.op_id, completion.commit_key, completion.expected_rev)
        if op_key not in self._inflight_ops:
            return False
        self._inflight_ops.discard(op_key)
        stale = self._is_stale_completion(completion)
        if stale:
            self.stale_completion_count += 1
            out: _m.TransitionOutcome | None = None
            rec: _m.LocalResponsibilityRecord | None = None
            reason: _k.ReasonRef | None = agent_reason(AgentReasonCode.LOCAL_COMMIT_STALE_COMPLETION)
        else:
            p = completion.payload
            out = p if isinstance(p, _OUTCOMES) else None
            rec = p.record if isinstance(p, _m.TransitionApplied) else None
            reason = completion.reason
        self._completed.append(
            _p.CompletedTransitionEvent(
                acquisition_id=completion.commit_key,
                expected_rev=completion.expected_rev,
                op_id=completion.op_id,
                request_id=completion.request_id,
                owner_instance_id=completion.owner_instance_id,
                outcome=out,
                record=rec,
                stale_completion=stale,
                reason=reason,
            )
        )
        return True

    def poll_completed_transitions(self) -> Sequence[_p.CompletedTransitionEvent]:
        """Return only completions routed via ``ingest_completion()`` (never drains the shared lane)."""
        events = tuple(self._completed)
        self._completed.clear()
        return events


class AgentDiagnosticSink(_p.DiagnosticSink):
    """Exact 3-method ``DiagnosticSink`` routing faults to ``FaultStore`` and quiescence signals."""

    def __init__(
        self,
        fault_store: FaultStore,
        *,
        on_quiescence: Callable[[_p.ExecutionQuiescenceSummary], None] | None = None,
        clock: Callable[[], str] | None = None,
    ) -> None:
        if not isinstance(fault_store, FaultStore):
            raise _k.ValidationError("invalid_fault_store", "fault_store must be FaultStore.")
        if (on_quiescence is not None and not callable(on_quiescence)) or (clock is not None and not callable(clock)):
            raise _k.ValidationError("invalid_sink_callback", "on_quiescence/clock must be callable or None.")
        self._fault_store = fault_store
        self._on_quiescence = on_quiescence
        self._clock = _default_utc_now if clock is None else clock
        self._revision_seq = 0
        self._tracked_episodes: dict[str, list[tuple[str, str, int]]] = {}
        self.last_quiescence: _p.ExecutionQuiescenceSummary | None = None

    def _next_revision(self) -> int:
        self._revision_seq += 1
        return self._revision_seq

    @staticmethod
    def _derive_subject_key(fault_code: str, details: Mapping[str, Any] | None) -> str:
        if details is None:
            return fault_code
        keys = ("attempt_id", "acquisition_id", "project_id", "subject_key")
        return next((v for k in keys if type(v := details.get(k)) is str and v), fault_code)

    def record_fault(self, fault_code: str, reason: _k.ReasonRef, *, details: Mapping[str, Any] | None = None) -> None:
        merged = dict(details) if details is not None else {}
        merged.setdefault("reason", {"namespace": reason.namespace, "code": reason.code})
        subject_key = self._derive_subject_key(fault_code, details)
        rec = self._fault_store.record(
            code=fault_code,
            subject_key=subject_key,
            source_revision=self._next_revision(),
            observed_at=self._clock(),
            details=merged,
        )
        if rec is not None:
            entries = self._tracked_episodes.setdefault(fault_code, [])
            entries[:] = [item for item in entries if item[1] != subject_key] + [
                (rec.episode_id, subject_key, rec.observation_rev)
            ]

    def resolve_fault(self, fault_code: str, *, detail: str = "") -> None:
        entries, resolved_at = self._tracked_episodes.pop(fault_code, ()), self._clock()
        reason = detail or "resolved_by_supervisor"
        for ep_id, subject_key, obs_rev in entries:
            self._fault_store.resolve(
                episode_id=ep_id,
                code=fault_code,
                subject_key=subject_key,
                expected_observation_rev=obs_rev,
                source_revision=self._next_revision(),
                resolved_at=resolved_at,
                resolution_reason=reason,
            )

    def report_authority_quiescent(self, summary: _p.ExecutionQuiescenceSummary) -> None:
        self.last_quiescence = summary
        if self._on_quiescence is not None:
            self._on_quiescence(summary)


__all__ = (
    "AgentDiagnosticSink",
    "AgentExecutionSyncSink",
    "AgentResponsibilitySink",
    "BindingContext",
    "build_pinned_cleanup_ack_payload",
    "extract_pinned_cleanup_ack_evidence",
    "to_wire_cleanup_ack_evidence",
)
