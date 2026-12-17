"""Terminal observation, proof verification, shared terminal publish, and local evidence convergence."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from ....config_types import RootConfig
from ....domain.attempt_invariants import (
    attempt_matches_identity,
    claim_matches_attempt_identity,
    is_terminal_task_attempt_pair,
    process_identity_fields_match,
)
from ....lifecycle import TerminalTransition, commit_terminal_transition_locked
from ....runtime.authority_lock import authority_locks
from ....runtime.authority_scan import EvidenceScan, is_path_present, validate_evidence_path
from ....runtime.local_exit_reconciliation import LocalExitReconciler
from ....runtime.paths import attempt_path, local_paths
from ....runtime.process_evidence import inspect_local_group_identity, inspect_wrapper_identity
from ....runtime.records import AttemptRecord, TaskRecord, utc_now
from ....runtime.resources.reservations import ReservationIdentity
from ....runtime.responsibility_cleanup import evidence_write_guard
from ....runtime.store import atomic_replace, read_json_limited
from ....runtime.tasks import load_task
from ....runtime.terminal_evidence import load_settled_terminal_attempt
from ....runtime.termination import decision_path, termination_decision_digest
from ...context import ProjectBinding
from ..handlers.authority_terminal import observe_project_io_terminal_state as observe_project_io_terminal_state
from ..handlers.authority_terminal import (
    publish_project_io_terminal_transition as publish_project_io_terminal_transition,
)
from ..protocol import authority_terminal_transition_digest
from .evidence import SOURCE_ERRORS, ProcessRecord, canonical_record, is_valid_utc_timestamp, read_process_record
from .process_watch import PROCESS_IDENTITY_FIELDS
from .proofs import TerminalObservationProof as TerminalObservationProof
from .proofs import TerminalProof as TerminalProof
from .proofs import TerminalPublicationProof as TerminalPublicationProof
from .proofs import TerminationConvergence as TerminationConvergence
from .proofs import TerminationConvergenceEvidence as TerminationConvergenceEvidence
from .proofs import TerminationConvergenceState as TerminationConvergenceState
from .proofs import TerminationObservationProof as TerminationObservationProof
from .proofs import build_terminal_observation_proof as build_terminal_observation_proof
from .proofs import build_terminal_publication_proof as build_terminal_publication_proof
from .proofs import build_terminal_transition as build_terminal_transition
from .proofs import build_termination_observation_proof as build_termination_observation_proof
from .proofs import classify_termination_convergence as classify_termination_convergence
from .proofs import has_exact_terminal_revisions as has_exact_terminal_revisions
from .proofs import matches_terminal_lifecycle_event as matches_terminal_lifecycle_event
from .proofs import matches_terminal_observation_identity as matches_terminal_observation_identity
from .proofs import terminal_proof_matches_candidate as terminal_proof_matches_candidate
from .proofs import terminal_transition_target as terminal_transition_target

_TERMINATION_TRIGGERS = frozenset({"cancellation_requested"})
_TERMINATION_SOURCE_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError)


@dataclass(frozen=True, slots=True)
class _TerminalExitObservation:
    """One validated immutable exit observation."""

    record: dict[str, Any]
    identity: str
    exit_code: int


@dataclass(slots=True)
class _TerminalCandidate:
    """Cached exact local evidence retained across asynchronous Project I/O turns."""

    binding: ProjectBinding
    binding_signature: tuple[str, ...]
    process_path: Path
    observation_path: Path
    parameters: dict[str, Any]
    exit_code: int
    process_identity: str
    observation_identity: str
    pending_transition: dict[str, Any] | None = None
    post_update_process: dict[str, Any] | None = None
    post_update_process_identity: str | None = None


@dataclass(slots=True)
class _TerminalBindingState:
    """One bounded process scan paired with its local capacity reconciler."""

    process_scan: EvidenceScan
    reconciler: LocalExitReconciler
    process_scan_complete: bool = False

    def close(self) -> None:
        self.process_scan.close()
        self.reconciler.close()


@dataclass(slots=True)
class _TerminationBindingState:
    """Persistent bounded process discovery for live termination candidates."""

    process_scan: EvidenceScan
    reconciler: LocalExitReconciler
    process_scan_complete: bool = False

    def close(self) -> None:
        self.process_scan.close()
        self.reconciler.close()


@dataclass(slots=True)
class _TerminationCandidate:
    """One exact local process retained across bounded termination turns."""

    binding: ProjectBinding
    binding_signature: tuple[str, ...]
    process_path: Path
    parameters: dict[str, Any]
    process_identity: str
    trigger: str | None = None
    decision_id: str | None = None
    source_revisions: dict[str, Any] | None = None
    decision: dict[str, Any] | None = None
    pending_commit: dict[str, Any] | None = None
    commit_evidence: dict[str, Any] | None = None
    pending_publication: dict[str, Any] | None = None
    sigterm_deadline: float | None = None
    post_update_process: dict[str, Any] | None = None
    post_update_process_identity: str | None = None
    convergence: TerminationConvergence | None = None
    is_retained_replay: bool = False


def _read_terminal_exit_observation(
    path: Path,
    project_root: Path,
    task_id: str,
    attempt_id: str,
) -> _TerminalExitObservation | None:
    """Read one exact immutable exit observation paired with a local manifest."""
    if not validate_evidence_path(path, project_root):
        return None
    envelope = read_json_limited(path, max_bytes=65_536, record_type="exit_observation")
    if set(envelope) != {"exit_observation"}:
        return None
    record = envelope.get("exit_observation")
    if (
        not isinstance(record, dict)
        or type(record.get("protocol_version")) is not int
        or record.get("protocol_version") != 1
        or record.get("attempt_id") != attempt_id
        or path.stem != attempt_id
        or record.get("task_id") not in {None, task_id}
        or type(record.get("observed_exit_code")) is not int
        or not is_valid_utc_timestamp(record.get("observed_at"))
    ):
        return None
    return _TerminalExitObservation(
        record=record,
        identity=canonical_record(record),
        exit_code=record["observed_exit_code"],
    )


def _termination_exit_observation_state(
    path: Path,
    project_root: Path,
    task_id: str,
    attempt_id: str,
    manifest_exit_code: object,
    *,
    manifest_complete: bool,
) -> str:
    """Return a bounded observation state without treating malformed reads as absence."""
    if not validate_evidence_path(path, project_root):
        return "absent"
    try:
        envelope = read_json_limited(path, max_bytes=65_536, record_type="exit_observation")
    except FileNotFoundError:
        return "absent"
    except OSError:
        raise
    except (TypeError, ValueError):
        return "invalid"
    if set(envelope) != {"exit_observation"}:
        return "invalid"
    record = envelope.get("exit_observation")
    if (
        not isinstance(record, Mapping)
        or type(record.get("protocol_version")) is not int
        or record.get("protocol_version") != 1
        or record.get("attempt_id") != attempt_id
        or path.stem != attempt_id
        or record.get("task_id") not in {None, task_id}
        or type(record.get("observed_exit_code")) is not int
        or not is_valid_utc_timestamp(record.get("observed_at"))
    ):
        return "invalid"
    if manifest_exit_code is None and not manifest_complete:
        return "available"
    if type(manifest_exit_code) is not int or record.get("observed_exit_code") != manifest_exit_code:
        return "mismatch"
    return "matching"


def _termination_reservation_state(
    runtime_root: Path,
    binding: ProjectBinding,
    process: ProcessRecord,
) -> str:
    """Read one exact GPU/CPU reservation identity across all state lanes."""
    reservation_id = process.parameters.get("reservation_id")
    if reservation_id is None:
        return "unassigned"
    if not isinstance(reservation_id, str):
        return "conflict"
    capacity_paths = local_paths(runtime_root)
    matches: list[tuple[str, ReservationIdentity]] = []
    for expected_state, name in (
        ("active", "active"),
        ("provisional", "provisional"),
        ("released", "released"),
        ("active", "cpu_active"),
        ("provisional", "cpu_provisional"),
        ("released", "cpu_released"),
    ):
        path = capacity_paths[name] / f"{reservation_id}.json"
        try:
            envelope = read_json_limited(path, max_bytes=65_536, record_type="reservation")
        except FileNotFoundError:
            continue
        except OSError:
            raise
        except (TypeError, ValueError):
            return "conflict"
        record = envelope.get("reservation") if isinstance(envelope, Mapping) else None
        if not isinstance(record, dict) or record.get("state") != expected_state:
            return "conflict"
        try:
            identity = ReservationIdentity.from_record(record)
        except (TypeError, ValueError):
            return "conflict"
        if (
            identity.reservation_id != reservation_id
            or identity.project_id not in {None, binding.project_id}
            or identity.task_id != process.parameters["task_id"]
            or identity.attempt_id != process.parameters["attempt_id"]
            or identity.fencing_token != process.parameters["fencing_token"]
        ):
            return "conflict"
        matches.append((expected_state, identity))
    if not matches:
        return "conflict"
    states = {state for state, _identity in matches}
    if (
        states in ({"active", "released"}, {"provisional", "released"})
        and len(matches) == 2
        and matches[0][1] == matches[1][1]
    ):
        return "release_pair"
    if len(matches) == 1:
        return matches[0][0]
    return "conflict"


def _record_terminal_observation_problem(
    state: _TerminalBindingState,
    process: ProcessRecord,
    observation_path: Path,
) -> None:
    """Preserve legacy local diagnostics when strict terminal evidence is unusable."""
    parameters = process.parameters
    try:
        present = is_path_present(observation_path)
    except OSError:
        state.reconciler.record_diagnostic(process.record, "exit_observation_unreadable")
        return
    if present:
        valid, _exit_code = state.reconciler.read_exit_observation(
            observation_path,
            parameters["task_id"],
            parameters["attempt_id"],
            process.record,
        )
        if valid:
            # The local reconciler accepts the older minimum envelope. The
            # isolated protocol also requires immutable time and exact shape.
            state.reconciler.record_diagnostic(process.record, "exit_observation_unreadable")
        return
    try:
        wrapper = inspect_wrapper_identity(process.record)
        group = inspect_local_group_identity(process.record)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return
    wrapper_was_registered = (
        process.record.get("wrapper_pid") is not None or process.record.get("wrapper_start_time_ticks") is not None
    )
    if group.state == "absent" and (not wrapper_was_registered or wrapper.state == "absent"):
        state.reconciler.record_diagnostic(process.record, "exit_observation_missing")


def _read_termination_process_record(
    path: Path,
    project_root: Path,
    binding: ProjectBinding,
) -> ProcessRecord | None:
    """Read a live manifest that has not acquired a natural exit observation."""
    process = read_process_record(path, project_root, binding)
    if process is None or process.record.get("observed_state") != "running":
        return None
    observation_path = project_root / "process-observations" / f"{process.parameters['attempt_id']}.json"
    try:
        if is_path_present(observation_path):
            return None
        wrapper = inspect_wrapper_identity(process.record)
        group = inspect_local_group_identity(process.record)
    except _TERMINATION_SOURCE_ERRORS:
        return None
    if wrapper.state != "alive" and group.state != "alive":
        return None
    return process


def _termination_trigger(evidence: Mapping[str, Any]) -> str | None:
    """Choose the only local trigger allowed by an exact current observation."""
    if evidence.get("cancel_requested") is True:
        return "cancellation_requested"
    return None


def _termination_decision_id(
    candidate: _TerminationCandidate,
    trigger: str,
) -> str:
    """Build a bounded replay-stable decision identifier from exact identity."""
    canonical = json.dumps(
        {
            "project_id": candidate.binding.project_id,
            "canonical_shared_root": str(candidate.binding.shared_root),
            "machine_name": candidate.binding.machine_name,
            "registration_generation": candidate.binding.registration_generation,
            "runtime_instance_id": candidate.binding.runtime_instance_id,
            "runtime_root": candidate.binding.runtime_root,
            "task_id": candidate.parameters["task_id"],
            "attempt_id": candidate.parameters["attempt_id"],
            "attempt_number": candidate.parameters["attempt_number"],
            "fencing_token": candidate.parameters["fencing_token"],
            "reservation_id": candidate.parameters["reservation_id"],
            "process_identity": candidate.parameters["process_identity"],
            "trigger": trigger,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return f"termination-{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:48]}"


def _read_termination_decision(
    cfg: RootConfig,
    attempt_id: str,
    decision_id: str,
) -> dict[str, Any] | None:
    """Read one exact local termination decision envelope."""
    path = decision_path(cfg, attempt_id, decision_id)
    try:
        envelope = read_json_limited(path, max_bytes=65_536, record_type="termination_decision")
    except _TERMINATION_SOURCE_ERRORS:
        return None
    if set(envelope) != {"termination_decision"} or not isinstance(envelope["termination_decision"], dict):
        return None
    return envelope["termination_decision"]


def _termination_decision_matches_candidate(
    decision: Mapping[str, Any] | None,
    candidate: _TerminationCandidate,
    *,
    trigger: str | None = None,
) -> bool:
    """Validate a local decision without accepting a changed process identity."""
    if not isinstance(decision, Mapping):
        return False
    expected_trigger = trigger or candidate.trigger
    if expected_trigger not in _TERMINATION_TRIGGERS:
        return False
    parameters = candidate.parameters
    process_identity = parameters.get("process_identity")
    if not isinstance(process_identity, Mapping):
        return False
    if not all(decision.get(field) == parameters.get(field) for field in ("task_id", "attempt_id")):
        return False
    if (
        decision.get("decision_id") != candidate.decision_id
        or decision.get("authority_outcome") != expected_trigger
        or decision.get("reason") != expected_trigger
        or decision.get("process_group_id") != process_identity.get("process_group_id")
        or decision.get("process_group_start_time_ticks") != process_identity.get("process_group_start_time_ticks")
        or decision.get("state")
        not in {"pending", "signal_committed", "sigterm_sent", "sigkill_sent", "confirmed", "superseded"}
        or decision.get("shared_commitment") not in {"pending", "committed", "unavailable"}
        or type(decision.get("decision_token")) is not int
        or decision["decision_token"] != parameters["fencing_token"]
    ):
        return False
    attempts = decision.get("signal_attempts")
    return isinstance(attempts, list) and all(isinstance(item, Mapping) for item in attempts)


def _termination_commit_parameters(candidate: _TerminationCandidate) -> dict[str, Any] | None:
    """Return the exact controller contract for a durable local decision."""
    decision = candidate.decision
    revisions = candidate.source_revisions
    if (
        not isinstance(decision, Mapping)
        or not _termination_decision_matches_candidate(decision, candidate)
        or not has_exact_terminal_revisions(revisions)
    ):
        return None
    return {
        "task_id": candidate.parameters["task_id"],
        "attempt_id": candidate.parameters["attempt_id"],
        "attempt_number": candidate.parameters["attempt_number"],
        "fencing_token": candidate.parameters["fencing_token"],
        "reservation_id": candidate.parameters["reservation_id"],
        "process_identity": candidate.parameters["process_identity"],
        "decision_id": candidate.decision_id,
        "decision_token": decision["decision_token"],
        "authority_outcome": candidate.trigger,
        "reason": candidate.trigger,
        "source_revisions": dict(revisions),
    }


def _termination_commit_proof(
    evidence: Mapping[str, Any] | None,
    candidate: _TerminationCandidate,
) -> bool:
    """Accept only the exact shared commitment for this local decision."""
    parameters = _termination_commit_parameters(candidate)
    if (
        parameters is None
        or not isinstance(evidence, Mapping)
        or evidence.get("outcome") not in {"committed", "already_committed"}
        or evidence.get("shared_commitment") != "committed"
        or evidence.get("authority_granted") is not False
        or evidence.get("local_effects") not in ([], ())
    ):
        return False
    identity_fields = (
        "task_id",
        "attempt_id",
        "attempt_number",
        "fencing_token",
        "reservation_id",
        "process_identity",
        "decision_id",
        "decision_token",
        "authority_outcome",
        "source_revisions",
    )
    return (
        evidence.get("machine_name") == candidate.binding.machine_name
        and evidence.get("reason") is None
        and evidence.get("decision_reason") == parameters["reason"]
        and all(evidence.get(field) == parameters[field] for field in identity_fields)
        and has_exact_terminal_revisions(evidence.get("committed_revisions"))
    )


def _termination_observation_is_current(
    evidence: Mapping[str, Any] | None,
    candidate: _TerminationCandidate,
) -> bool:
    """Validate the typed active observation used to authorize cancellation."""
    if not isinstance(evidence, Mapping):
        return False
    parameters = candidate.parameters
    return (
        evidence.get("outcome") == "current"
        and evidence.get("task_phase") == "running"
        and evidence.get("attempt_phase") == "running"
        and evidence.get("execution_machine_name") == candidate.binding.machine_name
        and evidence.get("reservation_machine_name") == candidate.binding.machine_name
        and evidence.get("termination_result") in {None, "termination_requested"}
        and _terminal_observation_matches_candidate(evidence, candidate)
        and all(evidence.get(field) == parameters[field] for field in ("task_id", "attempt_id", "mode"))
    )


def _termination_observation_has_shared_marker(
    evidence: Mapping[str, Any] | None,
    candidate: _TerminationCandidate,
) -> bool:
    """Validate a fresh exact observation after the shared termination commit."""
    if (
        not isinstance(evidence, Mapping)
        or candidate.decision is None
        or candidate.decision.get("shared_commitment") != "committed"
    ):
        return False
    if _termination_observation_is_current(evidence, candidate):
        return evidence.get("cancel_requested") is True
    return (
        evidence.get("outcome") == "historical_current"
        and evidence.get("attempt_phase") in {"starting", "running"}
        and evidence.get("execution_machine_name") == candidate.binding.machine_name
        and evidence.get("reservation_machine_name") == candidate.binding.machine_name
        and evidence.get("termination_result") in {None, "termination_requested"}
        and _terminal_observation_matches_candidate(evidence, candidate)
        and all(evidence.get(field) == candidate.parameters[field] for field in ("task_id", "attempt_id", "mode"))
    )


def _termination_terminal_target(
    candidate: _TerminationCandidate,
) -> tuple[str, str, str | None]:
    """Classify a committed termination after exact process absence."""
    attempts = None if candidate.decision is None else candidate.decision.get("signal_attempts")
    if isinstance(attempts, list) and attempts:
        return "cancelled", "terminated_by_agent", "terminated"
    return "cancelled", "termination_process_already_exited", "already_exited"


def _build_termination_transition(
    candidate: _TerminationCandidate,
    evidence: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Build the exact cancelled terminal publication request."""
    if not _termination_observation_has_shared_marker(evidence, candidate):
        return None
    source_revisions = evidence.get("source_revisions")
    if not has_exact_terminal_revisions(source_revisions):
        return None
    parameters = candidate.parameters
    phase, reason, termination_result = _termination_terminal_target(candidate)
    digest = authority_terminal_transition_digest(
        mode="active",
        task_id=parameters["task_id"],
        attempt_id=parameters["attempt_id"],
        attempt_number=parameters["attempt_number"],
        fencing_token=parameters["fencing_token"],
        machine_name=candidate.binding.machine_name,
        reservation_id=parameters["reservation_id"],
        process_identity=parameters["process_identity"],
        phase=phase,
        reason=reason,
        exit_code=None,
        termination_result=termination_result,
    )
    return {
        "task_id": parameters["task_id"],
        "attempt_id": parameters["attempt_id"],
        "attempt_number": parameters["attempt_number"],
        "fencing_token": parameters["fencing_token"],
        "reservation_id": parameters["reservation_id"],
        "process_identity": parameters["process_identity"],
        "mode": "active",
        "phase": phase,
        "reason": reason,
        "exit_code": None,
        "termination_result": termination_result,
        "source_revisions": dict(source_revisions),
        "transition_digest": digest,
    }


def _termination_publication_proof(
    evidence: Mapping[str, Any] | None,
    candidate: _TerminationCandidate,
    transition: Mapping[str, Any] | None,
) -> bool:
    """Accept only a committed cancelled terminal transition for this process."""
    if (
        not isinstance(evidence, Mapping)
        or not isinstance(transition, Mapping)
        or evidence.get("outcome")
        not in {"committed", "already_committed", "historical_committed", "historical_already_committed"}
        or evidence.get("machine_name") != candidate.binding.machine_name
        or evidence.get("reservation_machine_name") not in {None, candidate.binding.machine_name}
        or evidence.get("authority_granted") is not False
        or evidence.get("local_effects") not in ([], ())
    ):
        return False
    parameters = candidate.parameters
    identity_fields = (
        "task_id",
        "attempt_id",
        "attempt_number",
        "fencing_token",
        "reservation_id",
        "process_identity",
        "mode",
    )
    if not all(evidence.get(field) == parameters.get(field) == transition.get(field) for field in identity_fields):
        return False
    phase, reason, termination_result = _termination_terminal_target(candidate)
    expected = {
        "phase": phase,
        "transition_reason": reason,
        "exit_code": None,
        "termination_result": termination_result,
    }
    if not all(
        evidence.get(field) == value and transition.get(field if field != "transition_reason" else "reason") == value
        for field, value in expected.items()
    ):
        return False
    source_revisions = transition.get("source_revisions")
    if (
        evidence.get("source_revisions") != source_revisions
        or not has_exact_terminal_revisions(source_revisions)
        or evidence.get("transition_digest") != transition.get("transition_digest")
    ):
        return False
    digest = authority_terminal_transition_digest(
        mode="active",
        task_id=parameters["task_id"],
        attempt_id=parameters["attempt_id"],
        attempt_number=parameters["attempt_number"],
        fencing_token=parameters["fencing_token"],
        machine_name=candidate.binding.machine_name,
        reservation_id=parameters["reservation_id"],
        process_identity=parameters["process_identity"],
        phase=phase,
        reason=reason,
        exit_code=None,
        termination_result=termination_result,
    )
    if transition.get("transition_digest") != digest:
        return False
    if evidence.get("outcome") in {"historical_committed", "historical_already_committed"}:
        return evidence.get("lifecycle_event") is None and has_exact_terminal_revisions(
            evidence.get("committed_revisions")
        )
    return matches_terminal_lifecycle_event(
        evidence.get("lifecycle_event"),
        evidence.get("committed_revisions"),
        parameters,
        phase=phase,
        reason=reason,
        exit_code=None,
    )


def _termination_terminal_observation_proof(
    evidence: Mapping[str, Any] | None,
    candidate: _TerminationCandidate,
) -> bool:
    """Accept an exact already-terminal observation as publication replay proof."""
    phase, reason, termination_result = _termination_terminal_target(candidate)
    if (
        not isinstance(evidence, Mapping)
        or evidence.get("outcome") not in {"already_terminal", "settled_terminal"}
        or evidence.get("attempt_phase") != phase
        or (evidence.get("outcome") == "already_terminal" and evidence.get("task_phase") != phase)
        or (evidence.get("outcome") == "settled_terminal" and evidence.get("task_phase") is None)
        or evidence.get("execution_machine_name") != candidate.binding.machine_name
        or evidence.get("reservation_machine_name") != candidate.binding.machine_name
        or evidence.get("attempt_result_reason") != reason
        or evidence.get("attempt_exit_code") is not None
        or evidence.get("termination_result") != termination_result
    ):
        return False
    return _terminal_observation_matches_candidate(evidence, candidate)


def _terminal_observation_matches_candidate(
    evidence: Mapping[str, Any],
    candidate: _TerminalCandidate | _TerminationCandidate,
) -> bool:
    return matches_terminal_observation_identity(
        evidence,
        candidate.parameters,
        candidate.binding.machine_name,
    )


def _terminal_transition_target(
    candidate: _TerminalCandidate,
    cancel_requested: bool,
) -> tuple[str, str, str | None] | None:
    """Return the exact terminal result allowed by this supervision mode."""
    return terminal_transition_target(
        mode=candidate.parameters.get("mode"),
        exit_code=candidate.exit_code,
        cancel_requested=cancel_requested,
    )


def _build_terminal_transition(
    candidate: _TerminalCandidate,
    evidence: Mapping[str, Any],
) -> dict[str, Any] | None:
    mode = candidate.parameters.get("mode")
    task_phase = evidence.get("task_phase")
    attempt_phase = evidence.get("attempt_phase")
    if mode == "active":
        source_phases_match = (task_phase == "running" and attempt_phase == "running") or (
            evidence.get("outcome") == "historical_current" and attempt_phase in {"starting", "running"}
        )
    elif mode == "detached_orphan":
        # A retained local process identity is eligible for detached completion
        # only while the shared Attempt still records the expired claim as an
        # orphan. A recovered running Attempt has a rotated fencing identity.
        source_phases_match = task_phase == "blocked" and attempt_phase == "orphaned"
    else:
        return None
    if (
        evidence.get("outcome") not in {"current", "historical_current"}
        or not _terminal_observation_matches_candidate(evidence, candidate)
        or not source_phases_match
        or evidence.get("termination_result") is not None
        or evidence.get("execution_machine_name") != candidate.binding.machine_name
        or evidence.get("reservation_machine_name") != candidate.binding.machine_name
    ):
        return None
    return build_terminal_transition(
        parameters=candidate.parameters,
        machine_name=candidate.binding.machine_name,
        exit_code=candidate.exit_code,
        source_revisions=evidence["source_revisions"],
        cancel_requested=evidence["cancel_requested"],
    )


def _read_terminal_candidate(
    process_path: Path,
    paths: Mapping[str, Path],
    binding: ProjectBinding,
    signature: tuple[str, ...],
    state: _TerminalBindingState,
    mode: str,
) -> _TerminalCandidate | None:
    try:
        process = read_process_record(process_path, paths["root"], binding)
        if process is None:
            return None
        attempt_id = process.parameters["attempt_id"]
        observation_path = paths["observations"] / f"{attempt_id}.json"
        observation = _read_terminal_exit_observation(
            observation_path, paths["root"], process.parameters["task_id"], attempt_id
        )
        if observation is None:
            _record_terminal_observation_problem(state, process, observation_path)
            return None
    except SOURCE_ERRORS:
        return None
    return _TerminalCandidate(
        binding=binding,
        binding_signature=signature,
        process_path=process_path,
        observation_path=observation_path,
        parameters={**process.parameters, "mode": mode},
        exit_code=observation.exit_code,
        process_identity=process.identity,
        observation_identity=observation.identity,
    )


def _recover_terminal_transition(
    request: object,
    candidate: _TerminalCandidate,
    registry_revision: int,
) -> dict[str, Any] | None:
    """Recover one exact persisted publication after coordinator restart."""
    binding = candidate.binding
    if (
        getattr(request, "operation_kind", None) != "authority_terminal_publish"
        or getattr(request, "project_id", None) != binding.project_id
        or getattr(request, "canonical_shared_root", None) != str(binding.shared_root)
        or getattr(request, "registration_generation", None) != binding.registration_generation
        or getattr(request, "registry_revision", None) != registry_revision
    ):
        return None
    request_parameters = getattr(request, "parameters", None)
    source_revisions = getattr(request, "source_revisions", None)
    if not isinstance(request_parameters, Mapping) or not has_exact_terminal_revisions(source_revisions):
        return None
    parameters = candidate.parameters
    if request_parameters.get("machine_name") != binding.machine_name or not all(
        request_parameters.get(field) == parameters[field]
        for field in (
            "task_id",
            "attempt_id",
            "attempt_number",
            "fencing_token",
            "reservation_id",
            "process_identity",
            "mode",
        )
    ):
        return None
    termination_result = request_parameters.get("termination_result")
    if termination_result not in {None, "already_exited"}:
        return None
    target = _terminal_transition_target(candidate, termination_result == "already_exited")
    if target is None:
        return None
    phase, reason, expected_termination = target
    if (
        request_parameters.get("phase") != phase
        or request_parameters.get("reason") != reason
        or request_parameters.get("exit_code") != candidate.exit_code
        or termination_result != expected_termination
    ):
        return None
    digest = authority_terminal_transition_digest(
        mode=parameters["mode"],
        task_id=parameters["task_id"],
        attempt_id=parameters["attempt_id"],
        attempt_number=parameters["attempt_number"],
        fencing_token=parameters["fencing_token"],
        machine_name=binding.machine_name,
        reservation_id=parameters["reservation_id"],
        process_identity=parameters["process_identity"],
        phase=phase,
        reason=reason,
        exit_code=candidate.exit_code,
        termination_result=termination_result,
    )
    if request_parameters.get("transition_digest") != digest:
        return None
    return {
        **parameters,
        "phase": phase,
        "reason": reason,
        "exit_code": candidate.exit_code,
        "termination_result": termination_result,
        "source_revisions": dict(source_revisions),
        "transition_digest": digest,
    }


def _is_terminal_observation_proof(
    evidence: Mapping[str, Any] | None,
    candidate: _TerminalCandidate,
) -> TerminalObservationProof | None:
    return build_terminal_observation_proof(
        evidence=evidence,
        parameters=candidate.parameters,
        machine_name=candidate.binding.machine_name,
        exit_code=candidate.exit_code,
    )


def _is_terminal_publication_proof(
    evidence: Mapping[str, Any] | None,
    candidate: _TerminalCandidate,
    transition: Mapping[str, Any] | None,
) -> TerminalPublicationProof | None:
    return build_terminal_publication_proof(
        evidence=evidence,
        parameters=candidate.parameters,
        machine_name=candidate.binding.machine_name,
        exit_code=candidate.exit_code,
        transition=transition,
    )


def _is_active_task_or_claim_stale(evidence: Mapping[str, Any] | None) -> bool:
    if not isinstance(evidence, Mapping) or evidence.get("outcome") != "stale":
        return False
    reason = evidence.get("reason")
    if reason in {"task_identity_mismatch", "claim_not_current"}:
        return True
    return reason == "task_phase_mismatch" and evidence.get("task_phase") in {None, "blocked"}


def _is_active_terminal_observation_fallback(
    evidence: Mapping[str, Any] | None,
    candidate: _TerminalCandidate,
) -> bool:
    return (
        candidate.parameters.get("mode") == "active"
        and _is_active_task_or_claim_stale(evidence)
        and isinstance(evidence, Mapping)
        and _terminal_observation_matches_candidate(evidence, candidate)
    )


def _is_active_terminal_publication_fallback(
    evidence: Mapping[str, Any] | None,
    candidate: _TerminalCandidate,
    transition: Mapping[str, Any] | None,
) -> bool:
    if (
        candidate.parameters.get("mode") != "active"
        or not _is_active_task_or_claim_stale(evidence)
        or not isinstance(evidence, Mapping)
        or not isinstance(transition, Mapping)
        or evidence.get("authority_granted") is not False
        or evidence.get("local_effects") not in ([], ())
    ):
        return False
    parameters = candidate.parameters
    if not all(
        evidence.get(field) == parameters[field] and transition.get(field) == parameters[field]
        for field in (
            "task_id",
            "attempt_id",
            "attempt_number",
            "fencing_token",
            "reservation_id",
            "process_identity",
            "mode",
        )
    ):
        return False
    termination_result = transition.get("termination_result")
    if termination_result not in {None, "already_exited"}:
        return False
    target = _terminal_transition_target(candidate, termination_result == "already_exited")
    if target is None:
        return False
    phase, reason, expected_termination = target
    if (
        transition.get("phase") != phase
        or transition.get("reason") != reason
        or transition.get("exit_code") != candidate.exit_code
        or termination_result != expected_termination
        or evidence.get("phase") != phase
        or evidence.get("transition_reason") != reason
        or evidence.get("exit_code") != candidate.exit_code
        or evidence.get("termination_result") != termination_result
        or evidence.get("source_revisions") != transition.get("source_revisions")
        or not has_exact_terminal_revisions(evidence.get("source_revisions"))
    ):
        return False
    digest = authority_terminal_transition_digest(
        mode="active",
        task_id=parameters["task_id"],
        attempt_id=parameters["attempt_id"],
        attempt_number=parameters["attempt_number"],
        fencing_token=parameters["fencing_token"],
        machine_name=candidate.binding.machine_name,
        reservation_id=parameters["reservation_id"],
        process_identity=parameters["process_identity"],
        phase=phase,
        reason=reason,
        exit_code=candidate.exit_code,
        termination_result=termination_result,
    )
    return (
        transition.get("transition_digest") == digest
        and evidence.get("transition_digest") == digest
        and evidence.get("reservation_machine_name") == candidate.binding.machine_name
        and evidence.get("reservation_id") == parameters["reservation_id"]
    )


def _apply_terminal_local_effects(
    candidate: _TerminalCandidate,
    proof: TerminalObservationProof | TerminalPublicationProof | TerminationObservationProof,
    paths: Mapping[str, Path],
    reconciler: LocalExitReconciler,
) -> str:
    """Apply replay-safe local completion only after exact shared terminal proof."""
    if not terminal_proof_matches_candidate(
        proof,
        parameters=candidate.parameters,
        machine_name=candidate.binding.machine_name,
        exit_code=candidate.exit_code,
    ):
        return "invalid"
    attempt_id = candidate.parameters["attempt_id"]
    acquired_guard = False
    exact_evidence = False
    with evidence_write_guard(paths["root"], attempt_id) as acquired:
        if not acquired:
            return "deferred"
        acquired_guard = True
        process = read_process_record(candidate.process_path, paths["root"], candidate.binding)
        observation = _read_terminal_exit_observation(
            candidate.observation_path,
            paths["root"],
            candidate.parameters["task_id"],
            attempt_id,
        )
        if (
            process is None
            or observation is None
            or process.parameters != {key: value for key, value in candidate.parameters.items() if key != "mode"}
            or process.identity not in {candidate.process_identity, candidate.post_update_process_identity}
            or observation.identity != candidate.observation_identity
            or observation.exit_code != candidate.exit_code
        ):
            return "invalid"
        exact_evidence = True
        if type(proof) is TerminationObservationProof:
            decision_file = paths["termination_decisions"] / attempt_id / f"{proof.decision_id}.json"
            if not validate_evidence_path(decision_file, paths["root"]):
                return "invalid"
            envelope = read_json_limited(decision_file, max_bytes=65_536, record_type="termination_decision")
            decision = envelope.get("termination_decision")
            if (
                set(envelope) != {"termination_decision"}
                or not isinstance(decision, Mapping)
                or termination_decision_digest(decision) != proof.decision_digest
            ):
                return "invalid"
        if candidate.post_update_process_identity == process.identity:
            pass
        elif (
            process.record.get("observed_state") == "exited"
            and process.record.get("observed_exit_code") == candidate.exit_code
            and is_valid_utc_timestamp(process.record.get("observed_exited_at"))
        ):
            candidate.post_update_process = dict(process.record)
            candidate.post_update_process_identity = process.identity
        else:
            if candidate.post_update_process is None:
                updated = dict(process.record)
                updated.update(
                    {
                        "observed_state": "exited",
                        "observed_exit_code": candidate.exit_code,
                        "observed_exited_at": utc_now(),
                    }
                )
                candidate.post_update_process = updated
                candidate.post_update_process_identity = canonical_record(updated)
            try:
                atomic_replace(candidate.process_path, {"process": candidate.post_update_process})
            except SOURCE_ERRORS:
                # Preserve the exact desired record so an ambiguous local replace
                # can be replayed without changing its timestamp or other fields.
                return "deferred"

    if acquired_guard and exact_evidence:
        reconciler.reconcile_observation(candidate.observation_path, bounded=True)
    return "applied"
