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
from ....runtime.supersession import has_supersession_annotation, resolve_supersession_receipt
from ....runtime.tasks import load_task
from ....runtime.terminal_evidence import load_settled_terminal_attempt
from ....runtime.termination import decision_path, termination_decision_digest
from ...context import ProjectBinding
from ..protocol import authority_terminal_transition_digest
from .evidence import SOURCE_ERRORS, ProcessRecord, canonical_record, is_valid_utc_timestamp, read_process_record
from .process_watch import PROCESS_IDENTITY_FIELDS

TerminationConvergenceState = Literal["converged", "repairable", "invalid"]

_TERMINAL_IDENTITY_FIELDS = (
    "task_id",
    "attempt_id",
    "attempt_number",
    "fencing_token",
    "reservation_id",
    "process_identity",
    "mode",
)
_TERMINAL_OBSERVATION_OUTCOMES = frozenset({"already_terminal", "settled_terminal"})
_TERMINAL_PUBLICATION_OUTCOMES = frozenset(
    {"committed", "already_committed", "historical_committed", "historical_already_committed"}
)

_NON_CONFIRMED_STATES = frozenset({"pending", "signal_committed", "sigterm_sent", "sigkill_sent"})
_OBSERVATION_STATES = frozenset({"absent", "available", "matching", "mismatch", "invalid"})
_RESERVATION_STATES = frozenset({"unassigned", "released", "active", "provisional", "release_pair", "conflict"})
_TERMINATION_TRIGGERS = frozenset({"cancellation_requested"})
_TERMINATION_SOURCE_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError)


@dataclass(frozen=True, slots=True)
class TerminationConvergenceEvidence:
    """Bounded raw evidence used to classify one exact termination Attempt."""

    decision_matches: bool
    decision_state: object
    shared_commitment: object
    confirmation: object
    manifest_state: object
    manifest_exit_code: object
    manifest_exited_at_valid: bool
    process_absent: bool
    registration_matches: bool
    exit_observation_state: object
    reservation_state: object


@dataclass(frozen=True, slots=True)
class TerminationConvergence:
    """Immutable result of one complete termination evidence classification."""

    state: TerminationConvergenceState
    reason: str
    manifest_exit_code: int | None
    process_absent: bool
    reservation_settled: bool


def _invalid_convergence(
    reason: str, *, manifest_exit_code: int | None = None, process_absent: bool = False
) -> TerminationConvergence:
    return TerminationConvergence(
        "invalid", reason, manifest_exit_code, process_absent=process_absent, reservation_settled=False
    )


def _valid_exit_code(value: object) -> tuple[bool, int | None]:
    if value is None:
        return True, None
    if type(value) is int:
        return True, value
    return False, None


def classify_termination_convergence(evidence: TerminationConvergenceEvidence) -> TerminationConvergence:
    """Classify complete, successfully-read termination evidence deterministically."""
    if not isinstance(evidence, TerminationConvergenceEvidence):
        return _invalid_convergence("termination_decision_invalid")
    if type(evidence.decision_matches) is not bool or not evidence.decision_matches:
        return _invalid_convergence("termination_decision_invalid")

    decision_state = evidence.decision_state
    if decision_state in _NON_CONFIRMED_STATES:
        return TerminationConvergence(
            "repairable",
            "termination_decision_progress_pending",
            None,
            process_absent=bool(evidence.process_absent) if type(evidence.process_absent) is bool else False,
            reservation_settled=False,
        )
    if decision_state != "confirmed":
        return _invalid_convergence("termination_decision_invalid")

    if evidence.shared_commitment != "committed":
        return _invalid_convergence("termination_decision_invalid")
    confirmation = evidence.confirmation
    if type(evidence.process_absent) is not bool:
        return _invalid_convergence("termination_decision_invalid")
    if not evidence.process_absent or confirmation in {"identity_present", "process_identity_present"}:
        return _invalid_convergence("termination_process_identity_present", process_absent=False)
    if confirmation not in {"identity_absent", "process_absent"}:
        return _invalid_convergence("termination_decision_invalid", process_absent=True)

    valid_exit_code, exit_code = _valid_exit_code(evidence.manifest_exit_code)
    if not valid_exit_code:
        return _invalid_convergence("termination_exit_code_invalid", process_absent=True)

    if type(evidence.registration_matches) is not bool or not evidence.registration_matches:
        return _invalid_convergence(
            "termination_registration_mismatch", manifest_exit_code=exit_code, process_absent=True
        )

    observation_state = evidence.exit_observation_state
    if observation_state not in _OBSERVATION_STATES:
        return _invalid_convergence(
            "termination_exit_observation_mismatch", manifest_exit_code=exit_code, process_absent=True
        )
    if observation_state in {"mismatch", "invalid"}:
        return _invalid_convergence(
            "termination_exit_observation_mismatch", manifest_exit_code=exit_code, process_absent=True
        )

    reservation_state = evidence.reservation_state
    if reservation_state not in _RESERVATION_STATES or reservation_state == "conflict":
        return _invalid_convergence(
            "termination_reservation_conflict", manifest_exit_code=exit_code, process_absent=True
        )

    manifest_state = evidence.manifest_state
    if manifest_state not in {"running", "exited"}:
        return _invalid_convergence("termination_decision_invalid", manifest_exit_code=exit_code, process_absent=True)
    if type(evidence.manifest_exited_at_valid) is not bool:
        return _invalid_convergence("termination_decision_invalid", manifest_exit_code=exit_code, process_absent=True)
    if manifest_state == "exited" and evidence.manifest_exited_at_valid and observation_state == "available":
        return _invalid_convergence(
            "termination_exit_observation_mismatch", manifest_exit_code=exit_code, process_absent=True
        )
    if manifest_state != "exited" or not evidence.manifest_exited_at_valid:
        return TerminationConvergence(
            "repairable",
            "termination_manifest_completion_pending",
            exit_code,
            process_absent=True,
            reservation_settled=False,
        )

    if reservation_state in {"active", "provisional", "release_pair"}:
        return TerminationConvergence(
            "repairable",
            "termination_reservation_release_pending",
            exit_code,
            process_absent=True,
            reservation_settled=False,
        )
    return TerminationConvergence(
        "converged", "termination_converged", exit_code, process_absent=True, reservation_settled=True
    )


@dataclass(frozen=True, slots=True)
class TerminalObservationProof:
    """Immutable proof of an accepted terminal observation."""

    outcome: str
    mode: str
    task_id: str
    attempt_id: str
    attempt_number: int
    fencing_token: int
    machine_name: str
    reservation_id: str | None
    process_identity: tuple[tuple[str, int | None], ...]
    phase: str
    reason: str
    exit_code: int
    termination_result: str | None
    task_revision: int
    attempt_digest: str
    transition_digest: str


@dataclass(frozen=True, slots=True)
class TerminationObservationProof(TerminalObservationProof):
    """Immutable proof of a shared termination result and local exit."""

    decision_id: str
    decision_digest: str
    shared_exit_code: int | None


@dataclass(frozen=True, slots=True)
class TerminalPublicationProof:
    """Immutable proof of an accepted terminal publication."""

    outcome: str
    mode: str
    task_id: str
    attempt_id: str
    attempt_number: int
    fencing_token: int
    machine_name: str
    reservation_id: str | None
    process_identity: tuple[tuple[str, int | None], ...]
    phase: str
    reason: str
    exit_code: int
    termination_result: str | None
    task_revision: int
    attempt_digest: str
    transition_digest: str


TerminalProof = TerminalObservationProof | TerminationObservationProof | TerminalPublicationProof


def has_exact_terminal_revisions(value: object) -> bool:
    """Return whether a value is an exact Task/Attempt revision witness."""
    if not isinstance(value, Mapping) or set(value) != {"task", "attempt_digest"}:
        return False
    task_revision = value.get("task")
    attempt_digest = value.get("attempt_digest")
    return (
        type(task_revision) is int
        and task_revision >= 0
        and isinstance(attempt_digest, str)
        and len(attempt_digest) == 64
        and all(character in "0123456789abcdef" for character in attempt_digest)
    )


def terminal_transition_target(
    *,
    mode: object,
    exit_code: int,
    cancel_requested: object,
) -> tuple[str, str, str | None] | None:
    """Select the exact terminal result permitted by one supervision mode."""
    if type(cancel_requested) is not bool:
        return None
    if mode == "active":
        if cancel_requested and exit_code != 0:
            return "cancelled", "termination_process_already_exited", "already_exited"
        phase = "succeeded" if exit_code == 0 else "failed"
        reason = "completed" if exit_code == 0 else "nonzero_exit"
        return phase, reason, "already_exited" if cancel_requested else None
    if mode == "detached_orphan":
        if cancel_requested:
            return "cancelled", "termination_process_already_exited", "already_exited"
        phase = "succeeded" if exit_code == 0 else "failed"
        reason = "completed" if exit_code == 0 else "nonzero_exit"
        return phase, reason, None
    return None


def build_terminal_transition(
    *,
    parameters: Mapping[str, Any],
    machine_name: str,
    exit_code: int,
    source_revisions: Mapping[str, Any],
    cancel_requested: object,
) -> dict[str, Any] | None:
    """Build one exact terminal publication from already-validated evidence."""
    target = terminal_transition_target(
        mode=parameters.get("mode"),
        exit_code=exit_code,
        cancel_requested=cancel_requested,
    )
    if target is None or not has_exact_terminal_revisions(source_revisions):
        return None
    phase, reason, termination_result = target
    digest = authority_terminal_transition_digest(
        mode=parameters["mode"],
        task_id=parameters["task_id"],
        attempt_id=parameters["attempt_id"],
        attempt_number=parameters["attempt_number"],
        fencing_token=parameters["fencing_token"],
        machine_name=machine_name,
        reservation_id=parameters["reservation_id"],
        process_identity=parameters["process_identity"],
        phase=phase,
        reason=reason,
        exit_code=exit_code,
        termination_result=termination_result,
    )
    return {
        **parameters,
        "phase": phase,
        "reason": reason,
        "exit_code": exit_code,
        "termination_result": termination_result,
        "source_revisions": dict(source_revisions),
        "transition_digest": digest,
    }


def matches_terminal_observation_identity(
    evidence: Mapping[str, Any],
    parameters: Mapping[str, Any],
    machine_name: str,
) -> bool:
    """Match shared observation evidence to one exact local candidate."""
    return (
        evidence.get("machine_name") == machine_name
        and all(evidence.get(field) == parameters[field] for field in _TERMINAL_IDENTITY_FIELDS)
        and evidence.get("authority_granted") is False
        and isinstance(evidence.get("local_effects"), (list, tuple))
        and not evidence["local_effects"]
        and has_exact_terminal_revisions(evidence.get("source_revisions"))
        and type(evidence.get("cancel_requested")) is bool
    )


def matches_terminal_lifecycle_event(
    event: object,
    committed_revisions: object,
    parameters: Mapping[str, Any],
    *,
    phase: str,
    reason: str,
    exit_code: int | None,
) -> bool:
    """Match a lifecycle event to the committed terminal Task revision."""
    if not isinstance(event, Mapping) or not has_exact_terminal_revisions(committed_revisions):
        return False
    return all(
        event.get(field) == value
        for field, value in (
            ("task_id", parameters["task_id"]),
            ("attempt_id", parameters["attempt_id"]),
            ("attempt_number", parameters["attempt_number"]),
            ("phase", phase),
            ("reason", reason),
            ("exit_code", exit_code),
            ("task_revision", committed_revisions["task"]),
        )
    )


def _immutable_process_identity(parameters: Mapping[str, Any]) -> tuple[tuple[str, int | None], ...] | None:
    process_identity = parameters.get("process_identity")
    if not isinstance(process_identity, Mapping) or set(process_identity) != set(PROCESS_IDENTITY_FIELDS):
        return None
    values = tuple((field, process_identity[field]) for field in PROCESS_IDENTITY_FIELDS)
    if any(value is not None and type(value) is not int for _field, value in values):
        return None
    return values


def _terminal_proof_kwargs(
    *,
    parameters: Mapping[str, Any],
    machine_name: str,
    exit_code: int,
    source_revisions: object,
    phase: str,
    reason: str,
    termination_result: str | None,
) -> dict[str, Any] | None:
    if not isinstance(parameters, Mapping) or not has_exact_terminal_revisions(source_revisions):
        return None
    process_identity = _immutable_process_identity(parameters)
    if process_identity is None or type(exit_code) is not int:
        return None
    try:
        mode = parameters["mode"]
        task_id = parameters["task_id"]
        attempt_id = parameters["attempt_id"]
        attempt_number = parameters["attempt_number"]
        fencing_token = parameters["fencing_token"]
        reservation_id = parameters["reservation_id"]
    except KeyError:
        return None
    if (
        not isinstance(mode, str)
        or not isinstance(task_id, str)
        or not isinstance(attempt_id, str)
        or type(attempt_number) is not int
        or type(fencing_token) is not int
        or (reservation_id is not None and not isinstance(reservation_id, str))
        or not isinstance(machine_name, str)
        or not isinstance(phase, str)
        or not isinstance(reason, str)
        or (termination_result is not None and not isinstance(termination_result, str))
    ):
        return None
    transition_digest = authority_terminal_transition_digest(
        mode=mode,
        task_id=task_id,
        attempt_id=attempt_id,
        attempt_number=attempt_number,
        fencing_token=fencing_token,
        machine_name=machine_name,
        reservation_id=reservation_id,
        process_identity=dict(process_identity),
        phase=phase,
        reason=reason,
        exit_code=exit_code,
        termination_result=termination_result,
    )
    return {
        "mode": mode,
        "task_id": task_id,
        "attempt_id": attempt_id,
        "attempt_number": attempt_number,
        "fencing_token": fencing_token,
        "machine_name": machine_name,
        "reservation_id": reservation_id,
        "process_identity": process_identity,
        "phase": phase,
        "reason": reason,
        "exit_code": exit_code,
        "termination_result": termination_result,
        "task_revision": source_revisions["task"],
        "attempt_digest": source_revisions["attempt_digest"],
        "transition_digest": transition_digest,
    }


def build_terminal_observation_proof(
    *,
    evidence: Mapping[str, Any] | None,
    parameters: Mapping[str, Any],
    machine_name: str,
    exit_code: int,
) -> TerminalObservationProof | None:
    """Build an immutable proof from one exact terminal observation."""
    if (
        not isinstance(parameters, Mapping)
        or not isinstance(evidence, Mapping)
        or not matches_terminal_observation_identity(evidence, parameters, machine_name)
    ):
        return None
    outcome = evidence.get("outcome")
    if outcome not in _TERMINAL_OBSERVATION_OUTCOMES:
        return None
    if parameters.get("mode") == "active" and outcome == "settled_terminal":
        # Preserve the existing active settled-history rule: either prior
        # termination marker can accompany an otherwise exact settled exit.
        target = terminal_transition_target(
            mode=parameters.get("mode"),
            exit_code=exit_code,
            cancel_requested=False,
        )
        expected_termination: tuple[str | None, ...] = (None, "already_exited")
    elif parameters.get("mode") == "detached_orphan":
        # Once the shared Attempt is terminal, its exact phase/result fields
        # are the durable record of whether termination was requested. The
        # Task flag may have changed while settled history remained intact.
        expected_cancel = evidence.get("attempt_phase") == "cancelled"
        target = terminal_transition_target(
            mode=parameters.get("mode"),
            exit_code=exit_code,
            cancel_requested=expected_cancel,
        )
        expected_termination = () if target is None else (target[2],)
    else:
        target = terminal_transition_target(
            mode=parameters.get("mode"),
            exit_code=exit_code,
            cancel_requested=evidence["cancel_requested"],
        )
        expected_termination = () if target is None else (target[2],)
    if target is None:
        return None
    phase, reason, _termination_result = target
    if evidence.get("attempt_phase") != phase:
        return None
    if outcome == "already_terminal" and evidence.get("task_phase") != phase:
        return None
    if outcome == "settled_terminal" and evidence.get("task_phase") is None:
        return None
    termination_result = evidence.get("termination_result")
    if not (
        evidence.get("execution_machine_name") == machine_name
        and evidence.get("reservation_machine_name") == machine_name
        and evidence.get("attempt_result_reason") == reason
        and evidence.get("attempt_exit_code") == exit_code
        and termination_result in expected_termination
    ):
        return None
    values = _terminal_proof_kwargs(
        parameters=parameters,
        machine_name=machine_name,
        exit_code=exit_code,
        source_revisions=evidence.get("source_revisions"),
        phase=phase,
        reason=reason,
        termination_result=termination_result,
    )
    if values is None:
        return None
    return TerminalObservationProof(outcome=outcome, **values)


def build_termination_observation_proof(
    *,
    evidence: Mapping[str, Any] | None,
    parameters: Mapping[str, Any],
    machine_name: str,
    exit_code: int,
    decision: Mapping[str, Any] | None,
) -> TerminationObservationProof | None:
    """Build a proof that shared termination truth acknowledges one local exit."""
    if (
        not isinstance(evidence, Mapping)
        or not isinstance(parameters, Mapping)
        or not isinstance(decision, Mapping)
        or parameters.get("mode") != "active"
        or evidence.get("outcome") not in _TERMINAL_OBSERVATION_OUTCOMES
        or not matches_terminal_observation_identity(evidence, parameters, machine_name)
    ):
        return None

    outcome = evidence["outcome"]
    phase = "cancelled"
    reason = "terminated_by_agent"
    termination_result = "terminated"
    if (
        evidence.get("attempt_phase") != phase
        or evidence.get("attempt_result_reason") != reason
        or evidence.get("attempt_exit_code") is not None
        or evidence.get("execution_machine_name") != machine_name
        or evidence.get("reservation_machine_name") != machine_name
        or evidence.get("termination_result") != termination_result
        or (outcome == "already_terminal" and evidence.get("task_phase") != phase)
        or (outcome == "settled_terminal" and evidence.get("task_phase") is None)
    ):
        return None

    decision_id = decision.get("decision_id")
    process_identity = parameters.get("process_identity")
    if (
        not isinstance(decision_id, str)
        or not decision_id
        or decision.get("task_id") != parameters.get("task_id")
        or decision.get("attempt_id") != parameters.get("attempt_id")
        or type(decision.get("decision_token")) is not int
        or decision.get("decision_token") != parameters.get("fencing_token")
        or decision.get("state") != "confirmed"
        or decision.get("shared_commitment") != "committed"
        or decision.get("confirmation") not in {"identity_absent", "process_absent"}
        or not isinstance(process_identity, Mapping)
    ):
        return None

    process_group_id = process_identity.get("process_group_id")
    process_group_start_time_ticks = process_identity.get("process_group_start_time_ticks")
    if (
        type(process_group_id) is not int
        or process_group_id < 1
        or type(process_group_start_time_ticks) is not int
        or process_group_start_time_ticks < 0
        or type(decision.get("process_group_id")) is not int
        or type(decision.get("process_group_start_time_ticks")) is not int
        or decision.get("process_group_id") != process_group_id
        or decision.get("process_group_start_time_ticks") != process_group_start_time_ticks
    ):
        return None

    authority_outcome = decision.get("authority_outcome")
    if authority_outcome != "cancellation_requested" or decision.get("reason") != authority_outcome:
        return None
    signal_attempts = decision.get("signal_attempts")
    if (
        not isinstance(signal_attempts, list)
        or not signal_attempts
        or any(
            not isinstance(attempt, Mapping) or attempt.get("signal") not in {"SIGTERM", "SIGKILL"}
            for attempt in signal_attempts
        )
    ):
        return None
    try:
        decision_digest = termination_decision_digest(decision)
    except (TypeError, ValueError):
        return None

    values = _terminal_proof_kwargs(
        parameters=parameters,
        machine_name=machine_name,
        exit_code=exit_code,
        source_revisions=evidence.get("source_revisions"),
        phase=phase,
        reason=reason,
        termination_result=termination_result,
    )
    if values is None:
        return None
    return TerminationObservationProof(
        outcome=outcome,
        decision_id=decision_id,
        decision_digest=decision_digest,
        shared_exit_code=None,
        **values,
    )


def build_terminal_publication_proof(
    *,
    evidence: Mapping[str, Any] | None,
    parameters: Mapping[str, Any],
    machine_name: str,
    exit_code: int,
    transition: Mapping[str, Any] | None,
) -> TerminalPublicationProof | None:
    """Build an immutable proof from one exact terminal publication."""
    if (
        not isinstance(evidence, Mapping)
        or not isinstance(transition, Mapping)
        or evidence.get("outcome") not in _TERMINAL_PUBLICATION_OUTCOMES
        or evidence.get("machine_name") != machine_name
        or evidence.get("authority_granted") is not False
        or not isinstance(evidence.get("local_effects"), (list, tuple))
        or evidence["local_effects"]
    ):
        return None
    if not isinstance(parameters, Mapping):
        return None
    identity_fields = (
        "task_id",
        "attempt_id",
        "attempt_number",
        "fencing_token",
        "reservation_id",
        "process_identity",
        "mode",
    )
    try:
        if not all(evidence.get(field) == parameters[field] for field in identity_fields):
            return None
        if not all(transition.get(field) == parameters[field] for field in identity_fields):
            return None
    except KeyError:
        return None
    if not all(
        evidence.get(evidence_field) == transition.get(transition_field)
        for evidence_field, transition_field in (
            ("phase", "phase"),
            ("transition_reason", "reason"),
            ("exit_code", "exit_code"),
            ("termination_result", "termination_result"),
            ("transition_digest", "transition_digest"),
            ("source_revisions", "source_revisions"),
        )
    ):
        return None
    transition_termination_result = transition.get("termination_result")
    if transition_termination_result not in {None, "already_exited"}:
        return None
    target = terminal_transition_target(
        mode=parameters.get("mode"),
        exit_code=exit_code,
        cancel_requested=transition_termination_result == "already_exited",
    )
    if target is None:
        return None
    phase, reason, expected_termination_result = target
    if (
        transition.get("phase") != phase
        or transition.get("reason") != reason
        or transition.get("exit_code") != exit_code
        or transition_termination_result != expected_termination_result
    ):
        return None
    source_revisions = evidence.get("source_revisions")
    if not has_exact_terminal_revisions(source_revisions):
        return None
    values = _terminal_proof_kwargs(
        parameters=parameters,
        machine_name=machine_name,
        exit_code=exit_code,
        source_revisions=source_revisions,
        phase=phase,
        reason=reason,
        termination_result=transition_termination_result,
    )
    if values is None or transition.get("transition_digest") != values["transition_digest"]:
        return None
    reservation_machine = evidence.get("reservation_machine_name")
    reservation_id = parameters.get("reservation_id")
    if reservation_machine not in {None, machine_name} or (
        reservation_id is not None and reservation_machine != machine_name
    ):
        return None
    historical = evidence.get("outcome") in {"historical_committed", "historical_already_committed"}
    if historical and (
        parameters.get("mode") != "active"
        or transition_termination_result is not None
        or evidence.get("lifecycle_event") is not None
    ):
        return None
    if not historical and not matches_terminal_lifecycle_event(
        evidence.get("lifecycle_event"),
        evidence.get("committed_revisions"),
        parameters,
        phase=phase,
        reason=reason,
        exit_code=exit_code,
    ):
        return None
    return TerminalPublicationProof(outcome=evidence["outcome"], **values)


def terminal_proof_matches_candidate(
    proof: object,
    *,
    parameters: Mapping[str, Any],
    machine_name: str,
    exit_code: int,
) -> bool:
    """Return whether an immutable proof matches the current terminal candidate."""
    if type(proof) is TerminationObservationProof:
        if (
            proof.outcome not in _TERMINAL_OBSERVATION_OUTCOMES
            or proof.mode != "active"
            or proof.phase != "cancelled"
            or proof.reason != "terminated_by_agent"
            or proof.termination_result != "terminated"
            or proof.shared_exit_code is not None
            or not isinstance(proof.decision_id, str)
            or not proof.decision_id
            or not isinstance(proof.decision_digest, str)
            or len(proof.decision_digest) != 64
            or any(character not in "0123456789abcdef" for character in proof.decision_digest)
        ):
            return False
    elif type(proof) is TerminalObservationProof:
        if proof.outcome not in _TERMINAL_OBSERVATION_OUTCOMES:
            return False
    elif type(proof) is TerminalPublicationProof:
        if proof.outcome not in _TERMINAL_PUBLICATION_OUTCOMES:
            return False
    else:
        return False
    if not isinstance(parameters, Mapping):
        return False
    if type(proof) is TerminationObservationProof:
        target = ("cancelled", "terminated_by_agent", "terminated")
    elif type(proof) is TerminalObservationProof and proof.outcome == "settled_terminal" and proof.mode == "active":
        target = terminal_transition_target(
            mode=parameters.get("mode"),
            exit_code=exit_code,
            cancel_requested=False,
        )
    else:
        target = terminal_transition_target(
            mode=parameters.get("mode"),
            exit_code=exit_code,
            cancel_requested=proof.termination_result == "already_exited",
        )
    if target is None or proof.phase != target[0] or proof.reason != target[1]:
        return False
    if (
        not (
            type(proof) is TerminalObservationProof
            and proof.outcome == "settled_terminal"
            and parameters.get("mode") == "active"
        )
        and proof.termination_result != target[2]
    ):
        return False
    values = _terminal_proof_kwargs(
        parameters=parameters,
        machine_name=machine_name,
        exit_code=exit_code,
        source_revisions={"task": proof.task_revision, "attempt_digest": proof.attempt_digest},
        phase=proof.phase,
        reason=proof.reason,
        termination_result=proof.termination_result,
    )
    return values is not None and all(getattr(proof, field) == value for field, value in values.items())


def _has_superseded_ownership(cfg: RootConfig, task: TaskRecord, attempt: AttemptRecord) -> bool:
    """Prove historical ownership from the committed operation, never age."""
    receipt = task.attempt_control.get("last_supersession")
    has_task_receipt = isinstance(receipt, dict) and receipt.get("attempt_id") == attempt.attempt_id
    if not has_task_receipt:
        if not isinstance(attempt.authorization, dict):
            return False
        receipt = attempt.authorization.get("supersession_receipt")
    try:
        receipt = resolve_supersession_receipt(cfg.shared_root, task.task_id, attempt.attempt_id, receipt)
        if receipt is None:
            return False
        # Task-first commit can precede the annotation. Conflicting evidence
        # cannot establish detached ownership even in that crash window.
        if not has_supersession_annotation(attempt, task.task_id, receipt) and not has_task_receipt:
            return False
    except ValueError:
        return False
    return (
        task.attempt_control.get("current_attempt_id") != attempt.attempt_id
        and (task.claim_control.get("active_claim") or {}).get("attempt_id") != attempt.attempt_id
        and task.claim_control.get("fencing_epoch", 0) > attempt.current_fencing_token
    )


def observe_project_io_terminal_state(
    cfg: RootConfig,
    *,
    machine_name: str,
    task_id: str,
    attempt_id: str,
    attempt_number: int,
    fencing_token: int,
    reservation_id: str | None,
    process_identity: Mapping[str, Any],
    mode: str,
) -> dict[str, Any]:
    """Read one exact active or detached Attempt snapshot under authority locks."""

    def read_attempt() -> tuple[AttemptRecord | None, str | None]:
        try:
            raw = attempt_path(cfg.shared_root, task_id, attempt_number).read_bytes()
        except FileNotFoundError:
            return None, None
        value = json.loads(raw.decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Attempt record must contain a JSON object.")
        return AttemptRecord.from_dict(value), hashlib.sha256(raw).hexdigest()

    def evidence(
        outcome: str,
        reason: str | None,
        task: TaskRecord | None,
        attempt: AttemptRecord | None,
        attempt_digest: str | None,
    ) -> dict[str, Any]:
        return {
            "outcome": outcome,
            "reason": reason,
            "machine_name": machine_name,
            "task_id": task_id,
            "attempt_id": attempt_id,
            "attempt_number": attempt_number,
            "fencing_token": fencing_token,
            "reservation_id": None if attempt is None else attempt.reservation_id,
            "process_identity": dict(process_identity),
            "mode": mode,
            "task_phase": None if task is None else task.state.get("projection"),
            "attempt_phase": None if attempt is None else attempt.phase,
            "attempt_result_reason": None if attempt is None else attempt.result.get("reason"),
            "attempt_exit_code": None if attempt is None else attempt.result.get("exit_code"),
            "execution_machine_name": None if attempt is None else attempt.machine_name,
            "reservation_machine_name": None if attempt is None else attempt.machine_name,
            "termination_result": None if attempt is None else attempt.termination.get("result"),
            "cancel_requested": False if task is None else bool(task.control.get("terminate_running")),
            "source_revisions": {
                "task": None if task is None else task.meta.get("revision"),
                "attempt_digest": attempt_digest,
            },
            "authority_granted": False,
            "local_effects": [],
        }

    try:
        initial = load_task(cfg, task_id)
    except FileNotFoundError:
        attempt, attempt_digest = read_attempt()
        return evidence("stale", "task_missing", None, attempt, attempt_digest)
    with authority_locks(cfg, initial):
        task = load_task(cfg, task_id)
        if task.depends_on_task_ids != initial.depends_on_task_ids:
            raise RuntimeError("Task dependency identity changed while Project-I/O locks were acquired.")
        attempt, attempt_digest = read_attempt()
        if attempt is None:
            return evidence("stale", "attempt_missing", task, None, None)
        if not attempt_matches_identity(
            attempt,
            task_id=task_id,
            attempt_id=attempt_id,
            attempt_number=attempt_number,
            fencing_token=fencing_token,
            machine_name=attempt.machine_name,
        ):
            return evidence("stale", "attempt_identity_mismatch", task, attempt, attempt_digest)
        if attempt.machine_name != machine_name:
            return evidence("stale", "task_identity_mismatch", task, attempt, attempt_digest)
        if attempt.reservation_id != reservation_id:
            return evidence("stale", "reservation_mismatch", task, attempt, attempt_digest)
        if not process_identity_fields_match(attempt, process_identity):
            return evidence("stale", "process_identity_mismatch", task, attempt, attempt_digest)

        task_phase = task.state.get("projection")
        attempt_phase = attempt.phase
        if _has_superseded_ownership(cfg, task, attempt) and attempt_phase in {"starting", "running"}:
            observed = evidence("historical_current", None, task, attempt, attempt_digest)
            observed["cancel_requested"] = False
            return observed
        if is_terminal_task_attempt_pair(task, attempt, attempt_number, require_matching_termination_result=True):
            return evidence("already_terminal", None, task, attempt, attempt_digest)

        if attempt_phase in {"succeeded", "failed", "cancelled"}:
            settled_attempt = load_settled_terminal_attempt(
                cfg,
                task_id,
                attempt_id,
                attempt_number=attempt_number,
            )
            if settled_attempt is not None:
                return evidence("settled_terminal", None, task, attempt, attempt_digest)

        if mode == "active":
            if (
                task.attempt_control.get("current_attempt_id") != attempt_id
                or task.attempt_control.get("current_attempt_number") != attempt_number
            ):
                return evidence("stale", "task_identity_mismatch", task, attempt, attempt_digest)
            claim = task.claim_control.get("active_claim") or {}
            if task_phase != "running" or not claim_matches_attempt_identity(
                task,
                claim,
                attempt_id=attempt_id,
                attempt_number=attempt_number,
                fencing_token=fencing_token,
                machine_name=machine_name,
                reservation_id=reservation_id,
                require_reservation_id=True,
            ):
                return evidence("stale", "claim_not_current", task, attempt, attempt_digest)
            if attempt_phase != "running":
                return evidence("stale", "attempt_phase_mismatch", task, attempt, attempt_digest)
        elif mode == "detached_orphan":
            if task_phase != "blocked" or task.claim_control.get("active_claim"):
                return evidence("stale", "task_phase_mismatch", task, attempt, attempt_digest)
            if (
                task.attempt_control.get("current_attempt_id") is not None
                or task.attempt_control.get("current_attempt_number") != attempt_number
            ):
                return evidence("stale", "task_identity_mismatch", task, attempt, attempt_digest)
            if task.attempt_control.get("next_attempt_number") != attempt_number + 1:
                return evidence("stale", "task_identity_mismatch", task, attempt, attempt_digest)
            if attempt_phase != "orphaned":
                return evidence("stale", "attempt_phase_mismatch", task, attempt, attempt_digest)
        else:
            return evidence("stale", "task_identity_mismatch", task, attempt, attempt_digest)
        return evidence("current", None, task, attempt, attempt_digest)


def publish_project_io_terminal_transition(
    cfg: RootConfig,
    *,
    request_id: str,
    machine_name: str,
    task_id: str,
    attempt_id: str,
    attempt_number: int,
    fencing_token: int,
    reservation_id: str | None,
    process_identity: Mapping[str, Any],
    mode: str,
    phase: str,
    reason: str,
    exit_code: int | None,
    termination_result: str | None,
    expected_task_revision: int,
    expected_attempt_digest: str,
    transition_digest: str,
    mutation_fence: Callable[[], None],
) -> dict[str, Any]:
    """Publish one digest-bound terminal transition and its shared lifecycle evidence."""

    def read_attempt() -> tuple[AttemptRecord | None, str | None]:
        try:
            raw = attempt_path(cfg.shared_root, task_id, attempt_number).read_bytes()
        except FileNotFoundError:
            return None, None
        value = json.loads(raw.decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Attempt record must contain a JSON object.")
        return AttemptRecord.from_dict(value), hashlib.sha256(raw).hexdigest()

    def evidence(
        outcome: str,
        stale_reason: str | None,
        task: TaskRecord | None,
        attempt: AttemptRecord | None,
        attempt_digest: str | None,
        result: object | None = None,
    ) -> dict[str, Any]:
        event = getattr(result, "event", None)
        event_value = None if event is None else asdict(event)
        if event_value is not None and event_value["task_name"] is not None:
            # Bound the wire projection, including JSON escaping, while keeping
            # the full user name in shared truth and ordinary lifecycle events.
            name = event_value["task_name"]
            low, high = 0, min(len(name), 16_384)
            while low < high:
                middle = (low + high + 1) // 2
                if len(json.dumps(name[:middle], ensure_ascii=False).encode("utf-8")) <= 16_384:
                    low = middle
                else:
                    high = middle - 1
            event_value["task_name"] = name[:low]
        reservation = getattr(result, "reservation_id", None)
        reservation_machine = getattr(result, "reservation_machine_name", None)
        return {
            "outcome": outcome,
            "reason": stale_reason,
            "machine_name": machine_name,
            "task_id": task_id,
            "attempt_id": attempt_id,
            "attempt_number": attempt_number,
            "fencing_token": fencing_token,
            "reservation_id": reservation
            if result is not None
            else (None if attempt is None else attempt.reservation_id),
            "reservation_machine_name": reservation_machine
            if result is not None
            else (None if attempt is None else attempt.machine_name),
            "process_identity": dict(process_identity),
            "mode": mode,
            "phase": phase,
            "transition_reason": reason,
            "exit_code": exit_code,
            "termination_result": termination_result,
            "source_revisions": {"task": expected_task_revision, "attempt_digest": expected_attempt_digest},
            "committed_revisions": {
                "task": None if task is None else task.meta.get("revision"),
                "attempt_digest": attempt_digest,
            },
            "lifecycle_event": event_value,
            "transition_digest": transition_digest,
            "authority_granted": False,
            "local_effects": [],
        }

    try:
        initial = load_task(cfg, task_id)
    except FileNotFoundError:
        attempt, attempt_digest = read_attempt()
        return evidence("stale", "task_missing", None, attempt, attempt_digest)
    with authority_locks(cfg, initial):
        task = load_task(cfg, task_id)
        if task.depends_on_task_ids != initial.depends_on_task_ids:
            raise RuntimeError("Task dependency identity changed while Project-I/O locks were acquired.")
        attempt, attempt_digest = read_attempt()
        if attempt is None:
            return evidence("stale", "attempt_missing", task, None, None)
        if (
            attempt.task_id != task_id
            or attempt.attempt_id != attempt_id
            or attempt.attempt_number != attempt_number
            or attempt.current_fencing_token != fencing_token
            or attempt.machine_name != machine_name
        ):
            return evidence("stale", "attempt_identity_mismatch", task, attempt, attempt_digest)
        if attempt.reservation_id != reservation_id:
            return evidence("stale", "reservation_mismatch", task, attempt, attempt_digest)
        if any(attempt.process.get(field) != process_identity.get(field) for field in process_identity):
            return evidence("stale", "process_identity_mismatch", task, attempt, attempt_digest)

        task_phase = task.state.get("projection")
        active_claim = task.claim_control.get("active_claim") or {}
        target_attempt_matches = (
            attempt.phase == phase
            and attempt.result.get("reason") == reason
            and attempt.result.get("exit_code") == exit_code
            and attempt.termination.get("result") == termination_result
            and attempt.termination.get("project_io_publication_id") == request_id
        )
        target_task_matches = (
            task_phase == phase
            and task.state.get("reason") == reason
            and task.attempt_control.get("current_attempt_id") is None
            and task.attempt_control.get("current_attempt_number") == attempt_number
            and not active_claim
            and task.control.get("termination_result") == termination_result
            and task.control.get("project_io_publication_id") == request_id
        )
        if _has_superseded_ownership(cfg, task, attempt):
            if target_attempt_matches:
                return evidence("historical_already_committed", None, task, attempt, attempt_digest)
            if (
                mode != "active"
                or phase not in {"succeeded", "failed"}
                or termination_result is not None
                or exit_code is None
                or phase != ("succeeded" if exit_code == 0 else "failed")
                or reason != ("completed" if exit_code == 0 else "nonzero_exit")
            ):
                return evidence("stale", "terminal_conflict", task, attempt, attempt_digest)
            if task.meta.get("revision") != expected_task_revision or attempt_digest != expected_attempt_digest:
                return evidence("stale", "source_revision_mismatch", task, attempt, attempt_digest)
            if attempt.phase not in {"starting", "running"}:
                return evidence("stale", "attempt_phase_mismatch", task, attempt, attempt_digest)
            attempt.phase = phase
            attempt.result.update(exit_code=exit_code, reason=reason, signal=-exit_code if exit_code < 0 else None)
            attempt.timestamps["finished_at"] = utc_now()
            attempt.termination.update(result=None, project_io_publication_id=request_id)
            attempt.meta["revision"] += 1
            attempt.meta["updated_at"] = utc_now()
            mutation_fence()
            atomic_replace(
                attempt_path(cfg.shared_root, task_id, attempt_number),
                attempt.to_dict(),
                before_replace=lambda _stat: mutation_fence(),
            )
            committed_attempt, committed_digest = read_attempt()
            return evidence("historical_committed", None, task, committed_attempt, committed_digest)
        if target_attempt_matches and target_task_matches:
            replay_transition = TerminalTransition(
                task_id,
                attempt_id,
                attempt_number,
                fencing_token,
                phase,
                reason,
                exit_code,
                frozenset({phase}),
                frozenset({phase}),
                "active" if mode == "active" else "detached",
                termination_result,
                project_io_publication_id=request_id,
            )
            committed = commit_terminal_transition_locked(
                cfg,
                task,
                replay_transition,
                mutation_fence=mutation_fence,
            )
            if committed.outcome == "already_committed":
                _attempt, current_digest = read_attempt()
                task = load_task(cfg, task_id)
                return evidence("already_committed", None, task, _attempt, current_digest, committed)
            return evidence("stale", "terminal_conflict", task, attempt, attempt_digest)
        if (attempt.phase == phase and not target_attempt_matches) or (task_phase == phase and not target_task_matches):
            return evidence("stale", "terminal_conflict", task, attempt, attempt_digest)

        if mode == "active":
            current_identity = (
                task.attempt_control.get("current_attempt_id") == attempt_id
                and task.attempt_control.get("current_attempt_number") == attempt_number
            )
        elif mode == "detached_orphan":
            current_identity = (
                task_phase == "blocked"
                and not active_claim
                and task.attempt_control.get("current_attempt_id") is None
                and task.attempt_control.get("current_attempt_number") == attempt_number
                and task.attempt_control.get("next_attempt_number") == attempt_number + 1
            )
        else:
            current_identity = False
        if not current_identity:
            return evidence("stale", "task_identity_mismatch", task, attempt, attempt_digest)
        if mode == "active":
            if (
                task_phase != "running"
                or active_claim.get("attempt_id") != attempt_id
                or active_claim.get("attempt_number") != attempt_number
                or active_claim.get("fencing_token") != fencing_token
                or active_claim.get("machine_name") != machine_name
                or active_claim.get("reservation_id") != reservation_id
            ):
                return evidence("stale", "claim_not_current", task, attempt, attempt_digest)
            allowed_attempt_phases = frozenset({"running"})
        elif mode == "detached_orphan":
            if task_phase != "blocked" or task.claim_control.get("active_claim"):
                return evidence("stale", "task_phase_mismatch", task, attempt, attempt_digest)
            if task.attempt_control.get("next_attempt_number") != attempt_number + 1:
                return evidence("stale", "task_identity_mismatch", task, attempt, attempt_digest)
            allowed_attempt_phases = frozenset({"orphaned"})
        else:
            return evidence("stale", "task_phase_mismatch", task, attempt, attempt_digest)

        partial_attempt_matches = target_attempt_matches and (
            task_phase in ({"running"} if mode == "active" else {"blocked"})
        )
        if not partial_attempt_matches and (
            task.meta.get("revision") != expected_task_revision or attempt_digest != expected_attempt_digest
        ):
            return evidence("stale", "source_revision_mismatch", task, attempt, attempt_digest)
        if attempt.phase not in allowed_attempt_phases and not partial_attempt_matches:
            return evidence("stale", "attempt_phase_mismatch", task, attempt, attempt_digest)
        if task_phase not in ({"running"} if mode == "active" else {"blocked"}):
            return evidence("stale", "task_phase_mismatch", task, attempt, attempt_digest)

        transition = TerminalTransition(
            task_id,
            attempt_id,
            attempt_number,
            fencing_token,
            phase,
            reason,
            exit_code,
            frozenset({"running"} if mode == "active" else {"blocked"}),
            allowed_attempt_phases,
            "active" if mode == "active" else "detached",
            termination_result,
            project_io_publication_id=request_id,
        )
        committed = commit_terminal_transition_locked(
            cfg,
            task,
            transition,
            mutation_fence=mutation_fence,
        )
        if committed.outcome not in {"committed", "already_committed"}:
            stale_reason = {
                "attempt_missing": "attempt_missing",
                "stale_claim": "claim_not_current",
                "active_claim_present": "claim_not_current",
                "invalid_attempt_identity_or_phase": "attempt_identity_mismatch",
                "invalid_attempt_source_phase": "attempt_phase_mismatch",
                "invalid_task_source_phase": "task_phase_mismatch",
            }.get(committed.reason, "terminal_conflict")
            _attempt, current_digest = read_attempt()
            current_task = load_task(cfg, task_id)
            return evidence("stale", stale_reason, current_task, _attempt, current_digest)
        current_task = load_task(cfg, task_id)
        current_attempt, current_digest = read_attempt()
        return evidence(
            committed.outcome,
            None,
            current_task,
            current_attempt,
            current_digest,
            committed,
        )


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
    return (
        _termination_observation_is_current(evidence, candidate)
        and candidate.decision is not None
        and candidate.decision.get("shared_commitment") == "committed"
        and isinstance(evidence, Mapping)
        and evidence.get("cancel_requested") is True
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
        or evidence.get("outcome") not in {"committed", "already_committed"}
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
