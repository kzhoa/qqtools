"""Activation-bound scheduler scans and their in-flight request associations."""

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import Any

from ...bindings import ProjectBinding
from ...working_set import BindingTurn, BindingWorkingSet
from ..protocol import ProjectIORequest, ValidationIdentity, copy_json_data


@dataclass(slots=True)
class SchedulerQuiescenceRound:
    turn: BindingTurn
    probe_state: Mapping[str, Any]
    is_quiescent: bool = False
    retry_at: float = 0.0

    def apply_evidence(
        self,
        evidence: Mapping[str, Any],
        request: ProjectIORequest,
        working_set: BindingWorkingSet,
        monotonic: Callable[[], float],
    ) -> None:
        self.probe_state = copy_json_data(evidence["probe_state"])
        self.is_quiescent = evidence["state"] == "quiescent"
        if self.is_quiescent:
            if working_set.is_current_turn(self.turn):
                working_set.acknowledge(self.turn, quiescent=True)
        else:
            working_set.acknowledge(self.turn, quiescent=False)
            if evidence["state"] == "active" or evidence["probe_state"] == request.parameters["probe_state"]:
                self.retry_at = monotonic() + 1.0


class SchedulerQuiescenceRounds:
    """Retain scan continuations only for the binding and turn that produced them."""

    def __init__(self) -> None:
        self._rounds: dict[ValidationIdentity, SchedulerQuiescenceRound] = {}
        self._completed: dict[ValidationIdentity, BindingTurn] = {}
        self._requests: dict[str, SchedulerQuiescenceRound] = {}

    def round_for(self, identity: ValidationIdentity) -> SchedulerQuiescenceRound | None:
        return self._rounds.get(identity)

    def is_quiescent(self, identity: ValidationIdentity | None, working_set: BindingWorkingSet) -> bool:
        round_state = self._rounds.get(identity) if identity is not None else None
        return bool(
            round_state is not None and round_state.is_quiescent and working_set.is_current_turn(round_state.turn)
        )

    def record_result(
        self, identity: ValidationIdentity, scan: SchedulerQuiescenceRound, working_set: BindingWorkingSet
    ) -> None:
        if scan.is_quiescent and working_set.is_current_turn(scan.turn):
            self._completed[identity] = scan.turn
        else:
            self._completed.pop(identity, None)

    def forget_idle_demand(self, identity: ValidationIdentity) -> None:
        self._completed.pop(identity, None)

    def candidate_discovered(
        self, identity: ValidationIdentity, binding: ProjectBinding, working_set: BindingWorkingSet
    ) -> None:
        completed = self._completed.pop(identity, None)
        previous = self._rounds.pop(identity, None)
        if completed is not None or (
            previous is not None
            and (working_set.is_current_turn(previous.turn) or working_set.is_turn_observation_pending(previous.turn))
        ):
            working_set.activate(binding, "scheduler_candidate")

    def reconcile(
        self,
        current: Collection[ValidationIdentity],
        validated: set[ValidationIdentity],
        unresolved_ids: set[str],
        working_set: BindingWorkingSet,
    ) -> None:
        self._completed = {
            identity: turn
            for identity, turn in self._completed.items()
            if identity in validated and working_set.covers_idle_demand(turn)
        }
        self._rounds = {
            identity: scan
            for identity, scan in self._rounds.items()
            if (
                identity in current
                and (working_set.is_current_turn(scan.turn) or working_set.is_turn_observation_pending(scan.turn))
            )
            or (identity in validated and scan.is_quiescent and working_set.retains_dormant_turn(scan.turn))
        }
        self._requests = {
            request_id: scan for request_id, scan in self._requests.items() if request_id in unresolved_ids
        }

    def track_request(
        self,
        request: ProjectIORequest,
        identity: ValidationIdentity,
        round_state: SchedulerQuiescenceRound | None,
        binding: ProjectBinding,
        working_set: BindingWorkingSet,
    ) -> None:
        if round_state is None:
            round_state = SchedulerQuiescenceRound(
                working_set.begin_turn(binding, "scheduler"), request.parameters["probe_state"]
            )
            self._rounds[identity] = round_state
        self._requests[request.request_id] = round_state

    def take_request(self, identity: ValidationIdentity, request_id: str) -> SchedulerQuiescenceRound | None:
        """A replayed or superseded request cannot certify a later turn."""
        scan = self._requests.pop(request_id, None)
        return scan if scan is self._rounds.get(identity) else None
