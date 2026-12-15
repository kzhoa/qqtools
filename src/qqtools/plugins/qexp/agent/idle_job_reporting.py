"""Publish the completed Idle Job result and its optional local diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from ..runtime.store import atomic_replace, json_encoded_size
from .idle_job_diagnostics import (
    DEMAND_DETAIL_MEMBER,
    INTERVAL_DETAIL_MEMBER,
    MAX_STATUS_BYTES,
    build_demand_observation,
    observe_demand_detail,
)
from .idle_job_interval import IdleInterval
from .idle_job_interval_history import IdleJobIntervalHistory
from .idle_job_observation import DemandObservation
from .idle_job_status import reports_unknown_demand, status_path


class IdleJobReporter:
    def __init__(self, root: Path, monotonic: Callable[[], float], wall_clock: Callable[[], float]) -> None:
        self._path = status_path(root)
        self._wall_now = wall_clock
        self.history = IdleJobIntervalHistory(monotonic, wall_clock)
        self._agent_instance_id: str | None = None
        self._demand_detail: dict[str, Any] | None = None
        self._last_demand_detail: dict[str, Any] | None = None

    def begin_turn(
        self, facts: DemandObservation, detail: Mapping[str, Any] | None, *, agent_instance_id: str | None
    ) -> None:
        self._agent_instance_id = agent_instance_id
        if detail is None and facts.demand == "unknown" and facts.check:
            detail = build_demand_observation(facts.check)
        self.observe_demand(facts, detail)

    def observe_demand(self, facts: DemandObservation, detail: Mapping[str, Any] | None) -> None:
        """Stage the detail for this turn's decisive check, including a late rejection."""
        self._demand_detail = None
        if facts.demand != "unknown":
            return
        try:
            if (
                self._agent_instance_id is not None
                and isinstance(detail, Mapping)
                and detail.get("code") == facts.check
            ):
                self._demand_detail = deepcopy(
                    observe_demand_detail(
                        detail,
                        agent_instance_id=self._agent_instance_id,
                        observed_at=self._wall_now(),
                        previous=self._last_demand_detail,
                    )
                )
        except Exception:
            # Demand diagnosis is optional even when its inputs cannot be copied.
            pass
        if self._demand_detail is None:
            self._last_demand_detail = None

    def end_turn(self) -> None:
        self._agent_instance_id = None
        self._demand_detail = None

    def without_publication(self, status: dict[str, Any]) -> dict[str, Any]:
        """Return the successful permit result without writing or sampling interval history."""
        self.end_turn()
        self._last_demand_detail = None
        return deepcopy(status)

    def publish(self, status: dict[str, Any], *, interval: IdleInterval) -> dict[str, Any]:
        """Return the flat control result even if every status write fails."""
        demand_detail = self._demand_detail
        self.end_turn()
        self._last_demand_detail = None
        payload = deepcopy(status)
        if not reports_unknown_demand(payload):
            demand_detail = None
        try:
            interval_detail = self.history.at_publication(interval.since)
        except Exception:
            interval_detail = None

        base = {"idle_job_status": payload}
        enriched = base
        for member, value in ((DEMAND_DETAIL_MEMBER, demand_detail), (INTERVAL_DETAIL_MEMBER, interval_detail)):
            if value is None:
                continue
            try:
                candidate = {**enriched, member: value}
                if json_encoded_size(candidate) <= MAX_STATUS_BYTES:
                    enriched = candidate
            except Exception:
                pass
        if enriched is not base:
            try:
                atomic_replace(self._path, enriched)
            except Exception:
                pass
            else:
                self._last_demand_detail = enriched.get(DEMAND_DETAIL_MEMBER)
                return payload
        try:
            atomic_replace(self._path, base)
        except Exception:
            # A status failure cannot change a completed decision or its credit.
            pass
        return payload
