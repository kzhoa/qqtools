"""Demand facts supplied to the Idle Job policy independently of optional status detail."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class DemandObservation:
    demand: Literal["idle", "busy", "unknown"]
    check: str | None = None
