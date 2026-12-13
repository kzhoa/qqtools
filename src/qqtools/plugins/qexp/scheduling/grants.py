"""Shared admission grants and primary-emptiness proofs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..agent.project_io.protocol import ValidationIdentity


@dataclass(frozen=True, slots=True)
class PrimaryEmptinessProof:
    """Watermark-pinned proof of primary-demand absence across all four witnesses."""

    lane: str
    activation_epoch: str | None
    activation_sequence: int | None
    shared_revision: int
    home_revision: int
    min_aggregation_needed: int | None
    min_exceeded_visible_needed: int | None
    limit_blocked_group_usage: tuple[tuple[str, int], ...]
    earliest_offer_deadline_utc: str | None
    scheduling_model: str = "cursor_v1"
    ranked_witness: tuple[tuple[str, object], ...] | None = None

    def is_locally_valid(
        self,
        *,
        visible_capacity: int,
        free_capacity: int,
        group_gpu_usage: Mapping[str, int],
        now_utc: datetime,
    ) -> bool:
        if self.min_aggregation_needed is not None and free_capacity >= self.min_aggregation_needed:
            return False
        if self.min_exceeded_visible_needed is not None and visible_capacity >= self.min_exceeded_visible_needed:
            return False
        for group_name, recorded_usage in self.limit_blocked_group_usage:
            if group_gpu_usage.get(group_name, 0) < recorded_usage:
                return False
        if self.earliest_offer_deadline_utc is not None:
            try:
                deadline = datetime.fromisoformat(self.earliest_offer_deadline_utc.replace("Z", "+00:00"))
            except ValueError:
                return False
            if deadline.tzinfo is None or now_utc >= deadline.astimezone(timezone.utc):
                return False
        return True


@dataclass(frozen=True, slots=True)
class BorrowAdmissionGrant:
    """One-turn capability proving complete primary-demand absence."""

    runtime_id: str
    executor_epoch: str
    registry_revision: int
    lane: str
    identities: frozenset[ValidationIdentity]
    capacity_digest: str


__all__ = ["BorrowAdmissionGrant", "PrimaryEmptinessProof"]
