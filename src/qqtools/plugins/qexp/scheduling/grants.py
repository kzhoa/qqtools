"""Shared admission grants and primary-emptiness proofs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..agent.project_io.protocol import ValidationIdentity


@dataclass(frozen=True, slots=True)
class PrimaryEmptinessProof:
    """Watermark-pinned proof of primary-demand absence."""

    lane: str
    activation_epoch: str | None
    activation_sequence: int | None
    min_aggregation_needed: int | None
    min_exceeded_visible_needed: int | None
    limit_blocked_group_usage: tuple[tuple[str, int], ...]
    ranked_witness: tuple[tuple[str, object], ...] | None = None
    provider_witness: tuple[tuple[str, object], ...] | None = None

    def is_locally_valid(
        self,
        *,
        visible_capacity: int,
        free_capacity: int,
        group_gpu_usage: Mapping[str, int] | None,
        now_utc: datetime | None = None,
    ) -> bool:
        del now_utc
        if group_gpu_usage is None:
            return False
        if self.min_aggregation_needed is not None and free_capacity >= self.min_aggregation_needed:
            return False
        if self.min_exceeded_visible_needed is not None and visible_capacity >= self.min_exceeded_visible_needed:
            return False
        for group_name, recorded_usage in self.limit_blocked_group_usage:
            if group_gpu_usage.get(group_name, 0) < recorded_usage:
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
