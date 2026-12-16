"""Read-only training occupancy checks while Idle Job admission holds each lane lock."""

from __future__ import annotations

from pathlib import Path

from ..paths import local_paths
from . import cpu_lane, reservations


def cpu_occupied_locked(runtime_root: Path) -> bool:
    """Read usage under the caller's CPU lock without reconciling expired offers."""
    _, records = cpu_lane._snapshot_locked(local_paths(runtime_root), reconcile_expired=False)
    return bool(records)


def gpu_occupied_locked(runtime_root: Path) -> bool:
    """Read usage under the caller's GPU lock without reconciling expired offers."""
    paths = local_paths(runtime_root)
    return bool(reservations._reservation_values(paths["active"])) or any(
        not reservations._is_expired(value) for value in reservations._reservation_values(paths["provisional"])
    )
