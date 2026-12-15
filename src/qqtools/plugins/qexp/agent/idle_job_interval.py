"""Immutable idle credit. All timestamps use the supervisor's monotonic clock."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class IdleInterval:
    key: str | None = None
    since: float | None = None

    def elapsed(self, now: float) -> float:
        since = self.since
        return 0.0 if since is None else max(0.0, now - since)

    def observe(self, key: str, now: float, *, can_start: bool) -> IdleInterval:
        since = self.since if key == self.key else None
        if since is None and can_start:
            since = now
        return IdleInterval(key, since)
