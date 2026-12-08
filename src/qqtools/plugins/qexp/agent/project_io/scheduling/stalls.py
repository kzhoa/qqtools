"""Bounded observations of consecutive scheduler yields at one logical position."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any

SCAN_YIELD_REQUEST_ENV = "QEXP_PROJECT_IO_SCAN_YIELD_REQUEST"

SCAN_OPERATIONS = frozenset(
    {"scheduler_observe", "scheduler_primary_probe", "scheduler_quiescence_probe", "idle_job_probe"}
)


@dataclass(frozen=True, slots=True)
class ScanYield:
    scope: str
    stage: str
    catalog_page: int
    partition: str | None
    after_name: str | None
    source_revision: int | None
    completed_routes: int
    dependency_task: str | None
    dependency_revision: int | None
    dependency_offset: int
    elapsed_ms: int = field(compare=False)
    operations: int = field(compare=False)

    def __post_init__(self) -> None:
        if self.scope not in ("home", "shared") or self.stage not in (
            "traversal",
            "classification",
            "dependency",
            "verification",
        ):
            raise ValueError("invalid ready scan location")
        for value in (self.partition, self.after_name, self.dependency_task):
            if value is not None and (not isinstance(value, str) or len(value) > 256):
                raise ValueError("invalid ready scan identifier")
        for value in (
            self.catalog_page,
            self.completed_routes,
            self.dependency_offset,
            self.elapsed_ms,
            self.operations,
        ):
            if type(value) is not int or value < 0:
                raise ValueError("invalid ready scan counter")
        for value in (self.source_revision, self.dependency_revision):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("invalid ready scan revision")
        if self.completed_routes > 3:
            raise ValueError("invalid ready scan route completion")


class ScanStalls:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._recent = OrderedDict()
        self._warnings = []
        self._last_warning = OrderedDict()

    def observe(self, request, sample: ScanYield | None) -> None:
        if request.operation_kind not in SCAN_OPERATIONS:
            return
        lane = request.parameters.get("lane", "all")
        role = request.parameters.get(
            "admission_role", "primary" if request.operation_kind == "scheduler_primary_probe" else "all"
        )
        key = (request.project_id, request.operation_kind, lane, role)
        with self._lock:
            previous = self._recent.pop(key, None)
            if sample is None:
                return
            identity = (
                request.executor_epoch,
                request.registration_generation,
                request.registry_revision,
                sample,
            )
            count = previous[1] + 1 if previous and previous[0] == identity else 1
            record = {
                "project_id": request.project_id,
                "operation": request.operation_kind,
                "lane": lane,
                "role": role,
                **asdict(sample),
            }
            self._recent[key] = (identity, count, record)
            if len(self._recent) > 256:
                self._recent.popitem(last=False)
            now = time.monotonic()
            if count >= 3 and now - self._last_warning.get(key, float("-inf")) >= 60:
                self._last_warning[key] = now
                self._last_warning.move_to_end(key)
                if len(self._last_warning) > 256:
                    self._last_warning.popitem(last=False)
                self._warnings.append(record)
                del self._warnings[:-32]

    def active(self) -> list[dict[str, Any]]:
        with self._lock:
            return [record for _, count, record in self._recent.values() if count >= 3][-32:]

    def take_warnings(self) -> list[dict[str, Any]]:
        with self._lock:
            warnings, self._warnings = self._warnings, []
            return warnings
