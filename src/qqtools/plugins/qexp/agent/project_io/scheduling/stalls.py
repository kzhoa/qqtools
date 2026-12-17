"""Bounded observations of consecutive scheduler yields at one logical position."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ....runtime.work_budget import SliceBudget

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


def _scan_identifier(value: object) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return value if len(value) <= 256 else hashlib.sha256(value.encode()).hexdigest()


def _counter(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def ranked_scan_yield(evidence: Mapping[str, Any], budget: SliceBudget, lane: str) -> ScanYield:
    """Describe the next ranked position without retaining bucket caches or slice costs."""
    state = evidence.get("probe_state") or {}
    continuation = evidence.get("continuation") or state.get("continuation") or {}
    pinned = continuation.get("pinned_witness") or {}
    cursor = continuation.get("cursor", continuation) or {}
    lane = continuation.get("lane") or lane
    gather = (cursor.get("gather_dep_progress") or {}) if budget.yield_stage == "gather" else {}
    task = gather.get("task_id") or cursor.get("dependency_task_id")
    offset = gather.get("dep_index", cursor.get("dependency_after_index"))
    after = cursor.get("after_task_id")
    if task:
        stage, phase = "dependency", "gather" if gather else "dependency"
    elif cursor.get("witness_phase") in ("pre", "post"):
        stage, phase = "verification", cursor["witness_phase"]
        after = cursor.get("witness_after_owner")
    elif not cursor or cursor.get("restart"):
        stage, phase = "traversal", "restart"
    elif cursor.get("discovery_after_owner") is not None or (not after and not cursor.get("discovery_done")):
        stage, phase = "traversal", "discovery"
        after = cursor.get("discovery_after_owner")
    else:
        stage, phase = "classification", "classification"

    # Only progress and validity fields identify the position. In particular,
    # discovered bucket metadata and witness_parts may be trimmed between slices.
    position = {key: value for key, value in cursor.items() if key not in {"discovered_buckets", "witness_parts"}}
    position["pinned_witness"] = pinned
    for key in ("visible_capacity", "free_capacity", "group_usage_digest"):
        if key in state:
            position[key] = state[key]
    digest = hashlib.sha256(json.dumps(position, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    revision = cursor.get("index_revision", pinned.get("index_revision"))
    if revision is None:
        revision = (evidence.get("source_revisions") or {}).get("ready_v3_index")
    return ScanYield(
        scope="shared",
        stage=stage,
        catalog_page=0,
        partition=f"ranked:{lane}:{phase}:{digest}",
        after_name=_scan_identifier(after),
        source_revision=_counter(revision),
        completed_routes=int(lane == "cpu" and bool(pinned)),
        dependency_task=_scan_identifier(task),
        dependency_revision=_counter(gather.get("task_revision")),
        dependency_offset=_counter(offset) or 0,
        elapsed_ms=budget.elapsed_ms,
        operations=budget.operations_used,
    )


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
