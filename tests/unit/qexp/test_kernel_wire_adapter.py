"""Unit tests for Wave 3 Card C2 Project-I/O L0 queue wire adapter."""

from __future__ import annotations

import uuid
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from qqtools.plugins.qexp.agent.project_io.protocol.queue_adapter import (
    freeze_mapping,
    request_continuation,
    request_to_selection_context,
    selection_result_to_project_io_result,
    selection_result_to_wire,
    unfreeze_mapping,
    wire_to_selection_result,
)
from qqtools.plugins.qexp.agent.project_io.protocol.records import (
    PROJECT_IO_MAX_RECORD_BYTES,
    PROJECT_IO_PROTOCOL_VERSION,
    ProjectIORequest,
    ProjectIOResult,
)
from qqtools.plugins.qexp.agent.project_io.scheduling.stalls import ScanYield
from qqtools.plugins.qexp.runtime.queue_contracts import (
    BudgetExhausted,
    Candidate,
    Exhausted,
    NoFreeCapacity,
    RepairRequired,
    RepairScope,
    Selected,
    SelectionResult,
    SliceBudget,
    Unresolved,
)


def _observe_request(
    tmp_path: Path,
    *,
    lane: str = "gpu",
    admission_role: str = "primary",
    parameters_extra: dict[str, Any] | None = None,
) -> ProjectIORequest:
    shared_root = (tmp_path / ".qexp").resolve()
    shared_root.mkdir(parents=True, exist_ok=True)
    params: dict[str, Any] = {
        "machine_name": "g1",
        "lane": lane,
        "admission_role": admission_role,
    }
    if parameters_extra:
        params.update(parameters_extra)
    return ProjectIORequest(
        protocol_version=PROJECT_IO_PROTOCOL_VERSION,
        runtime_id="a" * 64,
        executor_epoch="b" * 32,
        request_id=uuid.uuid4().hex,
        operation_kind="scheduler_observe",
        project_id="proj-1",
        canonical_shared_root=str(shared_root),
        registration_generation="gen-1",
        registry_revision=0,
        source_revisions={},
        provisional_offer_id=None,
        prepared_at="2026-12-14T00:00:00Z",
        parameters=params,
    )


def _sample_candidate(*, lane: str = "gpu", admission_role: str = "primary") -> Candidate:
    return Candidate(
        task_id="task-1",
        task_revision=2,
        ready_generation=5,
        lane=lane,  # type: ignore[arg-type]
        admission_role=admission_role,  # type: ignore[arg-type]
        requested_gpus=1 if lane == "gpu" else 0,
        requested_cpus=0 if lane == "gpu" else 4,
        group_name="grp-a",
        group_dispatch_epoch=3,
        group_worker_set_epoch=4,
        worker_state_epoch=5,
        worker_scheduling_role=admission_role,
        gpu_limit_gpus=2,
        attempt_number=1,
        attempt_id="task-1-attempt-1",
        fencing_token=7,
    )


def _sample_queue_evidence(*, kind: str = "ready_v3_bucket_entry") -> MappingProxyType[str, Any]:
    if kind == "ready_v3_bucket_entry":
        return freeze_mapping(
            {
                "scheduling_model": "ranked_queue_v1",
                "kind": "ready_v3_bucket_entry",
                "queue_rank": 100,
                "bucket_key": "grp-a/all.gpu.1",
                "bucket_revision": 4,
                "group_revision": 9,
            }
        )
    return freeze_mapping(
        {
            "scheduling_model": "ranked_queue_v1",
            "kind": "active_gather_target",
            "queue_rank": 50,
            "gather_id": "gather-1",
            "gather_generation": 2,
            "group_revision": 9,
        }
    )


def test_request_to_selection_context_and_continuation_with_compat_0037(tmp_path: Path) -> None:
    req = _observe_request(
        tmp_path,
        lane="gpu",
        admission_role="borrow",
        parameters_extra={
            "free_capacity": 3,
            "group_gpu_usage": freeze_mapping({"grp-a": 1, "grp-b": 2}),
            "ranked_continuation": freeze_mapping({"after_rank": 100, "tags": ("a", "b")}),
            "cursor_namespace": "scheduler-proj-1-borrow-gpu",
        },
    )
    budget = SliceBudget(max_buckets=8, max_pages=16, max_entries=64, max_bytes=4096)
    ctx = request_to_selection_context(req, slice_budget=budget)
    assert ctx.machine_name == "g1"
    assert ctx.lane == "gpu"
    assert ctx.admission_role == "borrow"
    assert ctx.binding_generation == "gen-1"
    assert ctx.free_capacity == 3
    assert isinstance(ctx.group_gpu_usage, MappingProxyType)
    assert dict(ctx.group_gpu_usage) == {"grp-a": 1, "grp-b": 2}
    assert ctx.slice_budget == budget

    cont = request_continuation(req)
    assert isinstance(cont, MappingProxyType)
    assert cont["after_rank"] == 100
    assert cont["tags"] == ("a", "b")

    req_default_cap = _observe_request(tmp_path)
    ctx_default = request_to_selection_context(req_default_cap)
    assert ctx_default.free_capacity == 4096
    assert request_continuation(req_default_cap) is None


@pytest.mark.parametrize(
    ("reason", "result"),
    [
        (
            "candidate_ready",
            SelectionResult(
                outcome=Selected(
                    candidate=_sample_candidate(),
                    queue_evidence=_sample_queue_evidence(),
                ),
                witness=freeze_mapping({"index_revision": 12, "owners": ["grp-a"]}),
            ),
        ),
        (
            "slice_exhausted",
            SelectionResult(
                outcome=BudgetExhausted(
                    next_continuation=freeze_mapping({"after_rank": 100, "after_task_id": "task-1"})
                ),
                witness=freeze_mapping({"index_revision": 12}),
            ),
        ),
        (
            "no_candidate",
            SelectionResult(
                outcome=Exhausted(),
                witness=freeze_mapping({"index_revision": 12, "is_empty": True}),
            ),
        ),
        (
            "no_free_capacity",
            SelectionResult(
                outcome=NoFreeCapacity(),
                witness=freeze_mapping({"index_revision": 12}),
            ),
        ),
        (
            "ready_index_inactive",
            SelectionResult(outcome=RepairRequired(scope=RepairScope.INDEX_REBUILD)),
        ),
        (
            "ready_v3_dirty",
            SelectionResult(outcome=RepairRequired(scope=RepairScope.DIRTY_RECOVERY)),
        ),
        (
            "candidate_unresolved",
            SelectionResult(outcome=Unresolved(reason="candidate_unresolved")),
        ),
    ],
)
def test_all_seven_observation_reasons_lossless_roundtrip(tmp_path: Path, reason: str, result: SelectionResult) -> None:
    req = _observe_request(tmp_path)
    wire_ev = selection_result_to_wire(result)
    assert wire_ev["reason"] == reason
    assert wire_ev["scheduling_model"] == "ranked_queue_v1"
    assert wire_ev["cursor"] is None

    pio_res = selection_result_to_project_io_result(req, result, completed_at="2026-12-14T00:00:01Z")
    envelope = pio_res.to_dict()
    reloaded = ProjectIOResult.from_dict(envelope)

    decoded_from_ev = wire_to_selection_result(wire_ev)
    decoded_from_res = wire_to_selection_result(reloaded)
    decoded_from_env = wire_to_selection_result(freeze_mapping(envelope))

    assert decoded_from_ev == result
    assert decoded_from_res == result
    assert decoded_from_env == result


def test_active_gather_target_candidate_roundtrip(tmp_path: Path) -> None:
    req = _observe_request(tmp_path, lane="cpu", admission_role="primary")
    result = SelectionResult(
        outcome=Selected(
            candidate=_sample_candidate(lane="cpu", admission_role="primary"),
            queue_evidence=_sample_queue_evidence(kind="active_gather_target"),
        )
    )
    pio_res = selection_result_to_project_io_result(req, result, completed_at="2026-12-14T00:00:01Z")
    decoded = wire_to_selection_result(pio_res)
    assert decoded == result
    assert isinstance(decoded.outcome, Selected)
    assert decoded.outcome.queue_evidence["kind"] == "active_gather_target"
    assert decoded.outcome.queue_evidence["gather_id"] == "gather-1"


def test_candidate_ready_and_compaction_needed_coexistence(tmp_path: Path) -> None:
    req = _observe_request(tmp_path)
    result = SelectionResult(
        outcome=Selected(
            candidate=_sample_candidate(),
            queue_evidence=_sample_queue_evidence(),
        ),
        witness=freeze_mapping({"index_revision": 7, "stale_entries": 3}),
        maintenance_hint=freeze_mapping({"compaction_needed": True}),
    )
    pio_res = selection_result_to_project_io_result(req, result, completed_at="2026-12-14T00:00:01Z")
    assert pio_res.evidence["reason"] == "candidate_ready"
    assert pio_res.evidence["outcome"] == "candidate"
    assert pio_res.evidence["witness"]["compaction_needed"] is True

    decoded = wire_to_selection_result(pio_res)
    assert isinstance(decoded.outcome, Selected)
    assert decoded.witness is not None
    assert decoded.witness["compaction_needed"] is True
    assert decoded.witness["stale_entries"] == 3
    assert decoded.maintenance_hint == MappingProxyType({"compaction_needed": True})

    # Even when witness is None, maintenance_hint compaction_needed=True survives L0 wire via witness.
    no_witness_result = SelectionResult(
        outcome=BudgetExhausted(next_continuation=freeze_mapping({"after_rank": 10})),
        witness=None,
        maintenance_hint=freeze_mapping({"compaction_needed": True}),
    )
    wire_ev = selection_result_to_wire(no_witness_result)
    assert wire_ev["reason"] == "slice_exhausted"
    assert wire_ev["witness"] == {"compaction_needed": True}
    decoded_no_witness = wire_to_selection_result(wire_ev)
    assert isinstance(decoded_no_witness.outcome, BudgetExhausted)
    assert decoded_no_witness.maintenance_hint == MappingProxyType({"compaction_needed": True})


def test_recursive_mapping_proxy_immutability(tmp_path: Path) -> None:
    req = _observe_request(
        tmp_path,
        parameters_extra={
            "group_gpu_usage": freeze_mapping({"grp-a": 1}),
            "ranked_continuation": freeze_mapping({"nested": {"k": [1, 2]}}),
        },
    )
    result = SelectionResult(
        outcome=Selected(
            candidate=_sample_candidate(),
            queue_evidence=_sample_queue_evidence(),
        ),
        witness=freeze_mapping({"nested": {"items": [1, 2]}}),
        maintenance_hint=freeze_mapping({"compaction_needed": True}),
    )
    pio_res = selection_result_to_project_io_result(req, result, completed_at="2026-12-14T00:00:01Z")
    decoded = wire_to_selection_result(pio_res)
    assert isinstance(decoded.outcome, Selected)
    assert isinstance(decoded.outcome.queue_evidence, MappingProxyType)
    assert isinstance(decoded.witness, MappingProxyType)
    assert isinstance(decoded.witness["nested"], MappingProxyType)
    assert decoded.witness["nested"]["items"] == (1, 2)
    assert isinstance(decoded.maintenance_hint, MappingProxyType)

    with pytest.raises(TypeError):
        decoded.outcome.queue_evidence["kind"] = "mutated"  # type: ignore[index]
    with pytest.raises(TypeError):
        decoded.witness["nested"]["items"] = (9,)  # type: ignore[index]
    with pytest.raises(TypeError):
        decoded.maintenance_hint["compaction_needed"] = False  # type: ignore[index]

    plain = unfreeze_mapping(decoded.witness)
    assert isinstance(plain, dict)
    assert isinstance(plain["nested"], dict)
    assert plain["nested"]["items"] == [1, 2]


@pytest.mark.parametrize(
    "bad_reason",
    ["empty", "dirty_recovery_required", "gather_auto_release", "unknown_reason", ""],
)
def test_rejects_unknown_observation_reasons(bad_reason: str) -> None:
    bad_evidence = {
        "scheduling_model": "ranked_queue_v1",
        "outcome": "none",
        "reason": bad_reason,
        "source_revisions": {},
        "candidate": None,
        "cursor": None,
        "continuation": None,
        "witness": None,
    }
    with pytest.raises(ValueError):
        wire_to_selection_result(bad_evidence)


def test_rejects_unknown_fields_bad_tokens_roles_offers_and_oversize(tmp_path: Path) -> None:
    req = _observe_request(tmp_path, lane="gpu", admission_role="primary")
    base_ev = selection_result_to_wire(
        SelectionResult(
            outcome=Selected(
                candidate=_sample_candidate(lane="gpu", admission_role="primary"),
                queue_evidence=_sample_queue_evidence(),
            )
        )
    )

    # Unknown top-level field
    with pytest.raises(ValueError):
        wire_to_selection_result({**base_ev, "extra": 1})

    # Non-null cursor
    with pytest.raises(ValueError):
        wire_to_selection_result({**base_ev, "cursor": {"pos": 1}})

    # Bad scheduling_model
    with pytest.raises(ValueError):
        wire_to_selection_result({**base_ev, "scheduling_model": "ranked_queue_v2"})

    # Unknown source_revisions key
    with pytest.raises(ValueError):
        wire_to_selection_result({**base_ev, "source_revisions": {"ready_index": 1}})

    # slice_exhausted without continuation
    with pytest.raises(ValueError):
        wire_to_selection_result({**base_ev, "outcome": "none", "reason": "slice_exhausted", "candidate": None})

    # no_candidate with unexpected continuation
    with pytest.raises(ValueError):
        wire_to_selection_result(
            {**base_ev, "outcome": "none", "reason": "no_candidate", "candidate": None, "continuation": {"x": 1}}
        )

    # Bad fencing_token / attempt_id / role mismatch
    bad_token = SelectionResult(
        outcome=Selected(
            candidate=Candidate(
                task_id="task-1",
                task_revision=1,
                ready_generation=1,
                lane="gpu",
                admission_role="primary",
                requested_gpus=1,
                fencing_token=None,
            ),
            queue_evidence=_sample_queue_evidence(),
        )
    )
    with pytest.raises(ValueError):
        selection_result_to_wire(bad_token)

    bad_attempt = SelectionResult(
        outcome=Selected(
            candidate=Candidate(
                task_id="task-1",
                task_revision=1,
                ready_generation=1,
                lane="gpu",
                admission_role="primary",
                requested_gpus=1,
                attempt_number=1,
                attempt_id="task-1-attempt-999",
                fencing_token=1,
            ),
            queue_evidence=_sample_queue_evidence(),
        )
    )
    with pytest.raises(ValueError):
        selection_result_to_wire(bad_attempt)

    # Candidate lane/role mismatch against request
    borrow_result = SelectionResult(
        outcome=Selected(
            candidate=_sample_candidate(lane="gpu", admission_role="borrow"),
            queue_evidence=_sample_queue_evidence(),
        )
    )
    with pytest.raises(ValueError):
        selection_result_to_project_io_result(req, borrow_result, completed_at="2026-12-14T00:00:01Z")

    # Unsupported Unresolved reason under L0
    with pytest.raises(ValueError):
        selection_result_to_wire(SelectionResult(outcome=Unresolved(reason="gather_auto_release")))

    # Oversized frame (>= 65,536 bytes) must be rejected, never truncated
    huge_witness = {"blob": "x" * PROJECT_IO_MAX_RECORD_BYTES}
    oversized = SelectionResult(
        outcome=Exhausted(),
        witness=freeze_mapping(huge_witness),
    )
    with pytest.raises(ValueError):
        selection_result_to_wire(oversized)
    with pytest.raises(ValueError):
        wire_to_selection_result(
            {
                "scheduling_model": "ranked_queue_v1",
                "outcome": "none",
                "reason": "no_candidate",
                "source_revisions": {},
                "candidate": None,
                "cursor": None,
                "continuation": None,
                "witness": huge_witness,
            }
        )


def test_grouped_candidate_with_none_gpu_limit_preserves_wire_key_and_roundtrips() -> None:
    candidate = Candidate(
        task_id="task-1",
        task_revision=2,
        ready_generation=5,
        lane="gpu",
        admission_role="borrow",
        requested_gpus=1,
        requested_cpus=0,
        group_name="grp-a",
        group_dispatch_epoch=3,
        group_worker_set_epoch=4,
        worker_state_epoch=5,
        worker_scheduling_role="borrow",
        gpu_limit_gpus=None,
        attempt_number=1,
        attempt_id="task-1-attempt-1",
        fencing_token=7,
    )
    result = SelectionResult(
        outcome=Selected(candidate=candidate, queue_evidence=_sample_queue_evidence()),
    )
    wire_ev = selection_result_to_wire(result)
    assert "gpu_limit_gpus" in wire_ev["candidate"]
    assert wire_ev["candidate"]["gpu_limit_gpus"] is None
    assert wire_to_selection_result(wire_ev) == result


def test_project_io_result_scan_yield_wire_roundtrip_and_rejects_unknown_fields(tmp_path: Path) -> None:
    req = _observe_request(tmp_path)
    sample = ScanYield("home", "dependency", 0, None, None, 0, 0, "task-child-1", 1, 1, 600, 3)
    evidence = selection_result_to_wire(
        SelectionResult(
            outcome=BudgetExhausted(
                next_continuation=freeze_mapping({"dependency_task_id": "task-child-1", "dependency_after_index": 1})
            )
        )
    )
    encoded = ProjectIOResult(req, "completed", None, "2026-12-14T00:00:01Z", evidence, scan_yield=sample).to_dict()
    decoded = ProjectIOResult.from_dict(encoded)
    assert decoded.scan_yield == sample
    assert decoded.scan_yield is not None
    assert decoded.scan_yield.elapsed_ms == sample.elapsed_ms

    encoded["project_io_result"]["scan_yield"]["unknown"] = "field"
    with pytest.raises(ValueError, match="unknown fields"):
        ProjectIOResult.from_dict(encoded)
