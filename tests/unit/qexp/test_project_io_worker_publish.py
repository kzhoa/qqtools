"""Direct unit tests for pure Project I/O result-publish decision logic."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.agent.project_io import worker as project_io_worker
from qqtools.plugins.qexp.agent.project_io.execution.publish_decision import (
    PublishDecision,
    PublishDecisionFacts,
    classify_publish_decision,
)

_PROJECT_ROOT = Path(__file__).parents[3]
_PUBLISH_DECISION_PATH = _PROJECT_ROOT / "src/qqtools/plugins/qexp/agent/project_io/execution/publish_decision.py"


def _make_facts(**overrides: object) -> PublishDecisionFacts:
    base = PublishDecisionFacts(
        request="req-1",
        current_request="req-1",
        current_process_request="req-1",
        process_pid=101,
        current_process_pid=101,
        process_start_time_ticks=202,
        current_process_start_time_ticks=202,
        current_process_state="running",
        request_runtime_id="rt-1",
        request_executor_epoch="epoch-1",
        request_operation_kind="scheduler_claim",
        epoch_active=True,
        epoch_runtime_id="rt-1",
        epoch_executor_epoch="epoch-1",
        status="ok",
        reason_code=None,
        spec_present=True,
        spec_mutating=True,
        spec_epoch_fence_policy="default",
        spec_supersedes_outcome_unknown=False,
        spec_outcome_unknown_reason="project_io_outcome_unknown",
    )
    return replace(base, **overrides)


def test_publish_decision_module_is_pure_and_types_are_frozen() -> None:
    tree = ast.parse(_PUBLISH_DECISION_PATH.read_text(encoding="utf-8"), filename=str(_PUBLISH_DECISION_PATH))
    forbidden = {
        "os",
        "pathlib",
        "time",
        "datetime",
        "fcntl",
        "threading",
        "handlers",
        "operations",
        "fence",
        "locks",
        "store",
        "records",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(part in forbidden for part in alias.name.split(".")), alias.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert not any(part in forbidden for part in module.split(".")), module

    facts = _make_facts()
    with pytest.raises(FrozenInstanceError):
        facts.status = "error"  # type: ignore[misc]

    decision = classify_publish_decision(facts)
    with pytest.raises(FrozenInstanceError):
        decision.action = "abort"  # type: ignore[misc]


@pytest.mark.parametrize(
    "overrides",
    [
        {"current_request": "req-other"},
        {"current_request": None},
        {"current_process_request": "req-other"},
        {"current_process_pid": 999},
        {"current_process_start_time_ticks": 999},
        {"current_process_state": "exited"},
        {"current_process_state": "completed"},
        {"epoch_runtime_id": "rt-other"},
    ],
)
def test_classify_publish_decision_aborts_on_identity_or_state_mismatch(overrides: dict[str, object]) -> None:
    decision = classify_publish_decision(_make_facts(**overrides))
    assert decision == PublishDecision(
        action="abort",
        status="ok",
        reason_code=None,
        clear_evidence=False,
    )


@pytest.mark.parametrize("state", ["running", "stop_targeted", "exit_unverified"])
def test_classify_publish_decision_allows_active_process_states(state: str) -> None:
    decision = classify_publish_decision(_make_facts(current_process_state=state))
    assert decision == PublishDecision(
        action="write",
        status="ok",
        reason_code=None,
        clear_evidence=False,
    )


def test_classify_publish_decision_claim_replay_bypasses_epoch_mismatch() -> None:
    decision = classify_publish_decision(
        _make_facts(
            epoch_executor_epoch="epoch-2",
            reconcile_fenced_claim=True,
            spec_epoch_fence_policy="reconcile_completed_claim",
        )
    )
    assert decision == PublishDecision(
        action="write",
        status="ok",
        reason_code=None,
        clear_evidence=False,
    )


def test_classify_publish_decision_claim_replay_requires_active_epoch() -> None:
    decision = classify_publish_decision(
        _make_facts(
            epoch_active=False,
            reconcile_fenced_claim=True,
            spec_epoch_fence_policy="reconcile_completed_claim",
        )
    )
    assert decision == PublishDecision(
        action="write",
        status="fenced",
        reason_code="project_io_executor_epoch_fenced",
        clear_evidence=True,
    )


@pytest.mark.parametrize(
    ("operation_kind", "flag"),
    [
        ("authority_orphan_recovery", "reconcile_authority_orphan_recovery"),
        ("authority_termination_commit", "reconcile_authority_termination_commit"),
        ("authority_terminal_publish", "reconcile_authority_terminal_publish"),
    ],
)
def test_classify_publish_decision_replay_supersedes_bypasses_epoch_mismatch(
    operation_kind: str,
    flag: str,
) -> None:
    decision = classify_publish_decision(
        _make_facts(
            request_operation_kind=operation_kind,
            epoch_executor_epoch="epoch-2",
            reconciliation_epoch="epoch-2",
            spec_supersedes_outcome_unknown=True,
            **{flag: True},
        )
    )
    assert decision == PublishDecision(
        action="write",
        status="ok",
        reason_code=None,
        clear_evidence=False,
    )


def test_classify_publish_decision_replay_supersedes_requires_matching_reconciliation_epoch() -> None:
    decision = classify_publish_decision(
        _make_facts(
            request_operation_kind="authority_terminal_publish",
            epoch_executor_epoch="epoch-2",
            reconciliation_epoch="epoch-other",
            spec_supersedes_outcome_unknown=True,
            reconcile_authority_terminal_publish=True,
        )
    )
    assert decision == PublishDecision(
        action="write",
        status="fenced",
        reason_code="project_io_executor_epoch_fenced",
        clear_evidence=True,
    )


def test_classify_publish_decision_downgrades_mutating_shared_write_to_outcome_unknown() -> None:
    decision = classify_publish_decision(
        _make_facts(
            epoch_active=False,
            shared_write_possible=True,
            spec_mutating=True,
            spec_outcome_unknown_reason="custom_unknown_reason",
        )
    )
    assert decision == PublishDecision(
        action="write",
        status="outcome_unknown",
        reason_code="custom_unknown_reason",
        clear_evidence=True,
    )


@pytest.mark.parametrize("operation_kind", ["upgrade_service", "submission_control_service"])
@pytest.mark.parametrize(
    "epoch_overrides",
    [
        {"epoch_active": False},
        {"epoch_executor_epoch": "epoch-2"},
    ],
)
def test_classify_publish_decision_mutating_services_epoch_fenced_with_shared_write_possible(
    operation_kind: str,
    epoch_overrides: dict[str, object],
) -> None:
    decision = classify_publish_decision(
        _make_facts(
            request_operation_kind=operation_kind,
            shared_write_possible=True,
            spec_mutating=True,
            **epoch_overrides,
        )
    )
    assert decision == PublishDecision(
        action="write",
        status="outcome_unknown",
        reason_code="project_io_outcome_unknown",
        clear_evidence=True,
    )


def test_classify_publish_decision_reconcile_completed_claim_fences_before_cursor_commit() -> None:
    fenced = classify_publish_decision(
        _make_facts(
            epoch_executor_epoch="epoch-2",
            shared_write_possible=True,
            spec_mutating=True,
            spec_epoch_fence_policy="reconcile_completed_claim",
            fence_substage="before_cursor_commit",
        )
    )
    assert fenced == PublishDecision(
        action="write",
        status="fenced",
        reason_code="project_io_executor_epoch_fenced",
        clear_evidence=True,
    )

    unknown = classify_publish_decision(
        _make_facts(
            epoch_executor_epoch="epoch-2",
            shared_write_possible=True,
            spec_mutating=True,
            spec_epoch_fence_policy="reconcile_completed_claim",
            fence_substage="cursor_commit_started",
        )
    )
    assert unknown == PublishDecision(
        action="write",
        status="outcome_unknown",
        reason_code="project_io_outcome_unknown",
        clear_evidence=True,
    )


def test_classify_publish_decision_preserves_outcome_unknown_without_clearing_evidence() -> None:
    decision = classify_publish_decision(
        _make_facts(
            epoch_active=False,
            status="outcome_unknown",
            reason_code="handler_unknown",
        )
    )
    assert decision == PublishDecision(
        action="write",
        status="outcome_unknown",
        reason_code="handler_unknown",
        clear_evidence=False,
    )


def test_classify_publish_decision_normalizes_fenced_status() -> None:
    decision = classify_publish_decision(
        _make_facts(
            status="fenced",
            reason_code="some_other_reason",
        )
    )
    assert decision == PublishDecision(
        action="write",
        status="fenced",
        reason_code="project_io_executor_epoch_fenced",
        clear_evidence=True,
    )


def test_classify_publish_decision_existing_result_handling() -> None:
    mismatch = classify_publish_decision(
        _make_facts(
            has_existing=True,
            existing_request="req-other",
            existing_status="ok",
        )
    )
    assert mismatch.action == "abort"

    keep = classify_publish_decision(
        _make_facts(
            has_existing=True,
            existing_request="req-1",
            existing_status="outcome_unknown",
        )
    )
    assert keep == PublishDecision(
        action="keep_existing",
        status="ok",
        reason_code=None,
        clear_evidence=False,
    )

    keep_ok_even_with_flag = classify_publish_decision(
        _make_facts(
            has_existing=True,
            existing_request="req-1",
            existing_status="ok",
            reconcile_authority_terminal_publish=True,
        )
    )
    assert keep_ok_even_with_flag.action == "keep_existing"


@pytest.mark.parametrize(
    "flag",
    [
        "reconcile_authority_orphan_recovery",
        "reconcile_authority_termination_commit",
        "reconcile_authority_terminal_publish",
    ],
)
@pytest.mark.parametrize("existing_status", ["outcome_unknown", "retryable_error"])
def test_classify_publish_decision_authority_reconcile_supersedes_existing_terminal_retryable_or_unknown(
    flag: str,
    existing_status: str,
) -> None:
    decision = classify_publish_decision(
        _make_facts(
            has_existing=True,
            existing_request="req-1",
            existing_status=existing_status,
            **{flag: True},
        )
    )
    assert decision == PublishDecision(
        action="write",
        status="ok",
        reason_code=None,
        clear_evidence=False,
    )


@pytest.mark.parametrize(
    "mismatch",
    [
        "current_request",
        "process_request",
        "process_pid",
        "process_start_time_ticks",
        "process_state",
        "epoch_runtime_id",
    ],
)
def test_publish_result_aborts_on_identity_mismatch_without_reading_result_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mismatch: str,
) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    request_id = "0" * 32
    result_path = results_dir / f"{request_id}.json"
    result_path.write_text("{corrupted json", encoding="utf-8")

    request = SimpleNamespace(
        request_id=request_id,
        operation_kind="scheduler_claim",
        runtime_id="rt-1",
        executor_epoch="epoch-1",
    )
    process = SimpleNamespace(pid=101, start_time_ticks=202)
    current_request = request if mismatch != "current_request" else SimpleNamespace(request_id="1" * 32)
    current_process = SimpleNamespace(
        request=request if mismatch != "process_request" else SimpleNamespace(request_id="1" * 32),
        pid=101 if mismatch != "process_pid" else 999,
        start_time_ticks=202 if mismatch != "process_start_time_ticks" else 999,
        state="running" if mismatch != "process_state" else "exited",
    )
    epoch = SimpleNamespace(
        active=True,
        runtime_id="rt-1" if mismatch != "epoch_runtime_id" else "rt-other",
        executor_epoch="epoch-1",
    )

    monkeypatch.setattr(project_io_worker, "read_request", lambda _paths, _req_id: current_request)
    monkeypatch.setattr(project_io_worker, "read_process", lambda _paths, _req_id: current_process)
    monkeypatch.setattr(project_io_worker, "read_epoch", lambda _paths: epoch)

    def _fail_if_read(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("result_path must not be read on identity/process/epoch mismatch")

    monkeypatch.setattr(project_io_worker, "read_json_limited", _fail_if_read)

    paths = {
        "project_io_lock": tmp_path / "project_io.lock",
        "project_io_results": results_dir,
    }
    published = project_io_worker._publish_result(
        tmp_path,
        paths,
        request,  # type: ignore[arg-type]
        process,  # type: ignore[arg-type]
        "completed",
        None,
        {},
    )
    assert published is False
