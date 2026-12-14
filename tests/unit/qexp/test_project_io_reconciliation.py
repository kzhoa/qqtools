"""Unit tests for pure Project I/O reconciliation decisions."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.project_io.execution.reconciliation import (
    ReconciliationAction,
    ReconciliationFacts,
    can_accept_pool_ack,
    decide_archive_reconciliation,
    decide_pool_ack_reconciliation,
    decide_pool_worker_reconciliation,
    decide_process_reconciliation,
)

_PROJECT_ROOT = Path(__file__).parents[3]
_RECONCILIATION_PATH = _PROJECT_ROOT / "src/qqtools/plugins/qexp/agent/project_io/execution/reconciliation.py"
_EPOCH = "e" * 32
_OLD_EPOCH = "f" * 32


def test_reconciliation_module_has_zero_os_fs_clock_pool_or_handler_imports() -> None:
    tree = ast.parse(_RECONCILIATION_PATH.read_text(encoding="utf-8"), filename=str(_RECONCILIATION_PATH))
    forbidden_roots = {
        "os",
        "time",
        "pathlib",
        "socket",
        "subprocess",
        "shutil",
        "fcntl",
        "signal",
        "pool",
        "transport",
        "executor",
        "operations",
        "handlers",
    }
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in forbidden_roots:
                    imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            parts = [part for part in module.split(".") if part]
            if any(part in forbidden_roots for part in parts):
                imported.append(module)
    assert imported == []


def test_pool_worker_reconciliation_branches() -> None:
    keep = decide_pool_worker_reconciliation(
        ReconciliationFacts(
            executor_epoch=_EPOCH,
            epoch_active=True,
            worker_epoch=_EPOCH,
            worker_has_request_id=True,
            owns_pool_process=True,
        )
    )
    assert keep.action is ReconciliationAction.KEEP_WORKER

    idle_keep = decide_pool_worker_reconciliation(
        ReconciliationFacts(
            executor_epoch=_EPOCH,
            epoch_active=True,
            worker_epoch=_EPOCH,
            worker_has_request_id=False,
            owns_pool_process=False,
        )
    )
    assert idle_keep.action is ReconciliationAction.KEEP_WORKER

    inactive = decide_pool_worker_reconciliation(
        ReconciliationFacts(
            executor_epoch=_EPOCH,
            epoch_active=False,
            worker_epoch=_EPOCH,
            worker_has_request_id=True,
            owns_pool_process=True,
        )
    )
    assert inactive.action is ReconciliationAction.CLOSE_WORKER_CHANNEL
    assert inactive.close_worker_channel is True
    assert inactive.invalidation_reason == "executor_epoch_changed"

    stale_epoch = decide_pool_worker_reconciliation(
        ReconciliationFacts(
            executor_epoch=_EPOCH,
            epoch_active=True,
            worker_epoch=_OLD_EPOCH,
            worker_has_request_id=True,
            owns_pool_process=True,
        )
    )
    assert stale_epoch.action is ReconciliationAction.CLOSE_WORKER_CHANNEL

    unowned = decide_pool_worker_reconciliation(
        ReconciliationFacts(
            executor_epoch=_EPOCH,
            epoch_active=True,
            worker_epoch=_EPOCH,
            worker_has_request_id=True,
            owns_pool_process=False,
        )
    )
    assert unowned.action is ReconciliationAction.ABANDON_WORKER


def test_pool_ack_reconciliation_branches() -> None:
    base_valid = ReconciliationFacts(
        executor_epoch=_EPOCH,
        epoch_active=True,
        request_executor_epoch=_EPOCH,
        process_state="running",
        result_matches_request=True,
        worker_epoch=_EPOCH,
        worker_ack=True,
        has_fresh_result=True,
        fresh_result_status="completed",
        has_extra_ack=False,
    )
    assert can_accept_pool_ack(base_valid) is True
    assert decide_pool_ack_reconciliation(base_valid).action is ReconciliationAction.SETTLE_WORKER

    assert (
        decide_pool_ack_reconciliation(
            ReconciliationFacts(worker_ack=False, has_fresh_result=True, fresh_result_status="completed")
        ).action
        is ReconciliationAction.ABANDON_WORKER
    )
    assert (
        decide_pool_ack_reconciliation(
            ReconciliationFacts(worker_ack=None, has_fresh_result=True, fresh_result_status="retryable_error")
        ).action
        is ReconciliationAction.ABANDON_WORKER
    )

    wait_no_result = decide_pool_ack_reconciliation(ReconciliationFacts(worker_ack=None, has_fresh_result=False))
    assert wait_no_result.action is ReconciliationAction.WAIT_FOR_ACK
    assert wait_no_result.start_ack_deadline is False

    wait_start_deadline = decide_pool_ack_reconciliation(
        ReconciliationFacts(worker_ack=None, has_fresh_result=True, fresh_result_status="completed")
    )
    assert wait_start_deadline.action is ReconciliationAction.WAIT_FOR_ACK
    assert wait_start_deadline.start_ack_deadline is True

    wait_within_deadline = decide_pool_ack_reconciliation(
        ReconciliationFacts(
            worker_ack=None,
            has_fresh_result=True,
            fresh_result_status="completed",
            ack_deadline_set=True,
            ack_deadline_expired=False,
        )
    )
    assert wait_within_deadline.action is ReconciliationAction.WAIT_FOR_ACK
    assert wait_within_deadline.start_ack_deadline is False

    expired = decide_pool_ack_reconciliation(
        ReconciliationFacts(
            worker_ack=None,
            has_fresh_result=True,
            fresh_result_status="completed",
            ack_deadline_set=True,
            ack_deadline_expired=True,
        )
    )
    assert expired.action is ReconciliationAction.ABANDON_WORKER

    extra_ack = decide_pool_ack_reconciliation(
        ReconciliationFacts(
            executor_epoch=_EPOCH,
            epoch_active=True,
            request_executor_epoch=_EPOCH,
            process_state="running",
            result_matches_request=True,
            worker_epoch=_EPOCH,
            worker_ack=True,
            has_fresh_result=True,
            fresh_result_status="completed",
            has_extra_ack=True,
        )
    )
    assert extra_ack.action is ReconciliationAction.ABANDON_WORKER

    epoch_mismatch = ReconciliationFacts(
        executor_epoch=_EPOCH,
        epoch_active=True,
        request_executor_epoch=_OLD_EPOCH,
        process_state="running",
        result_matches_request=True,
        worker_epoch=_EPOCH,
        worker_ack=True,
        has_fresh_result=True,
        fresh_result_status="completed",
    )
    assert can_accept_pool_ack(epoch_mismatch) is False
    assert decide_pool_ack_reconciliation(epoch_mismatch).action is ReconciliationAction.ABANDON_WORKER


def test_process_reconciliation_live_and_unverified_branches() -> None:
    settled = decide_process_reconciliation(
        ReconciliationFacts(
            operation_kind="validate_binding",
            process_identity_state="live",
            process_state="running",
            worker_present=True,
            worker_settled=True,
        )
    )
    assert settled.action is ReconciliationAction.SETTLE_WORKER

    keep_running = decide_process_reconciliation(
        ReconciliationFacts(
            operation_kind="validate_binding",
            process_identity_state="live",
            process_state="running",
        )
    )
    assert keep_running.action is ReconciliationAction.KEEP_LIVE
    assert keep_running.updated_process_state is None

    recover_from_unverified = decide_process_reconciliation(
        ReconciliationFacts(
            operation_kind="validate_binding",
            process_identity_state="live",
            process_state="exit_unverified",
        )
    )
    assert recover_from_unverified.action is ReconciliationAction.KEEP_LIVE
    assert recover_from_unverified.updated_process_state == "running"

    mark_unverified = decide_process_reconciliation(
        ReconciliationFacts(
            operation_kind="validate_binding",
            process_identity_state="unverified",
            process_state="running",
            worker_present=True,
        )
    )
    assert mark_unverified.action is ReconciliationAction.MARK_EXIT_UNVERIFIED
    assert mark_unverified.close_worker_channel is True
    assert mark_unverified.worker_invalidation_reason == "worker_eof_or_exit"
    assert mark_unverified.updated_process_state == "exit_unverified"
    assert mark_unverified.invalidation_reason == "process_exit_unverified"

    preserve_stop_targeted = decide_process_reconciliation(
        ReconciliationFacts(
            operation_kind="validate_binding",
            process_identity_state="unverified",
            process_state="stop_targeted",
        )
    )
    assert preserve_stop_targeted.action is ReconciliationAction.MARK_EXIT_UNVERIFIED
    assert preserve_stop_targeted.updated_process_state is None


def test_process_reconciliation_exited_branches() -> None:
    existing_result = decide_process_reconciliation(
        ReconciliationFacts(
            operation_kind="scheduler_claim",
            process_identity_state="absent",
            process_state="running",
            has_result=True,
            worker_present=True,
        )
    )
    assert existing_result.action is ReconciliationAction.RETIRE_EXITED
    assert existing_result.close_worker_channel is True
    assert existing_result.worker_invalidation_reason == "worker_eof_or_exit"
    assert existing_result.synthesized_result_status is None
    assert existing_result.invalidation_reason is None

    mutating_exit = decide_process_reconciliation(
        ReconciliationFacts(
            operation_kind="scheduler_claim",
            process_identity_state="absent",
            process_state="running",
            has_result=False,
        )
    )
    assert mutating_exit.action is ReconciliationAction.RETIRE_EXITED
    assert mutating_exit.synthesized_result_status == "outcome_unknown"
    assert mutating_exit.synthesized_reason_code == "project_io_outcome_unknown"
    assert mutating_exit.invalidation_reason == "worker_exited_without_result"

    retryable_exit = decide_process_reconciliation(
        ReconciliationFacts(
            operation_kind="validate_binding",
            process_identity_state="absent",
            process_state="running",
            has_result=False,
        )
    )
    assert retryable_exit.action is ReconciliationAction.RETIRE_EXITED
    assert retryable_exit.synthesized_result_status == "retryable_error"
    assert retryable_exit.synthesized_reason_code == "project_io_worker_exited_without_result"
    assert retryable_exit.invalidation_reason == "worker_exited_without_result"

    with pytest.raises(ValueError, match="worker-exit recovery policy is missing"):
        decide_process_reconciliation(
            ReconciliationFacts(
                operation_kind="unknown_operation",
                process_identity_state="absent",
                process_state="running",
                has_result=False,
            )
        )

    with pytest.raises(ValueError, match="Unsupported process_identity_state"):
        decide_process_reconciliation(ReconciliationFacts(process_identity_state=None))


@pytest.mark.parametrize(
    "operation_kind",
    ["registration_renew", "activation_consumer_register", "activation_consumer_ack"],
)
def test_process_reconciliation_mutating_worker_absence_synthesizes_outcome_unknown(
    operation_kind: str,
) -> None:
    decision = decide_process_reconciliation(
        ReconciliationFacts(
            operation_kind=operation_kind,
            process_identity_state="absent",
            process_state="running",
            has_result=False,
        )
    )
    assert decision.action is ReconciliationAction.RETIRE_EXITED
    assert decision.synthesized_result_status == "outcome_unknown"
    assert decision.synthesized_reason_code == "project_io_outcome_unknown"
    assert decision.invalidation_reason == "worker_exited_without_result"


def test_archive_reconciliation_retain_replay_and_stale_branches() -> None:
    current_epoch = decide_archive_reconciliation(
        ReconciliationFacts(
            executor_epoch=_EPOCH,
            epoch_active=True,
            request_executor_epoch=_EPOCH,
            operation_kind="validate_binding",
            archived_resolution=None,
        )
    )
    assert current_epoch.action is ReconciliationAction.RETAIN_REQUEST

    stale_normal = decide_archive_reconciliation(
        ReconciliationFacts(
            executor_epoch=_EPOCH,
            epoch_active=True,
            request_executor_epoch=_OLD_EPOCH,
            operation_kind="validate_binding",
            archived_resolution=None,
        )
    )
    assert stale_normal.action is ReconciliationAction.ARCHIVE_STALE

    authority_ambiguous = decide_archive_reconciliation(
        ReconciliationFacts(
            executor_epoch=_EPOCH,
            epoch_active=True,
            request_executor_epoch=_OLD_EPOCH,
            operation_kind="authority_termination_commit",
            has_result=True,
            result_status="outcome_unknown",
            archived_resolution=None,
        )
    )
    assert authority_ambiguous.action is ReconciliationAction.RETAIN_REQUEST

    authority_completed = decide_archive_reconciliation(
        ReconciliationFacts(
            executor_epoch=_EPOCH,
            epoch_active=True,
            request_executor_epoch=_OLD_EPOCH,
            operation_kind="authority_termination_commit",
            has_result=True,
            result_status="completed",
            archived_resolution=None,
        )
    )
    assert authority_completed.action is ReconciliationAction.ARCHIVE_STALE

    claim_ambiguous = decide_archive_reconciliation(
        ReconciliationFacts(
            executor_epoch=_EPOCH,
            epoch_active=True,
            request_executor_epoch=_OLD_EPOCH,
            operation_kind="scheduler_claim",
            archived_resolution=None,
            offer_classification="missing",
        )
    )
    assert claim_ambiguous.action is ReconciliationAction.RETAIN_REQUEST

    claim_converged = decide_archive_reconciliation(
        ReconciliationFacts(
            executor_epoch=_EPOCH,
            epoch_active=True,
            request_executor_epoch=_OLD_EPOCH,
            operation_kind="scheduler_claim",
            archived_resolution=None,
            offer_classification="matching_active",
        )
    )
    assert claim_converged.action is ReconciliationAction.ARCHIVE_STALE

    exact_replay = decide_archive_reconciliation(
        ReconciliationFacts(
            executor_epoch=_EPOCH,
            epoch_active=True,
            request_executor_epoch=_EPOCH,
            operation_kind="validate_binding",
            archived_resolution="consumed",
        )
    )
    assert exact_replay.action is ReconciliationAction.RETAIN_REQUEST

    reclaim_inactive = decide_archive_reconciliation(
        ReconciliationFacts(
            executor_epoch=_EPOCH,
            epoch_active=False,
            request_executor_epoch=_EPOCH,
            operation_kind="validate_binding",
            archived_resolution="consumed",
        )
    )
    assert reclaim_inactive.action is ReconciliationAction.RECLAIM_ARCHIVED

    reclaim_stale_archive = decide_archive_reconciliation(
        ReconciliationFacts(
            executor_epoch=_EPOCH,
            epoch_active=True,
            request_executor_epoch=_EPOCH,
            operation_kind="validate_binding",
            archived_resolution="stale",
        )
    )
    assert reclaim_stale_archive.action is ReconciliationAction.RECLAIM_ARCHIVED
