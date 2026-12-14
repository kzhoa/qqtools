"""Unit tests for pure ProjectIO driver request-progress decisions."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.project_io.drivers.request_decisions import (
    RequestProgress,
    RequestProgressFacts,
    decide_request_progress,
)

REQUEST_DECISIONS_PATH = (
    Path(__file__).parents[3]
    / "src"
    / "qqtools"
    / "plugins"
    / "qexp"
    / "agent"
    / "project_io"
    / "drivers"
    / "request_decisions.py"
)


def test_request_decisions_module_has_zero_side_effect_imports() -> None:
    tree = ast.parse(REQUEST_DECISIONS_PATH.read_text(encoding="utf-8"), filename=str(REQUEST_DECISIONS_PATH))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                imported.append(f"{'.' * node.level}{node.module or ''}")
            elif node.module:
                imported.append(node.module)
    assert set(imported) <= {"__future__", "dataclasses", "enum"}


def test_request_progress_facts_is_frozen() -> None:
    facts = RequestProgressFacts(has_unresolved_request=False)
    with pytest.raises(FrozenInstanceError):
        facts.has_unresolved_request = True  # type: ignore[misc]


def test_candidate_request_offer_and_defer_branches() -> None:
    assert decide_request_progress(RequestProgressFacts(has_unresolved_request=False)) == RequestProgress.OFFER_NEW
    assert (
        decide_request_progress(RequestProgressFacts(has_unresolved_request=False, binding_is_current=False))
        == RequestProgress.DEFER
    )
    assert (
        decide_request_progress(RequestProgressFacts(has_unresolved_request=False, already_processed=True))
        == RequestProgress.DEFER
    )
    assert (
        decide_request_progress(RequestProgressFacts(has_unresolved_request=False, can_start=False))
        == RequestProgress.DEFER
    )
    assert (
        decide_request_progress(RequestProgressFacts(has_unresolved_request=False, retry_is_due=False))
        == RequestProgress.DEFER
    )
    assert (
        decide_request_progress(RequestProgressFacts(has_unresolved_request=False, ledger_is_due=False))
        == RequestProgress.DEFER
    )


def test_unresolved_stale_and_retryable_defer_branches() -> None:
    assert (
        decide_request_progress(RequestProgressFacts(has_unresolved_request=True, binding_is_current=False))
        == RequestProgress.RESOLVE_STALE
    )
    assert (
        decide_request_progress(RequestProgressFacts(has_unresolved_request=True, request_matches=False))
        == RequestProgress.RESOLVE_STALE
    )
    assert (
        decide_request_progress(
            RequestProgressFacts(
                has_unresolved_request=True,
                binding_is_current=False,
                defer_retryable_stale=True,
            )
        )
        == RequestProgress.DEFER
    )
    assert (
        decide_request_progress(
            RequestProgressFacts(
                has_unresolved_request=True,
                request_matches=False,
                defer_retryable_stale=True,
            )
        )
        == RequestProgress.DEFER
    )


def test_unresolved_running_and_start_existing_branches() -> None:
    assert (
        decide_request_progress(RequestProgressFacts(has_unresolved_request=True, process_running=True))
        == RequestProgress.DEFER
    )
    assert (
        decide_request_progress(
            RequestProgressFacts(
                has_unresolved_request=True,
                process_running=False,
                has_result=False,
                can_start=True,
                retry_is_due=True,
            )
        )
        == RequestProgress.START_EXISTING
    )
    assert (
        decide_request_progress(
            RequestProgressFacts(
                has_unresolved_request=True,
                has_result=False,
                can_start=True,
                retry_is_due=False,
            )
        )
        == RequestProgress.DEFER
    )
    assert (
        decide_request_progress(
            RequestProgressFacts(
                has_unresolved_request=True,
                has_result=False,
                can_start=False,
                retry_is_due=True,
            )
        )
        == RequestProgress.DEFER
    )


def test_unresolved_result_and_ambiguous_branches() -> None:
    assert (
        decide_request_progress(
            RequestProgressFacts(
                has_unresolved_request=True,
                has_result=True,
                result_status="outcome_unknown",
                ambiguous_resolves_as_stale=True,
            )
        )
        == RequestProgress.RESOLVE_STALE
    )
    assert (
        decide_request_progress(
            RequestProgressFacts(
                has_unresolved_request=True,
                has_result=True,
                result_status="outcome_unknown",
                ambiguous_resets_for_retry=True,
            )
        )
        == RequestProgress.RETRY_EXACT
    )
    assert (
        decide_request_progress(
            RequestProgressFacts(
                has_unresolved_request=True,
                has_result=True,
                result_status="outcome_unknown",
                ambiguous_consumes=True,
            )
        )
        == RequestProgress.CONSUME_CURRENT
    )
    assert (
        decide_request_progress(
            RequestProgressFacts(
                has_unresolved_request=True,
                has_result=True,
                result_status="outcome_unknown",
            )
        )
        == RequestProgress.RETAIN_AMBIGUOUS
    )
    for status in ("completed", "failed", "fenced", "retryable_error"):
        assert (
            decide_request_progress(
                RequestProgressFacts(
                    has_unresolved_request=True,
                    has_result=True,
                    result_status=status,
                )
            )
            == RequestProgress.CONSUME_CURRENT
        )
