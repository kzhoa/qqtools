"""Direct unit tests for pure Project I/O claim eligibility and planning logic."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.project_io.drivers.claim_planning import (
    MAX_PENDING_CLAIM_OFFERS,
    ClaimPlan,
    ClaimPlanFacts,
    ClaimRejection,
    PendingClaimDecision,
    PendingClaimFacts,
    plan_claim,
    plan_pending_claim,
)

CLAIM_PLANNING_PATH = Path(__file__).parents[3] / "src/qqtools/plugins/qexp/agent/project_io/drivers/claim_planning.py"

FORBIDDEN_PURITY_MODULES = frozenset(
    {
        "os",
        "pathlib",
        "time",
        "datetime",
        "threading",
        "multiprocessing",
        "subprocess",
        "fcntl",
        "uuid",
        "shutil",
        "socket",
    }
)


def _gpu_facts(**overrides: object) -> ClaimPlanFacts:
    defaults: dict[str, object] = {
        "lane": "gpu",
        "admission_role": "primary",
        "requested_gpus": 2,
        "requested_cpus": 0,
        "allowed_gpu_ids": (0, 1, 2, 3),
        "reserved_gpu_ids": frozenset({1}),
        "remaining_cpu_slots": 4,
    }
    defaults.update(overrides)
    return ClaimPlanFacts(**defaults)  # type: ignore[arg-type]


def _cpu_facts(**overrides: object) -> ClaimPlanFacts:
    defaults: dict[str, object] = {
        "lane": "cpu",
        "admission_role": "primary",
        "requested_gpus": 0,
        "requested_cpus": 2,
        "allowed_gpu_ids": (),
        "reserved_gpu_ids": frozenset(),
        "remaining_cpu_slots": 4,
    }
    defaults.update(overrides)
    return ClaimPlanFacts(**defaults)  # type: ignore[arg-type]


def test_claim_planning_module_is_pure() -> None:
    tree = ast.parse(CLAIM_PLANNING_PATH.read_text(encoding="utf-8"), filename=str(CLAIM_PLANNING_PATH))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.append(node.module)
            if node.level > 0 and node.module:
                assert "runtime" not in node.module
                assert "executor" not in node.module
    for name in imported:
        top_level = name.split(".", 1)[0]
        assert top_level not in FORBIDDEN_PURITY_MODULES
        assert "runtime" not in name.split(".")
        assert "executor" not in name.split(".")


def test_claim_planning_dataclasses_are_frozen() -> None:
    facts = _gpu_facts()
    plan = plan_claim(facts)
    assert isinstance(plan, ClaimPlan)
    rejection = plan_claim(_gpu_facts(requested_gpus=0))
    assert isinstance(rejection, ClaimRejection)

    with pytest.raises(FrozenInstanceError):
        facts.requested_gpus = 1  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        plan.cpu_slots = 1  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        rejection.drop_observation = False  # type: ignore[misc]


def test_plan_claim_defers_blocked_at_pending_limit_or_duplicate_owner() -> None:
    at_limit = plan_claim(
        _gpu_facts(
            defer_request=True,
            pending_offer_count=MAX_PENDING_CLAIM_OFFERS,
            admission_role="borrow",
        )
    )
    assert at_limit == ClaimRejection(
        reason="pending_offer_limit_reached",
        drop_observation=False,
        consume_borrow_grant=False,
    )

    duplicate_owner = plan_claim(
        _gpu_facts(
            defer_request=True,
            pending_offer_count=1,
            owner_has_pending_offer=True,
            admission_role="borrow",
        )
    )
    assert duplicate_owner == ClaimRejection(
        reason="owner_has_pending_offer",
        drop_observation=False,
        consume_borrow_grant=False,
    )

    non_deferred_ignores_pending_cap = plan_claim(
        _gpu_facts(
            defer_request=False,
            pending_offer_count=10,
            owner_has_pending_offer=True,
        )
    )
    assert non_deferred_ignores_pending_cap == ClaimPlan(
        lane="gpu",
        selected_gpu_ids=(0, 2),
        cpu_slots=0,
        defer_request=False,
        consume_borrow_grant=False,
    )


@pytest.mark.parametrize(
    "missing_field",
    [
        "borrow_admission_present",
        "borrow_grant_matches",
        "borrow_capacity_digest_matches",
        "borrow_registry_revision_matches",
        "borrow_identities_match",
    ],
)
def test_plan_claim_rejects_invalid_borrow_admission(missing_field: str) -> None:
    borrow_flags = {
        "borrow_admission_present": True,
        "borrow_grant_matches": True,
        "borrow_capacity_digest_matches": True,
        "borrow_registry_revision_matches": True,
        "borrow_identities_match": True,
    }
    borrow_flags[missing_field] = False

    result = plan_claim(_gpu_facts(admission_role="borrow", **borrow_flags))
    assert result == ClaimRejection(
        reason="invalid_borrow_admission",
        drop_observation=False,
        consume_borrow_grant=False,
    )


def test_plan_claim_valid_borrow_consumes_grant_even_when_capacity_fails() -> None:
    borrow_flags = {
        "borrow_admission_present": True,
        "borrow_grant_matches": True,
        "borrow_capacity_digest_matches": True,
        "borrow_registry_revision_matches": True,
        "borrow_identities_match": True,
    }

    accepted = plan_claim(_gpu_facts(admission_role="borrow", defer_request=True, **borrow_flags))
    assert accepted == ClaimPlan(
        lane="gpu",
        selected_gpu_ids=(0, 2),
        cpu_slots=0,
        defer_request=True,
        consume_borrow_grant=True,
    )

    rejected = plan_claim(
        _gpu_facts(
            admission_role="borrow",
            requested_gpus=4,
            **borrow_flags,
        )
    )
    assert rejected == ClaimRejection(
        reason="insufficient_gpus",
        drop_observation=True,
        consume_borrow_grant=True,
    )


def test_plan_claim_gpu_lane_selection_and_validation() -> None:
    assert plan_claim(_gpu_facts(requested_gpus=0)) == ClaimRejection(
        reason="invalid_requested_gpus",
        drop_observation=True,
        consume_borrow_grant=False,
    )
    assert plan_claim(_gpu_facts(requested_gpus=-1)) == ClaimRejection(
        reason="invalid_requested_gpus",
        drop_observation=True,
        consume_borrow_grant=False,
    )
    assert plan_claim(
        _gpu_facts(allowed_gpu_ids=(3, 1, 2, 0), reserved_gpu_ids=frozenset({1, 0}), requested_gpus=2)
    ) == ClaimPlan(
        lane="gpu",
        selected_gpu_ids=(3, 2),
        cpu_slots=0,
        defer_request=False,
        consume_borrow_grant=False,
    )
    assert plan_claim(
        _gpu_facts(allowed_gpu_ids=(0, 1), reserved_gpu_ids=frozenset({1}), requested_gpus=2)
    ) == ClaimRejection(
        reason="insufficient_gpus",
        drop_observation=True,
        consume_borrow_grant=False,
    )


def test_plan_claim_cpu_lane_budget_and_validation() -> None:
    assert plan_claim(_cpu_facts(requested_cpus=0)) == ClaimRejection(
        reason="insufficient_cpu_slots",
        drop_observation=True,
        consume_borrow_grant=False,
    )
    assert plan_claim(_cpu_facts(requested_cpus=5, remaining_cpu_slots=4)) == ClaimRejection(
        reason="insufficient_cpu_slots",
        drop_observation=True,
        consume_borrow_grant=False,
    )
    assert plan_claim(_cpu_facts(requested_cpus=4, remaining_cpu_slots=4)) == ClaimPlan(
        lane="cpu",
        selected_gpu_ids=(),
        cpu_slots=4,
        defer_request=False,
        consume_borrow_grant=False,
    )


def test_plan_pending_claim_decisions() -> None:
    assert plan_pending_claim(PendingClaimFacts(pending_offer_matches=False)) == PendingClaimDecision(
        action="ignore",
        reason="stale_pending_offer",
    )
    assert plan_pending_claim(
        PendingClaimFacts(
            pending_offer_matches=True,
            current_registry_revision=2,
            expected_registry_revision=1,
            binding_present=True,
            offer_executor_epoch="epoch-1",
            observed_executor_epoch="epoch-1",
        )
    ) == PendingClaimDecision(
        action="release_offer",
        reason="registry_revision_changed",
    )
    assert plan_pending_claim(
        PendingClaimFacts(
            pending_offer_matches=True,
            current_registry_revision=1,
            expected_registry_revision=1,
            binding_present=False,
            offer_executor_epoch="epoch-1",
            observed_executor_epoch="epoch-1",
        )
    ) == PendingClaimDecision(
        action="release_offer",
        reason="binding_missing",
    )
    assert plan_pending_claim(
        PendingClaimFacts(
            pending_offer_matches=True,
            current_registry_revision=1,
            expected_registry_revision=1,
            binding_present=True,
            offer_executor_epoch="epoch-1",
            observed_executor_epoch="epoch-2",
        )
    ) == PendingClaimDecision(
        action="release_offer",
        reason="executor_epoch_changed",
    )
    assert plan_pending_claim(
        PendingClaimFacts(
            pending_offer_matches=True,
            current_registry_revision=1,
            expected_registry_revision=1,
            binding_present=True,
            offer_executor_epoch="epoch-1",
            observed_executor_epoch="epoch-1",
        )
    ) == PendingClaimDecision(
        action="prepare",
        reason=None,
    )
