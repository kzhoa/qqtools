"""Foundation Card F1 unit contract tests for shared protocols, contexts, AST DAG, and test support."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import pytest

from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.admission_contexts import (
    AdminRecoveryContext,
    LockedMutationContext,
    ProjectReadContext,
    WriteHandle,
)
from qqtools.plugins.qexp.runtime.mutation_contracts import (
    MutationFenceCapability,
    PublicationOutcome,
    TaskTransitionKind,
    TruthOutcome,
    should_clear_intent,
)
from qqtools.plugins.qexp.runtime.queue_contracts import (
    ActivityResult,
    BudgetExhausted,
    Candidate,
    CandidateSelectorProtocol,
    CandidateValidation,
    CandidateValidatorProtocol,
    Exhausted,
    MachineView,
    NoFreeCapacity,
    PrimaryDemandProbeProtocol,
    PrimaryDemandResult,
    ProjectionMutatorProtocol,
    QueueHealthProtocol,
    QueueMaintenanceProtocol,
    QueueProviderProtocol,
    QuiescenceProbeProtocol,
    RankAllocatorProtocol,
    RecoveryOutcome,
    RepairRequired,
    RepairScope,
    Selected,
    SelectionContext,
    SelectionResult,
    SliceBudget,
    Unresolved,
    WitnessVerification,
    WitnessVerifierProtocol,
)
from qqtools.plugins.qexp.runtime.ready_v3.facade import HealthFinding
from tests.helpers.qexp import BarrierTimeoutError, DirectoryMutationError, FileEventBarrier, ReadOnlyDirectoryGuard
from tests.unit.qexp.test_architecture_layering import (
    PERMITTED_FOR_DOMAIN,
    PERMITTED_FOR_QUEUE_PROVIDERS,
    PERMITTED_FOR_RUNTIME,
    _find_upward_imports,
)


def _freeze_recursive(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze_recursive(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_recursive(item) for item in value)
    return value


def _make_root_config(tmp_path: Path) -> RootConfig:
    shared_root = tmp_path / "proj" / ".qexp"
    shared_root.mkdir(parents=True, exist_ok=True)
    return RootConfig(
        shared_root=shared_root,
        project_root=tmp_path / "proj",
        machine_name="g1",
        runtime_root=tmp_path / "runtime",
    )


# ---------------------------------------------------------------------------
# 1. Positive & negative AST layering checks for queue_providers DAG
# ---------------------------------------------------------------------------


def test_ast_layering_rejects_illegal_queue_provider_and_agent_imports(tmp_path: Path) -> None:
    fake_qexp = tmp_path / "qexp"
    (fake_qexp / "runtime").mkdir(parents=True)
    (fake_qexp / "domain").mkdir(parents=True)
    (fake_qexp / "queue_providers" / "ranked_v1").mkdir(parents=True)

    (fake_qexp / "runtime" / "bad_provider_import.py").write_text(
        "from ..queue_providers import ranked_v1\n", encoding="utf-8"
    )
    (fake_qexp / "runtime" / "bad_agent_import.py").write_text(
        "from qqtools.plugins.qexp.agent.project_io import fence\n", encoding="utf-8"
    )
    (fake_qexp / "domain" / "bad_provider_import.py").write_text(
        "from ..queue_providers.ranked_v1 import provider\n", encoding="utf-8"
    )
    (fake_qexp / "queue_providers" / "ranked_v1" / "bad_sched.py").write_text(
        "from ...scheduling import ranked_dispatch\n", encoding="utf-8"
    )
    (fake_qexp / "queue_providers" / "ranked_v1" / "bad_agent.py").write_text(
        "from qqtools.plugins.qexp import agent\n", encoding="utf-8"
    )

    runtime_violations = _find_upward_imports(fake_qexp / "runtime", PERMITTED_FOR_RUNTIME, qexp_root=fake_qexp)
    domain_violations = _find_upward_imports(fake_qexp / "domain", PERMITTED_FOR_DOMAIN, qexp_root=fake_qexp)
    provider_violations = _find_upward_imports(
        fake_qexp / "queue_providers", PERMITTED_FOR_QUEUE_PROVIDERS, qexp_root=fake_qexp
    )

    assert runtime_violations == [
        "runtime/bad_agent_import.py:1: from qqtools.plugins.qexp.agent.project_io",
        "runtime/bad_provider_import.py:1: from ..queue_providers",
    ]
    assert domain_violations == ["domain/bad_provider_import.py:1: from ..queue_providers.ranked_v1"]
    assert provider_violations == [
        "queue_providers/ranked_v1/bad_agent.py:1: from qqtools.plugins.qexp import agent",
        "queue_providers/ranked_v1/bad_sched.py:1: from ...scheduling",
    ]


def test_ast_layering_allows_queue_providers_to_import_domain_and_runtime(tmp_path: Path) -> None:
    fake_qexp = tmp_path / "qexp"
    (fake_qexp / "queue_providers" / "ranked_v1").mkdir(parents=True)
    (fake_qexp / "queue_providers" / "ranked_v1" / "good.py").write_text(
        "from qqtools.plugins.qexp.domain import policies\n"
        "from ...runtime import queue_contracts\n"
        "from ...infrastructure import clock\n",
        encoding="utf-8",
    )

    assert _find_upward_imports(fake_qexp / "queue_providers", PERMITTED_FOR_QUEUE_PROVIDERS, qexp_root=fake_qexp) == []


# ---------------------------------------------------------------------------
# 2. should_clear_intent truth table across all (TruthOutcome, PublicationOutcome) cells
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("truth_outcome", "publication_outcome", "expected"),
    [
        (TruthOutcome.DEFINITELY_NOT_COMMITTED, PublicationOutcome.NOT_PUBLISHED, True),
        (TruthOutcome.DEFINITELY_NOT_COMMITTED, PublicationOutcome.PUBLISHED, False),
        (TruthOutcome.DEFINITELY_NOT_COMMITTED, PublicationOutcome.UNPUBLISHED, False),
        (TruthOutcome.DEFINITELY_NOT_COMMITTED, PublicationOutcome.UNKNOWN, False),
        (TruthOutcome.COMMITTED, PublicationOutcome.PUBLISHED, True),
        (TruthOutcome.COMMITTED, PublicationOutcome.NOT_PUBLISHED, False),
        (TruthOutcome.COMMITTED, PublicationOutcome.UNPUBLISHED, False),
        (TruthOutcome.COMMITTED, PublicationOutcome.UNKNOWN, False),
        (TruthOutcome.OUTCOME_UNKNOWN, PublicationOutcome.PUBLISHED, False),
        (TruthOutcome.OUTCOME_UNKNOWN, PublicationOutcome.NOT_PUBLISHED, False),
        (TruthOutcome.OUTCOME_UNKNOWN, PublicationOutcome.UNPUBLISHED, False),
        (TruthOutcome.OUTCOME_UNKNOWN, PublicationOutcome.UNKNOWN, False),
    ],
)
def test_should_clear_intent_exhaustive_matrix(
    truth_outcome: TruthOutcome,
    publication_outcome: PublicationOutcome,
    expected: bool,
) -> None:
    assert should_clear_intent(truth_outcome, publication_outcome) is expected


def test_should_clear_intent_rejects_invalid_enum_types() -> None:
    with pytest.raises(TypeError):
        should_clear_intent("committed", PublicationOutcome.PUBLISHED)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        should_clear_intent(TruthOutcome.COMMITTED, "published")  # type: ignore[arg-type]


def test_task_transition_kind_covers_all_six_kinds() -> None:
    assert {kind.value for kind in TaskTransitionKind} == {
        "ordinary_queue_control",
        "prelaunch_requeue",
        "submission",
        "claim",
        "queued_cancellation",
        "attempt_terminal",
    }


# ---------------------------------------------------------------------------
# 3. SelectionResult, orthogonal witness/maintenance_hint, MappingProxyType, Protocols
# ---------------------------------------------------------------------------


def test_selection_result_orthogonal_witness_and_maintenance_hint_with_frozen_mappings() -> None:
    frozen_usage = _freeze_recursive({"grp-a": 2})
    sel_ctx = SelectionContext(
        machine_name="g1",
        lane="gpu",
        admission_role="primary",
        binding_generation="gen-1",
        free_capacity=4,
        group_gpu_usage=frozen_usage,
        slice_budget=SliceBudget(max_buckets=8, max_pages=16, max_entries=64, max_bytes=4096),
    )
    assert isinstance(sel_ctx.group_gpu_usage, MappingProxyType)
    with pytest.raises(TypeError):
        sel_ctx.group_gpu_usage["grp-a"] = 99  # type: ignore[index]

    candidate = Candidate(
        task_id="task-1",
        task_revision=2,
        ready_generation=5,
        lane="gpu",
        admission_role="primary",
        requested_gpus=1,
        group_name="grp-a",
    )
    evidence = _freeze_recursive({"bucket_key": "grp-a/all.gpu.1", "nested": {"k": [1, 2]}})
    witness = _freeze_recursive({"compaction_needed": True, "owners": ["grp-a"]})
    maintenance_hint = _freeze_recursive({"stale_buckets": ["grp-a/all.gpu.1"]})

    selected_res = SelectionResult(
        outcome=Selected(candidate=candidate, queue_evidence=evidence),
        witness=witness,
        maintenance_hint=maintenance_hint,
    )
    assert isinstance(selected_res.outcome, Selected)
    assert selected_res.outcome.queue_evidence["nested"]["k"] == (1, 2)
    assert selected_res.witness is not None and selected_res.witness["compaction_needed"] is True
    assert selected_res.maintenance_hint is not None

    continuation = _freeze_recursive({"after_rank": 100, "after_task_id": "task-1"})
    budget_res = SelectionResult(
        outcome=BudgetExhausted(next_continuation=continuation),
        witness=witness,
        maintenance_hint=maintenance_hint,
    )
    assert isinstance(budget_res.outcome, BudgetExhausted)
    assert budget_res.outcome.next_continuation["after_rank"] == 100
    assert budget_res.witness is not None
    assert budget_res.maintenance_hint is not None

    assert isinstance(Exhausted(), Exhausted)
    assert isinstance(NoFreeCapacity(), NoFreeCapacity)
    assert RepairRequired(scope=RepairScope.DIRTY_RECOVERY).scope == RepairScope.DIRTY_RECOVERY
    assert RepairRequired(scope=RepairScope.INDEX_REBUILD).scope == RepairScope.INDEX_REBUILD
    assert Unresolved(reason="dependency_cycle").reason == "dependency_cycle"


class _DummyProvider:
    @property
    def provider_name(self) -> str:
        return "dummy"

    def select_next(
        self,
        read_ctx: ProjectReadContext,
        selection_ctx: SelectionContext,
        machine_view: MachineView,
        continuation: Mapping[str, Any] | None = None,
    ) -> SelectionResult:
        return SelectionResult(outcome=Exhausted())

    def validate_candidate_locked(
        self,
        locked_ctx: LockedMutationContext,
        candidate: Candidate,
        queue_evidence: Mapping[str, Any],
        machine_view: MachineView,
    ) -> CandidateValidation:
        return CandidateValidation(valid=True)

    def probe_primary_demand(
        self,
        read_ctx: ProjectReadContext,
        machine_view: MachineView,
        free_cap: int,
        lane: Literal["gpu", "cpu"],
        continuation: Mapping[str, Any] | None = None,
    ) -> PrimaryDemandResult:
        return PrimaryDemandResult(has_primary_demand=False)

    def probe_quiescence(
        self,
        read_ctx: ProjectReadContext,
        machine_view: MachineView,
        free_cap: int,
        mode: str,
        continuation: Mapping[str, Any] | None = None,
    ) -> ActivityResult:
        return ActivityResult(idle_job=True, scheduling_readiness="ready", quiescent=True)

    def verify_witness(
        self,
        read_ctx: ProjectReadContext,
        witness: Mapping[str, Any],
    ) -> WitnessVerification:
        return WitnessVerification(valid=True)

    def prepare_projection_locked(
        self,
        locked_ctx: LockedMutationContext,
        *,
        task_ids: Any,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        return "op-1"

    def publish_projection_locked(
        self,
        locked_ctx: LockedMutationContext,
        *,
        before_snapshot: Mapping[str, Any] | None = None,
        after_snapshot: Mapping[str, Any] | None = None,
    ) -> None:
        return None

    def recover_projection_locked(self, locked_ctx: LockedMutationContext) -> RecoveryOutcome:
        return RecoveryOutcome.CLEAN

    def allocate_ranks_locked(self, locked_ctx: LockedMutationContext, count: int) -> tuple[int, ...]:
        return tuple(range(1, count + 1))

    def run_maintenance_locked(
        self,
        locked_ctx: LockedMutationContext,
        *,
        scope: RepairScope | None = None,
    ) -> RecoveryOutcome:
        return RecoveryOutcome.CLEAN

    def check_health(self, read_ctx: ProjectReadContext) -> list[HealthFinding]:
        return []


def test_runtime_checkable_provider_protocols() -> None:
    provider = _DummyProvider()
    assert isinstance(provider, CandidateSelectorProtocol)
    assert isinstance(provider, CandidateValidatorProtocol)
    assert isinstance(provider, PrimaryDemandProbeProtocol)
    assert isinstance(provider, QuiescenceProbeProtocol)
    assert isinstance(provider, WitnessVerifierProtocol)
    assert isinstance(provider, ProjectionMutatorProtocol)
    assert isinstance(provider, RankAllocatorProtocol)
    assert isinstance(provider, QueueMaintenanceProtocol)
    assert isinstance(provider, QueueHealthProtocol)
    assert isinstance(provider, QueueProviderProtocol)


# ---------------------------------------------------------------------------
# 4. Scoped admission contexts & AdminRecoveryContext isolation
# ---------------------------------------------------------------------------


class _FakeFence:
    def __init__(self) -> None:
        self.calls = 0

    def before_write(self) -> None:
        self.calls += 1


def test_scoped_admission_contexts_and_admin_recovery_isolation(tmp_path: Path) -> None:
    cfg = _make_root_config(tmp_path)
    fence = _FakeFence()
    assert isinstance(fence, MutationFenceCapability)

    read_ctx = ProjectReadContext(config=cfg)
    assert read_ctx.mutating is False
    with pytest.raises(FrozenInstanceError):
        read_ctx.mutating = True  # type: ignore[misc]
    with pytest.raises(ValueError):
        ProjectReadContext(config=cfg, mutating=True)  # type: ignore[arg-type]

    write_handle = WriteHandle(config=cfg, fence=fence)
    write_handle.before_write()
    assert fence.calls == 1

    locked_ctx = LockedMutationContext(config=cfg, lock_scope=("schema_writer", "task:t1"), fence=fence)
    locked_ctx.before_write()
    assert fence.calls == 2

    # AdminRecoveryContext cannot be constructed from WriteHandle or ProjectReadContext.
    with pytest.raises(TypeError):
        AdminRecoveryContext(write_handle, resume_only=True, expected_project_id="proj-1", fence_verified=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        AdminRecoveryContext(read_ctx, resume_only=True, expected_project_id="proj-1", fence_verified=True)  # type: ignore[arg-type]

    # Missing or unverified authorization fails closed.
    with pytest.raises(ValueError):
        AdminRecoveryContext.authorize(cfg, expected_project_id="", resume_only=True, fence_verified=True)
    with pytest.raises(ValueError):
        AdminRecoveryContext.authorize(cfg, expected_project_id="proj-1", resume_only=True, fence_verified=False)

    admin_ctx = AdminRecoveryContext.authorize(
        cfg,
        expected_project_id="proj-1",
        resume_only=True,
        fence_verified=True,
    )
    assert admin_ctx.expected_project_id == "proj-1"
    assert admin_ctx.resume_only is True
    assert admin_ctx.fence_verified is True


# ---------------------------------------------------------------------------
# 5. kernel_test_support real-subprocess crash injection, barriers & fs guard
# ---------------------------------------------------------------------------


def test_kernel_test_support_crash_injection_hit_and_unhit(tmp_path: Path) -> None:
    # NOTE: Launches real subprocesses via kernel_test_support; candidate for relocation to tests/integration/qexp/.
    from tests.integration.qexp.kernel_test_support import CrashInjectionNotHitError, run_with_crash_injection

    state_file = tmp_path / "residual_state.json"
    marker_file = tmp_path / "crash_hit.json"
    child_script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from tests.integration.qexp.kernel_test_support import maybe_crash_at\n"
        "state_path = Path(sys.argv[1])\n"
        "state_path.write_text(json.dumps({'phase': 'before_crash'}), encoding='utf-8')\n"
        "maybe_crash_at('after_truth_write')\n"
        "state_path.write_text(json.dumps({'phase': 'after_crash'}), encoding='utf-8')\n"
    )

    # Hit injection: child terminates at crash point, residual state reflects pre-crash write only.
    result = run_with_crash_injection(
        [sys.executable, "-c", child_script, str(state_file)],
        target_point="after_truth_write",
        hit_marker_path=marker_file,
    )
    assert result.returncode != 0
    assert result.hit_record["point"] == "after_truth_write"
    assert json.loads(state_file.read_text(encoding="utf-8")) == {"phase": "before_crash"}

    # Unhit injection: child exits normally without hitting target point -> must fail loudly.
    with pytest.raises(CrashInjectionNotHitError):
        run_with_crash_injection(
            [sys.executable, "-c", child_script, str(state_file)],
            target_point="never_reached_point",
            hit_marker_path=marker_file,
        )


def test_kernel_test_support_barrier_and_readonly_guard(tmp_path: Path) -> None:
    barrier = FileEventBarrier(tmp_path / "ready.barrier.json")
    barrier.signal({"step": 1})
    assert barrier.wait(timeout=1.0) == {"step": 1}

    unfired = FileEventBarrier(tmp_path / "never.barrier.json")
    with pytest.raises(BarrierTimeoutError) as exc_info:
        unfired.wait(timeout=0.05, poll_interval=0.01, on_timeout=lambda: {"custom": "diag"})
    assert "custom" in str(exc_info.value)

    guarded_dir = tmp_path / "guarded"
    guarded_dir.mkdir()
    (guarded_dir / "a.txt").write_text("hello", encoding="utf-8")

    with ReadOnlyDirectoryGuard(guarded_dir):
        _ = (guarded_dir / "a.txt").read_text(encoding="utf-8")

    with pytest.raises(DirectoryMutationError):
        with ReadOnlyDirectoryGuard(guarded_dir):
            (guarded_dir / "b.txt").write_text("mutated", encoding="utf-8")
