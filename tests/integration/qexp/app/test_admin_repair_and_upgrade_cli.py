"""Integration tests for D01 (`admin repair` envelope), N05 (`repair_project` bounded wiring), and D17 (L3 guidance)."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from qqtools.plugins.qexp.app.cli.output import views_admin
from qqtools.plugins.qexp.app.cli.output.registry import RenderContext
from qqtools.plugins.qexp.app.commands import admin_ops, setup_lifecycle
from qqtools.plugins.qexp.kernel import (
    MachineName,
    ProjectId,
    ProofVerdict,
    ReasonRef,
    ScopeKey,
    WorkBudget,
    WorkBudgetPolicy,
)
from qqtools.plugins.qexp.projections.coverage import CoverageEnvelope, CoverageState
from qqtools.plugins.qexp.projections.runner.contracts import AuditFinding, AuditReport


def _plain_ctx(*, details: bool = False) -> RenderContext:
    return RenderContext(color=False, unicode=False, terminal_width=120, is_tty=False, details=details)


def _patch_fake_audit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    report: AuditReport,
    *,
    project_id: str = "proj-w5a-001",
) -> MagicMock:
    fake_store = MagicMock()
    fake_store.layout.shared_root = tmp_path / "shared"
    fake_store.layout.obligations_dir = tmp_path / "shared" / "obligations"
    fake_store.reader.read_project_identity.return_value = SimpleNamespace(project_id=ProjectId(project_id))

    fake_coord = MagicMock()
    fake_coord.advance.return_value = report

    monkeypatch.setattr(admin_ops, "ProjectStore", lambda *_a, **_kw: fake_store)
    monkeypatch.setattr(admin_ops, "FullAuditCoordinator", lambda **_kw: fake_coord)
    monkeypatch.setattr(admin_ops, "RunnerContext", lambda **kw: SimpleNamespace(**kw))
    return fake_coord


def _coverage(state: CoverageState, verdict: ProofVerdict) -> CoverageEnvelope:
    reason = None if state is CoverageState.VERIFIED else ReasonRef("projections", "index_not_ready")
    return CoverageEnvelope(
        state=state,
        verdict=verdict,
        reason=reason,
        dirty_scope_ids=(),
        omitted_count=0,
        overflow_count=0,
        full_rescan_required=False,
    )


def test_audit_repair_project_completed_healthy_envelope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    budget = WorkBudget(
        WorkBudgetPolicy(items_limit=16, operations_limit=64, bytes_limit=1024 * 1024, soft_deadline_ms=5_000),
        clock_ns=time.monotonic_ns,
    )
    budget.consume_item()
    report = AuditReport(
        project_id=ProjectId("proj-w5a-001"),
        healthy=True,
        coverage=_coverage(CoverageState.VERIFIED, ProofVerdict.VERIFIED),
        findings=(
            AuditFinding(
                phase="projections",
                severity="info",
                code="shard_rebuilt",
                message="Rebuilt obs:00",
                target_id="obs:00",
                reason=ReasonRef("projections", "dirty_scope"),
            ),
        ),
        phases_completed=("format_identity", "registrations", "final_verification"),
        incomplete=False,
        next_cursor=None,
        audit_id="audit-gen-001",
        current_phase="final_verification",
        blocked_count=0,
        findings_omitted=0,
        budget_state=budget.snapshot(),
        next_due_at=None,
        outcome="completed",
    )
    _patch_fake_audit(monkeypatch, tmp_path, report)

    res = admin_ops.audit_repair_project(tmp_path / "shared", machine_name=MachineName("node-a"), budget=budget)

    assert res["complete"] is True
    assert res["incomplete"] is False
    assert res["healthy"] is True
    assert res["outcome"] == "completed"
    assert res["rerun_required"] is False
    assert res["scope"] == {
        "kind": "full_project",
        "project_id": "proj-w5a-001",
        "work_generation": "audit-gen-001",
    }
    assert res["phase"] == "final_verification"
    assert res["next_cursor"] is None
    assert res["blocked_count"] == 0
    assert res["findings_omitted"] == 0
    assert res["next_due_at"] is None
    assert res["repaired_count"] == 1
    assert res["message"] == "Repair complete."
    assert res["budget"]["items_used"] == 1
    assert res["budget"]["items_limit"] == 16
    assert res["budget"]["operations_limit"] == 64
    assert res["budget"]["bytes_limit"] == 1024 * 1024
    assert res["budget"]["soft_deadline_ms"] == 5_000
    assert res["budget"]["exhausted"] is False
    assert res["findings"][0]["reason"] == {"namespace": "projections", "code": "dirty_scope"}
    assert res["coverage"]["state"] == "verified"


def test_audit_repair_project_partial_uses_current_phase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report = AuditReport(
        project_id=ProjectId("proj-w5a-001"),
        healthy=False,
        coverage=_coverage(CoverageState.PARTIAL, ProofVerdict.INCOMPLETE),
        findings=(),
        phases_completed=("format_identity",),
        incomplete=True,
        next_cursor="cursor-phase-2",
        audit_id="audit-gen-002",
        current_phase="registrations",
        blocked_count=0,
        findings_omitted=0,
        budget_state=None,
        next_due_at="2026-12-24T16:00:00Z",
        outcome="partial",
    )
    _patch_fake_audit(monkeypatch, tmp_path, report)

    res = admin_ops.audit_repair_project(tmp_path / "shared", machine_name=MachineName("node-a"), max_work_items=8)

    assert res["complete"] is False
    assert res["incomplete"] is True
    assert res["healthy"] is False
    assert res["outcome"] == "partial"
    assert res["rerun_required"] is True
    # Must report active current_phase ("registrations"), NEVER phases_completed[-1] ("format_identity").
    assert res["phase"] == "registrations"
    assert res["phases_completed"] == ["format_identity"]
    assert res["next_cursor"] == "cursor-phase-2"
    assert res["next_due_at"] == "2026-12-24T16:00:00Z"
    assert res["message"] == "Repair incomplete; rerun to continue."
    assert res["budget"]["items_limit"] == 8


def test_audit_repair_project_blocked_with_truncated_findings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report = AuditReport(
        project_id=ProjectId("proj-w5a-001"),
        healthy=False,
        coverage=_coverage(CoverageState.UNVERIFIED, ProofVerdict.CORRUPT),
        findings=(),
        phases_completed=("format_identity", "registrations"),
        incomplete=False,
        next_cursor=None,
        audit_id="audit-gen-003",
        current_phase="tasks",
        blocked_count=3,
        findings_omitted=3,
        budget_state=None,
        next_due_at=None,
        outcome="blocked",
    )
    _patch_fake_audit(monkeypatch, tmp_path, report)

    res = admin_ops.audit_repair_project(tmp_path / "shared", machine_name=MachineName("node-a"))

    assert res["complete"] is True
    assert res["healthy"] is False
    assert res["outcome"] == "blocked"
    assert res["rerun_required"] is False
    assert res["blocked_count"] == 3
    assert res["findings_omitted"] == 3
    assert res["phase"] == "tasks"
    assert len(res["blocked"]) == 1
    assert "3 blocking issue(s)" in res["blocked"][0]
    assert "3 finding(s) omitted" in res["blocked"][0]
    assert res["message"] == "Repair blocked."


def test_audit_repair_project_completed_unhealthy_forces_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = AuditReport(
        project_id=ProjectId("proj-w5a-001"),
        healthy=False,
        coverage=_coverage(CoverageState.UNVERIFIED, ProofVerdict.UNVERIFIED),
        findings=(),
        phases_completed=("format_identity",),
        incomplete=False,
        next_cursor=None,
        audit_id="audit-gen-004",
        current_phase="final_verification",
        blocked_count=0,
        findings_omitted=0,
        budget_state=None,
        next_due_at=None,
        outcome=None,
    )
    _patch_fake_audit(monkeypatch, tmp_path, report)

    res = admin_ops.audit_repair_project(tmp_path / "shared", machine_name=MachineName("node-a"))

    assert res["complete"] is True
    assert res["healthy"] is False
    assert res["outcome"] == "blocked"
    # Authoritative blocked_count is preserved verbatim (never fabricated as 1).
    assert res["blocked_count"] == 0
    assert len(res["blocked"]) == 1
    assert res["message"] == "Repair blocked."


def test_audit_repair_project_incomplete_with_blockers_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = AuditReport(
        project_id=ProjectId("proj-w5a-001"),
        healthy=False,
        coverage=CoverageEnvelope(
            state=CoverageState.UNVERIFIED,
            verdict=ProofVerdict.CORRUPT,
            reason=ReasonRef("projections", "digest_mismatch"),
            dirty_scope_ids=(ScopeKey("obs:00"), ScopeKey("dep:01")),
            omitted_count=0,
            overflow_count=0,
            full_rescan_required=True,
        ),
        findings=(),
        phases_completed=("format_identity",),
        incomplete=True,
        next_cursor="cur-blocked-partial",
        audit_id="audit-gen-005",
        current_phase="tasks",
        blocked_count=2,
        findings_omitted=2,
        budget_state=None,
        next_due_at=None,
        outcome="blocked",
    )
    _patch_fake_audit(monkeypatch, tmp_path, report)

    res = admin_ops.audit_repair_project(tmp_path / "shared", machine_name=MachineName("node-a"))

    assert res["incomplete"] is True
    assert res["outcome"] == "blocked"
    assert res["rerun_required"] is True
    assert res["blocked_count"] == 2
    assert res["coverage"]["dirty_scope_ids"] == ["obs:00", "dep:01"]


def test_audit_repair_project_enforces_max_work_items_via_sub_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    caller_budget = WorkBudget(
        WorkBudgetPolicy(items_limit=256, operations_limit=512, bytes_limit=2 * 1024 * 1024, soft_deadline_ms=5_000),
        clock_ns=time.monotonic_ns,
    )
    report = AuditReport(
        project_id=ProjectId("proj-w5a-001"),
        healthy=True,
        coverage=_coverage(CoverageState.VERIFIED, ProofVerdict.VERIFIED),
        findings=(),
        phases_completed=("final_verification",),
        incomplete=False,
        next_cursor=None,
        audit_id="audit-gen-006",
        current_phase="final_verification",
        blocked_count=0,
        findings_omitted=0,
        budget_state=None,
        next_due_at=None,
        outcome="completed",
    )
    fake_coord = _patch_fake_audit(monkeypatch, tmp_path, report)

    res = admin_ops.audit_repair_project(
        tmp_path / "shared",
        machine_name=MachineName("node-a"),
        max_work_items=16,
        budget=caller_budget,
    )

    passed_budget = fake_coord.advance.call_args.args[1]
    assert passed_budget is not caller_budget
    assert passed_budget.policy.items_limit == 16
    assert res["budget"]["items_limit"] == 16
    # Shared parent ledger receives child consumption.
    passed_budget.consume_item()
    assert caller_budget.snapshot().items_consumed == 1


def test_repair_project_delegates_with_shared_work_budget(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    shared_root = setup_lifecycle.init_project(proj_dir, machine_name="node-a").shared_root
    caller_budget = WorkBudget(
        WorkBudgetPolicy(items_limit=64, operations_limit=512, bytes_limit=4 * 1024 * 1024, soft_deadline_ms=10_000),
        clock_ns=time.monotonic_ns,
    )

    rep = admin_ops.repair_project(
        shared_root,
        machine_name="node-a",
        max_steps=4,
        budget=caller_budget,
        require_class_a_for_multiwriter=False,
    )

    assert rep["rank_repaired"] is False
    assert rep["obligations_drained"] is True
    for key in (
        "complete",
        "incomplete",
        "healthy",
        "outcome",
        "rerun_required",
        "blocked_count",
        "phase",
        "next_cursor",
        "budget",
        "findings",
        "findings_omitted",
        "scope",
        "coverage",
        "blocked",
        "warnings",
    ):
        assert key in rep
    assert rep["budget"]["items_limit"] == 64
    assert rep["budget"]["operations_limit"] == 512
    assert rep["budget"]["bytes_limit"] == 4 * 1024 * 1024
    # Audit work actually charged the caller's shared ledger.
    assert caller_budget.snapshot().operations_consumed > 0


def test_repair_project_honors_disabled_flags_and_exhausted_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    shared_root = setup_lifecycle.init_project(proj_dir, machine_name="node-a").shared_root
    audit_spy = MagicMock(side_effect=AssertionError("audit_repair_project should not be invoked"))
    monkeypatch.setattr(admin_ops, "audit_repair_project", audit_spy)

    # All flags False -> clean no-op without audit.
    noop = admin_ops.repair_project(
        shared_root,
        machine_name="node-a",
        repair_ranks=False,
        run_obligations=False,
        rebuild_projections=False,
        require_class_a_for_multiwriter=False,
    )
    assert noop["complete"] is True
    assert noop["healthy"] is True
    assert noop["outcome"] == "completed"
    assert noop["rank_repaired"] is False
    assert noop["rebuilt_observation_shards"] == 0
    assert noop["rebuilt_dependency_shards"] == 0
    assert noop["rebuilt_ready_owners"] == 0

    # Obligations-only -> skips coordinator completely.
    obl_only = admin_ops.repair_project(
        shared_root,
        machine_name="node-a",
        repair_ranks=False,
        run_obligations=True,
        rebuild_projections=False,
        require_class_a_for_multiwriter=False,
    )
    assert obl_only["complete"] is True
    assert obl_only["rank_repaired"] is False
    assert obl_only["phase"] == "obligations"
    assert isinstance(obl_only["scope"]["project_id"], str)
    assert isinstance(noop["scope"]["project_id"], str)
    assert audit_spy.call_count == 0

    # Real _run_obligations() propagates runner-reported budget_exhausted before audit even when budget snapshot isn't exhausted.
    from qqtools.plugins.qexp.kernel import ProgressScope, Revision, WaitScope
    from qqtools.plugins.qexp.project import OutboxTailProof
    from qqtools.plugins.qexp.projections.runner.contracts import ObligationStepReport
    from qqtools.plugins.qexp.projections.runner.engine import ObligationRunner

    fresh_budget = WorkBudget(
        WorkBudgetPolicy(items_limit=16, operations_limit=64, bytes_limit=65536, soft_deadline_ms=5_000),
        clock_ns=time.monotonic_ns,
    )
    exhausted_report = ObligationStepReport(
        obligation_id=None,
        progress_scope=ProgressScope.NONE,
        wait_scope=WaitScope.NONE,
        tail_proof=OutboxTailProof(
            more=True,
            idle_blocking=False,
            confirmed_global_empty=False,
            outbox_rev=Revision(0),
            active_slot_count=0,
            deferred_count=0,
            budget_exhausted=True,
        ),
        reason=ReasonRef("kernel", "budget_exhausted"),
    )
    monkeypatch.setattr(ObligationRunner, "advance_step", lambda *_a, **_kw: exhausted_report)
    obl_exhausted = admin_ops.repair_project(
        shared_root,
        machine_name="node-a",
        repair_ranks=True,
        run_obligations=True,
        rebuild_projections=True,
        budget=fresh_budget,
        require_class_a_for_multiwriter=False,
    )
    assert obl_exhausted["complete"] is False
    assert obl_exhausted["outcome"] == "partial"
    assert obl_exhausted["rerun_required"] is True
    assert obl_exhausted["obligation_steps"] == 1
    assert obl_exhausted["budget"]["exhausted"] is False
    assert isinstance(obl_exhausted["scope"]["project_id"], str)
    assert audit_spy.call_count == 0

    # Exhausted caller budget -> honest partial envelope without running audit.
    exhausted = WorkBudget(
        WorkBudgetPolicy(
            items_limit=1, operations_limit=16, bytes_limit=4096, initial_batch_size=1, soft_deadline_ms=5_000
        ),
        clock_ns=time.monotonic_ns,
    )
    exhausted.consume_item()
    partial = admin_ops.repair_project(
        shared_root,
        machine_name="node-a",
        repair_ranks=True,
        run_obligations=False,
        rebuild_projections=True,
        budget=exhausted,
        require_class_a_for_multiwriter=False,
    )
    assert partial["complete"] is False
    assert partial["outcome"] == "partial"
    assert partial["rerun_required"] is True
    assert partial["budget"]["exhausted"] is True
    assert audit_spy.call_count == 0


def test_repair_project_rebuild_counters_exclude_errors_and_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    shared_root = setup_lifecycle.init_project(proj_dir, machine_name="node-a").shared_root
    fake_audit = {
        "shared_root": str(shared_root),
        "complete": True,
        "incomplete": False,
        "healthy": False,
        "outcome": "blocked",
        "rerun_required": False,
        "scope": {"kind": "full_project", "project_id": "proj-1", "work_generation": "gen-1"},
        "phase": "final_verification",
        "phases_completed": ["projections", "final_verification"],
        "next_cursor": None,
        "budget": {
            "items_used": 1,
            "items_limit": 64,
            "operations_used": 1,
            "operations_reserved": 0,
            "operations_limit": 512,
            "bytes_used": 0,
            "bytes_reserved": 0,
            "bytes_limit": 1024,
            "elapsed_ms": 1,
            "soft_deadline_ms": 5000,
            "deadline_overrun_ms": 0,
            "exhausted": False,
            "exhausted_reason": None,
        },
        "repaired": ["Rebuilt obs:00", "Rebuilt ready:catalog", "Rebuilt dep:02", "Rebuilt ready:owner-a"],
        "repaired_count": 4,
        "blocked": ["Corrupt obs:01"],
        "blocked_count": 1,
        "warnings": [],
        "retry_intervention": False,
        "max_work_items": 64,
        "message": "Repair blocked.",
        "findings": [
            {
                "phase": "projections",
                "severity": "info",
                "code": "projection_rebuilt",
                "message": "Rebuilt obs:00",
                "target_id": "obs:00",
                "reason": None,
            },
            {
                "phase": "projections",
                "severity": "error",
                "code": "projection_corrupt",
                "message": "Corrupt obs:01",
                "target_id": "obs:01",
                "reason": None,
            },
            {
                "phase": "projections",
                "severity": "info",
                "code": "projection_rebuilt",
                "message": "Rebuilt ready:catalog",
                "target_id": "ready:catalog",
                "reason": None,
            },
            {
                "phase": "projections",
                "severity": "info",
                "code": "projection_rebuilt",
                "message": "Rebuilt dep:02",
                "target_id": "dep:02",
                "reason": None,
            },
            {
                "phase": "projections",
                "severity": "info",
                "code": "projection_rebuilt",
                "message": "Rebuilt ready:owner-a",
                "target_id": "ready:owner-a",
                "reason": None,
            },
            {
                "phase": "projections",
                "severity": "info",
                "code": "projection_rebuild_skipped",
                "message": "Skipped obs:03",
                "target_id": "obs:03",
                "reason": None,
            },
            {
                "phase": "rank_authority",
                "severity": "info",
                "code": "rank_authority_repaired",
                "message": "Widened",
                "target_id": "rank-authority",
                "reason": None,
            },
        ],
        "findings_omitted": 0,
        "next_due_at": None,
        "coverage": None,
    }
    monkeypatch.setattr(admin_ops, "audit_repair_project", lambda *_a, **_kw: fake_audit)

    rep = admin_ops.repair_project(
        shared_root,
        machine_name="node-a",
        run_obligations=False,
        require_class_a_for_multiwriter=False,
    )
    assert rep["rank_repaired"] is True
    assert rep["rebuilt_observation_shards"] == 1
    assert rep["rebuilt_dependency_shards"] == 1
    assert rep["rebuilt_ready_owners"] == 1
    assert rep["blocked"] == ["Corrupt obs:01"]
    assert rep["coverage"] is None


@pytest.mark.parametrize("action", ("advance", "pause", "plan", "apply", "validate", "resume"))
def test_d17_admin_upgrade_guidance_honest_l3_runbook(action: str) -> None:
    res = admin_ops.admin_upgrade_action(action)  # type: ignore[arg-type]
    low = res.guidance.lower()

    assert "use the external offline migration tool" not in low
    assert "no offline migration converter is shipped" in low
    assert "docs/spec/qexp/qexp_upgrade_guide.md" in res.guidance
    assert "archive" in low
    assert "qexp agent init" in low
    assert "qexp project init" in low


def test_repair_project_repair_ranks_false_delegates_to_coordinator_without_rank_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from qqtools.plugins.qexp.app.commands import submission
    from qqtools.plugins.qexp.kernel import (
        Lane,
        PlacementMode,
        PrincipalKind,
        TaskPlacement,
        VerifiedActor,
        effective_capabilities,
    )
    from qqtools.plugins.qexp.project import ProjectStore
    from qqtools.plugins.qexp.projections.runner.audit import FullAuditCoordinator
    from qqtools.plugins.qexp.storage import DurableStore

    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    rt_dir = tmp_path / "rt"
    setup_lifecycle.init_agent_runtime(rt_dir, machine_name="node-a", allow_volatile_for_test=True)
    shared_root = setup_lifecycle.init_project(proj_dir, machine_name="node-a").shared_root
    setup_lifecycle.register_project(rt_dir, shared_root, allow_volatile_for_test=True)
    cli_actor = VerifiedActor(
        principal=PrincipalKind.CLI,
        machine_name=MachineName("node-a"),
        capabilities=effective_capabilities(PrincipalKind.CLI),
    )
    submission.submit_tasks(
        submission.SubmissionRequest(
            items=(
                submission.SubmissionItemInput(
                    command=(sys.executable, "-c", "pass"),
                    working_directory=str(proj_dir),
                    lane=Lane.CPU,
                    requested_gpus=0,
                    requested_cpus=1,
                    placement=TaskPlacement(
                        mode=PlacementMode.MACHINES,
                        machines=(MachineName("node-a"),),
                    ),
                ),
            ),
            idempotency_key="w5a-repair-ranks-false-1",
        ),
        shared_root=shared_root,
        actor=cli_actor,
        runtime_root=rt_dir,
        activate=False,
        allow_volatile_for_test=True,
    )
    pstore = ProjectStore(shared_root, storage=DurableStore(), require_class_a_for_multiwriter=False)
    # Force rank_authority out of bounds (empty cell) AND corrupt obs:00 fence.
    import shutil

    rank_before = pstore.reader.read_rank_authority()
    assert not rank_before.empty
    if pstore.layout.rank_authority_dir.exists():
        shutil.rmtree(pstore.layout.rank_authority_dir)
    obs00_dir = pstore.layout.scope_dir(ScopeKey("obs:00"))
    if obs00_dir.exists():
        shutil.rmtree(obs00_dir)
    repair_rank_spy = MagicMock(side_effect=AssertionError("repair_rank_authority must not be called"))
    monkeypatch.setattr(ProjectStore, "repair_rank_authority", repair_rank_spy)

    seen_flags: list[tuple[bool, bool]] = []
    orig_advance = FullAuditCoordinator.advance

    def _spy_advance(self: Any, *args: Any, **kwargs: Any) -> Any:
        seen_flags.append((bool(kwargs.get("repair_ranks")), bool(kwargs.get("repair_projections"))))
        return orig_advance(self, *args, **kwargs)

    monkeypatch.setattr(FullAuditCoordinator, "advance", _spy_advance)

    rep: dict[str, Any] | None = None
    for _ in range(15):
        rep = admin_ops.repair_project(
            shared_root,
            machine_name="node-a",
            repair_ranks=False,
            run_obligations=False,
            rebuild_projections=True,
            require_class_a_for_multiwriter=False,
        )
        if rep["complete"]:
            break
    assert rep is not None
    assert len(seen_flags) >= 2
    assert all(flags == (False, True) for flags in seen_flags)
    assert repair_rank_spy.call_count == 0
    assert rep["rank_repaired"] is False
    assert rep["rank_max"] is None
    assert rep["complete"] is True
    assert rep["rebuilt_observation_shards"] >= 1
    assert pstore.reader.read_rank_authority().empty


def test_d17_views_admin_fallback_guidance_honest_l3_runbook() -> None:
    out = views_admin.render_upgrade_registry_status(
        {
            "shared_root": "/shared/legacy/.qexp",
            "schema_format": 6,
            "active_upgrade": False,
            "status": "unsupported_format",
            "message": "Use the external offline migration tool for legacy Format-6.",
            "guidance": "Run the external offline migration tool.",
            "error": "Use external offline migration tool.",
            "reason": "Requires external migration tool.",
            "coverage": {
                "state": "unverified",
                "reason": "Use the external offline migration tool.",
                "full_rescan_required": True,
            },
            "warnings": ("Use the external offline migration tool to convert.", "Backup before cutover."),
        },
        _plain_ctx(),
    )
    low = out.lower()

    assert "external offline migration" not in low
    assert "external migration tool" not in low
    assert "no offline migration converter is shipped" in low
    assert "docs/spec/qexp/qexp_upgrade_guide.md" in out
    assert "coverage unverified" in low
    assert "full rescan required" in low
    assert "Backup before cutover." in out


def test_render_doctor_repair_complete_partial_blocked_and_details() -> None:
    complete_out = views_admin.render_doctor_repair(
        {
            "shared_root": "/shared/proj/.qexp",
            "outcome": "completed",
            "complete": True,
            "rerun_required": False,
            "phase": "final_verification",
            "repaired_count": 2,
            "blocked_count": 0,
            "findings_omitted": 0,
            "message": "Repair complete.",
        },
        _plain_ctx(),
    )
    assert "completed" in complete_out.lower()
    assert "final_verification" in complete_out
    assert "Repair complete." in complete_out

    huge_cursor = "c" * 60_000
    partial_out = views_admin.render_doctor_repair(
        {
            "shared_root": "/shared/proj/.qexp",
            "outcome": "partial",
            "complete": False,
            "rerun_required": True,
            "phase": "tasks",
            "next_cursor": huge_cursor,
            "repaired_count": 0,
            "blocked_count": 0,
            "findings_omitted": 0,
            "message": "Repair incomplete; rerun to continue.",
            "scope": {"kind": "full_project", "project_id": "proj-1", "work_generation": "gen-7"},
            "budget": {
                "items_used": 8,
                "items_limit": 8,
                "operations_used": 32,
                "operations_limit": 64,
                "bytes_used": 4096,
                "bytes_limit": 65536,
                "elapsed_ms": 12,
                "soft_deadline_ms": 5000,
                "exhausted": True,
                "exhausted_reason": "items",
            },
        },
        _plain_ctx(details=True),
    )
    assert "partial" in partial_out.lower()
    assert "tasks" in partial_out
    assert "Budget" in partial_out
    assert "8/8" in partial_out
    assert "yes (items)" in partial_out
    assert "available" in partial_out
    assert huge_cursor not in partial_out
    assert "gen-7" in partial_out

    blocked_out = views_admin.render_doctor_repair(
        {
            "shared_root": "/shared/proj/.qexp",
            "outcome": "blocked",
            "complete": True,
            "rerun_required": False,
            "phase": "tasks",
            "repaired_count": 0,
            "blocked": ["Audit reported 3 blocking issue(s) (3 finding(s) omitted)."],
            "blocked_count": 3,
            "findings_omitted": 3,
            "message": "Repair blocked.",
        },
        _plain_ctx(),
    )
    assert "blocked" in blocked_out.lower()
    assert blocked_out.lower().count("omitted") == 1
    assert "inspect json" not in blocked_out.lower()
