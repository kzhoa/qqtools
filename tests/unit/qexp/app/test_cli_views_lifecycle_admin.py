"""Pure unit tests for ``views_lifecycle`` (8) and ``views_admin`` (14) renderers.

Zero ``subprocess`` imports. Exercises both real frozen DTOs/ViewModels and
plain ``Mapping[str, Any]`` payloads across plain non-TTY, colored Unicode TTY,
ASCII colored TTY, ``details=True``, and 80/120-column widths.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.app.cli.output import (
    OUTPUT_CONTRACTS,
    OutputKind,
    RenderContext,
    views_admin,
    views_lifecycle,
)
from qqtools.plugins.qexp.app.cli.output.components import GREEN, RESET, display_width, strip_ansi
from qqtools.plugins.qexp.app.commands.admin_ops import UpgradeActionResult
from qqtools.plugins.qexp.app.commands.models import (
    ConfigUpdateResult,
    DownResult,
    DrainResult,
    MountQualificationCommandResult,
    ProjectResolution,
    SavedContextRecord,
    UpPlan,
    UpResult,
)
from qqtools.plugins.qexp.app.queries.models import (
    AttemptDetailView,
    AttemptSummaryView,
    BindingInspectView,
    DoctorCheckItem,
    IntegrityVerifyView,
    OperationInspectView,
    ProgressView,
    ReadyIndexInspectView,
    TaskAttemptsView,
    TaskLogRangeView,
    UpgradeStatusView,
)
from qqtools.plugins.qexp.kernel import MachineName, ProjectId, ProofVerdict, ReasonRef
from qqtools.plugins.qexp.projections.coverage.vector import CoverageEnvelope, CoverageState

_PLAIN_80 = RenderContext(format="human", details=False, color=False, unicode=True, terminal_width=80, is_tty=False)
_PLAIN_120 = RenderContext(format="human", details=False, color=False, unicode=True, terminal_width=120, is_tty=False)
_TTY_COLOR_80 = RenderContext(format="human", details=False, color=True, unicode=True, terminal_width=80, is_tty=True)
_TTY_COLOR_120 = RenderContext(format="human", details=False, color=True, unicode=True, terminal_width=120, is_tty=True)
_TTY_ASCII_120 = RenderContext(
    format="human", details=False, color=True, unicode=False, terminal_width=120, is_tty=True
)
_DETAILS_120 = RenderContext(format="human", details=True, color=False, unicode=True, terminal_width=120, is_tty=False)
_DETAILS_TTY_80 = RenderContext(format="human", details=True, color=True, unicode=True, terminal_width=80, is_tty=True)

_LIFECYCLE_KINDS = (
    OutputKind.MACHINE_INIT,
    OutputKind.PROJECT_OPERATION,
    OutputKind.PROJECT_REGISTER,
    OutputKind.PROJECT_LIST,
    OutputKind.CONTEXT,
    OutputKind.CONFIG,
    OutputKind.PROJECT_UP,
    OutputKind.PROJECT_DOWN,
)
_ADMIN_KINDS = (
    OutputKind.MOUNT_QUALIFICATION,
    OutputKind.DOCTOR_VERIFY,
    OutputKind.DOCTOR_REPAIR,
    OutputKind.CLEAN,
    OutputKind.OPERATION,
    OutputKind.READY_INSPECT,
    OutputKind.PROJECT_BINDING,
    OutputKind.TASK_ATTEMPTS,
    OutputKind.TASK_ATTEMPT_SHOW,
    OutputKind.TASK_LOG_READ,
    OutputKind.UPGRADE_REGISTRY_STATUS,
    OutputKind.UPGRADE_ADVANCE,
    OutputKind.UPGRADE_PROJECT,
    OutputKind.UPGRADE_REPAIR,
)


def _cov(state: CoverageState = CoverageState.VERIFIED, reason: ReasonRef | None = None) -> CoverageEnvelope:
    verdict_map = {
        CoverageState.VERIFIED: ProofVerdict.VERIFIED,
        CoverageState.UNVERIFIED: ProofVerdict.UNVERIFIED,
        CoverageState.PARTIAL: ProofVerdict.INCOMPLETE,
        CoverageState.INCOMPLETE: ProofVerdict.INCOMPLETE,
    }
    return CoverageEnvelope(state=state, verdict=verdict_map[state], reason=reason)


def _proj_res(path: str = "/shared/alpha", pid: str = "proj-alpha-01", machine: str = "g3") -> ProjectResolution:
    return ProjectResolution(
        shared_root=Path(f"{path}/.qexp"),
        project_root=Path(path),
        project_id=ProjectId(pid),
        source="cli",
        machine_name=MachineName(machine),
    )


def _assert_hygiene(module_path: Path) -> None:
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in {"json", "rich", "fcntl"}
                assert not alias.name.startswith(("rich.", "qqtools.plugins.qexp."))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            assert node.module not in {"json", "rich", "fcntl"}
            assert not node.module.startswith(("rich.", "qqtools.plugins.qexp."))
        elif isinstance(node, ast.Attribute):
            assert node.attr != "resolve", f"{module_path.name}:{node.lineno}: .resolve forbidden"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert "qqtools.plugins.qexp" not in node.value


def test_renderer_exports_and_contract_coverage() -> None:
    assert set(views_lifecycle.RENDERERS) == set(_LIFECYCLE_KINDS)
    assert set(views_admin.RENDERERS) == set(_ADMIN_KINDS)

    for kind in _LIFECYCLE_KINDS:
        contract = OUTPUT_CONTRACTS[kind]
        assert contract.view_module == "views_lifecycle"
        fn = getattr(views_lifecycle, contract.renderer_name)
        assert callable(fn)
        assert views_lifecycle.RENDERERS[kind] is fn

    for kind in _ADMIN_KINDS:
        contract = OUTPUT_CONTRACTS[kind]
        assert contract.view_module == "views_admin"
        fn = getattr(views_admin, contract.renderer_name)
        assert callable(fn)
        assert views_admin.RENDERERS[kind] is fn


def test_view_modules_ast_hygiene() -> None:
    out_dir = Path(__file__).absolute().parents[4] / "src" / "qqtools" / "plugins" / "qexp" / "app" / "cli" / "output"
    _assert_hygiene(out_dir / "views_lifecycle.py")
    _assert_hygiene(out_dir / "views_admin.py")


def test_machine_init_lifecycle_hero_and_details() -> None:
    payload = {
        "runtime_root": "/var/lib/qexp/runtime",
        "runtime_id": "a" * 64,
        "machine_name": "gpu-3",
        "agent_mode": "daemon",
        "lifecycle_state": "stopped",
        "registry_revision": 0,
        "binding_count": 0,
    }
    plain = views_lifecycle.render_machine_init(payload, _PLAIN_80)
    assert "\x1b[" not in plain
    assert "Machine gpu-3" in plain
    assert "No project registered yet" in plain
    assert "Next:" in plain
    assert "a" * 64 not in plain

    tty = views_lifecycle.render_machine_init(payload, _TTY_COLOR_120)
    assert f"{GREEN}\u25cf{RESET}" in tty
    assert "\n  No project registered yet" in strip_ansi(tty)

    det = views_lifecycle.render_machine_init(payload, _DETAILS_120)
    assert "Machine Identity" in det
    assert "/var/lib/qexp/runtime" in det
    assert "a" * 64 in det

    reinit = {
        "action": "reinitialized",
        "agent_name": "gpu-3",
        "agent_mode": "on_demand",
        "machine_runtime_root": "/rt",
        "old_runtime_id": "b" * 64,
        "new_runtime_id": "c" * 64,
        "detached": True,
        "archive_path": "/rt/archive-1",
        "obligations": ("ob-task-1",),
    }
    out = views_lifecycle.render_machine_init(reinit, _PLAIN_120)
    assert "reinitialized" in out
    assert "ob-task-1" in out


def test_project_operation_and_register_dto_and_mapping() -> None:
    res = _proj_res("/shared/demo")
    init_plain = views_lifecycle.render_project_operation(res, _PLAIN_120)
    assert "/shared/demo" in init_plain
    assert "Next:" in init_plain

    drain = DrainResult(
        outcome="drained",
        project=res,
        drained_attempts=2,
        remaining_attempts=0,
        stopped_task_ids=("task-full-alpha-0001",),
        warnings=("slow drain",),
    )
    drain_out = views_lifecycle.render_project_operation(drain, _DETAILS_120)
    assert "Drained 2" in drain_out
    assert "Remaining 0" in drain_out
    assert "task-full-alpha-0001" in drain_out
    assert "proj-alpha-01" in drain_out
    assert "/shared/demo/.qexp" in drain_out
    drain_tty = views_lifecycle.render_project_operation(drain, _TTY_COLOR_120)
    assert f"{GREEN}\u25cf{RESET}" in drain_tty

    partial_op = {
        "action": "project_enabled",
        "status": "partially_committed",
        "shared_root": "/shared/demo/.qexp",
        "machine_name": "g3",
        "enabled": True,
    }
    partial_out = views_lifecycle.render_project_operation(partial_op, _TTY_COLOR_80)
    assert "partially_committed" in strip_ansi(partial_out)
    assert "mirror repair" in strip_ansi(partial_out)

    reg_single = {
        "shared_root": "/shared/demo/.qexp",
        "project_id": "proj-demo-1",
        "machine_name": "g3",
        "enabled": True,
        "status": "registered",
        "adopted_active_claims": [
            {"task_id": "task-adopt-9999", "attempt_id": "att-adopt-1", "supersede_eligible": True}
        ],
    }
    reg_out = views_lifecycle.render_project_register(reg_single, _TTY_COLOR_120)
    plain_reg = strip_ansi(reg_out)
    assert "task-adopt-9999" in plain_reg
    assert "att-adopt-1" in plain_reg
    assert "held by prior g3 registration" in plain_reg

    reg_batch = {
        "revision": 4,
        "projects": [
            {
                "shared_root": "/mnt/a/team/shared/proj/.qexp",
                "machine_name": "g3",
                "status": "registered",
                "enabled": True,
            },
            {
                "shared_root": "/mnt/b/team/shared/proj/.qexp",
                "machine_name": "g3",
                "status": "name_mismatch",
                "enabled": False,
                "reason": "name_mismatch",
            },
        ],
    }
    batch_out = views_lifecycle.render_project_register(reg_batch, _PLAIN_120)
    assert "1 registered, 1 failed" in batch_out
    assert "/mnt/a/team/shared/proj" in batch_out
    assert "/mnt/b/team/shared/proj" in batch_out


def test_project_list_anchors_and_collision_safe_elision() -> None:
    empty_out = views_lifecycle.render_project_list({"projects": []}, _PLAIN_80)
    assert "No enrolled projects." in empty_out
    assert "Next:" in empty_out

    # Two distinct deep paths sharing identical basenames MUST NOT collide after elision.
    p1 = "/mnt/cluster-alpha/research/group-a/long-experiment-folder/shared-name/.qexp"
    p2 = "/mnt/cluster-beta/research/group-b/long-experiment-folder/shared-name/.qexp"
    payload = {
        "revision": 7,
        "registry_revision": 7,
        "inventory_revision": 6,
        "saved_project_root": p1,
        "projects": [
            {
                "project_id": "proj-1",
                "shared_root": p1,
                "machine_name": "g3",
                "enabled": True,
                "effective_enabled": True,
                "inventory_enabled": True,
                "inventory_converged": True,
                "mount_available": True,
                "binding_generation": "gen-1",
            },
            {
                "project_id": "proj-2",
                "shared_root": p2,
                "machine_name": "g4",
                "enabled": False,
                "effective_enabled": False,
                "inventory_enabled": True,
                "inventory_converged": False,
                "mount_available": True,
                "binding_generation": "gen-2",
            },
        ],
    }

    plain = views_lifecycle.render_project_list(payload, _PLAIN_80)
    assert "\x1b[" not in plain
    assert "  * " in plain
    assert "  - " in plain
    assert p1.removesuffix("/.qexp") in plain
    assert p2.removesuffix("/.qexp") in plain
    assert "default context" in plain
    assert "inventory mirrors are still syncing" in plain

    tty_ascii = views_lifecycle.render_project_list(payload, _TTY_ASCII_120)
    assert "  * " in strip_ansi(tty_ascii)
    assert "  - " in strip_ansi(tty_ascii)

    tty_color = views_lifecycle.render_project_list(payload, _TTY_COLOR_80)
    assert f"  {GREEN}\u25cf{RESET} " in tty_color
    assert "\u25cb" in tty_color
    stripped_tty = strip_ansi(tty_color)
    # Distinct paths remain distinguishable (never collapsed into identical elided strings).
    assert "cluster-alpha" in stripped_tty
    assert "cluster-beta" in stripped_tty

    det_tty = views_lifecycle.render_project_list(payload, _DETAILS_TTY_80)
    stripped_det = strip_ansi(det_tty)
    assert p1.removesuffix("/.qexp") in stripped_det
    assert p2.removesuffix("/.qexp") in stripped_det
    assert "Registry rev 7" in stripped_det
    assert "Inventory rev 6" in stripped_det


def test_context_renderer_all_actions() -> None:
    rec = SavedContextRecord(shared_root="/shared/proj/.qexp", project_id="proj-1", updated_at="2026-12-22T00:00:00Z")
    out = views_lifecycle.render_context(rec, _DETAILS_120)
    assert "/shared/proj" in out
    assert "proj-1" in out

    sel = views_lifecycle.render_context(
        {"action": "selected", "shared_root": "/shared/proj/.qexp", "changed": True}, _PLAIN_80
    )
    assert "Selected default project: /shared/proj" in sel
    clr = views_lifecycle.render_context({"action": "cleared", "changed": True}, _PLAIN_80)
    assert "Cleared saved default project." in clr
    none_out = views_lifecycle.render_context({}, _PLAIN_80)
    assert "No default project selected." in none_out


def test_config_renderer_masks_all_secrets() -> None:
    webhook_val = "https://open.feishu.cn/open-apis/bot/v2/hook/SUPER-SECRET-TOKEN-123"
    signing_val = "sign-secret-xyz-999"
    cfg_payload = {
        "action": "show",
        "scope": "project",
        "sections": {
            "launch_handoff": {"values": {"handoff_timeout_seconds": 30, "max_handoff_timeout_seconds": 120}},
            "lease": {"values": {"lease_ttl_seconds": 90, "clock_provider_priority": ["monotonic", "wall"]}},
            "progress": {"values": {"enabled": True, "sample_interval_seconds": 5}},
            "agent": {"values": {"agent_mode": "daemon", "loop_interval_s": 5.0}},
            "notifications": {
                "values": {
                    "enabled": True,
                    "webhook": webhook_val,
                    "webhook_env": "FEISHU_WEBHOOK_URL",
                    "signing_secret": signing_val,
                    "api_token": "tok-abc-def",
                    "fencing_token": 42,
                    "endpoint": "https://example.com/bot/v2/hook/HIDDEN-999",
                }
            },
        },
    }
    for ctx in (_PLAIN_80, _PLAIN_120, _TTY_COLOR_120, _DETAILS_120):
        rendered = strip_ansi(views_lifecycle.render_config(cfg_payload, ctx))
        assert "SUPER-SECRET-TOKEN-123" not in rendered
        assert "sign-secret-xyz-999" not in rendered
        assert "tok-abc-def" not in rendered
        assert "HIDDEN-999" not in rendered
        assert "***" in rendered
        assert "FEISHU_WEBHOOK_URL" in rendered
        assert "42" in rendered
        assert "launch_handoff" in rendered
        assert "lease" in rendered
        assert "progress" in rendered
        assert "agent" in rendered

    upd = ConfigUpdateResult(
        scope="machine",
        key="notifications.webhook_url",
        previous_value="https://hooks.example/old-secret",
        new_value="https://hooks.example/new-secret",
        changed=True,
        source_path="/rt/notify.json",
    )
    upd_out = views_lifecycle.render_config(upd, _DETAILS_120)
    assert "old-secret" not in upd_out
    assert "new-secret" not in upd_out
    assert "***" in upd_out
    assert "/rt/notify.json" in upd_out


def test_project_up_and_down_stacked_heroes() -> None:
    res = _proj_res("/shared/alpha")
    plan = UpPlan(
        project=res, runtime_root="/rt", register_project=True, start_agent=True, steps=("register", "start_agent")
    )
    up_ok = UpResult(
        outcome="ready",
        plan=plan,
        completed_steps=("register", "start_agent"),
        agent_started=True,
        agent_status="running",
    )
    up_tty = views_lifecycle.render_project_up(up_ok, _TTY_COLOR_120)
    assert f"{GREEN}\u25cf{RESET}" in up_tty
    assert "Agent started" in strip_ansi(up_tty)
    assert "Next:" in strip_ansi(up_tty)
    assert "/shared/alpha/.qexp" in views_lifecycle.render_project_up(up_ok, _DETAILS_120)

    up_plan = UpResult(outcome="planned", plan=plan)
    plan_plain = views_lifecycle.render_project_up(up_plan, _PLAIN_80)
    assert "Planned 2 step(s)" in plan_plain
    assert "- register" in plan_plain

    drain = DrainResult(
        outcome="partial", project=res, drained_attempts=1, remaining_attempts=2, stopped_task_ids=("task-stop-777",)
    )
    down = DownResult(outcome="partial", project=res, agent_stopped=False, project_disabled=True, drain=drain)
    down_tty = views_lifecycle.render_project_down(down, _TTY_COLOR_80)
    plain_down = strip_ansi(down_tty)
    assert "Admission disabled" in plain_down
    assert "Drained 1" in plain_down
    assert "Remaining 2" in plain_down
    assert "task-stop-777" in plain_down
    assert "Next:" in plain_down

    down_det = views_lifecycle.render_project_down(down, _DETAILS_120)
    assert "Drain Details" in down_det
    assert "proj-alpha-01" in down_det
    assert "/shared/alpha/.qexp" in down_det

    drain_to = DrainResult(
        outcome="timed_out",
        project=res,
        drained_attempts=0,
        remaining_attempts=1,
        warnings=("dup warn",),
    )
    down_to = DownResult(
        outcome="drained",
        project=res,
        agent_stopped=False,
        project_disabled=True,
        drain=drain_to,
        warnings=("dup warn", "outer warn"),
    )
    down_to_out = views_lifecycle.render_project_down(down_to, _PLAIN_80)
    assert "Timed out waiting for the local drain." in down_to_out
    assert down_to_out.count("dup warn") == 1
    assert "outer warn" in down_to_out
    assert "down --wait" in down_to_out

    down_done = DownResult(
        outcome="drained",
        project=res,
        agent_stopped=True,
        project_disabled=True,
        drain=DrainResult(outcome="drained", project=res, drained_attempts=1, remaining_attempts=0),
    )
    assert f"{GREEN}\u25cf{RESET}" in views_lifecycle.render_project_down(down_done, _TTY_COLOR_120)

    # Batch PROJECT_REGISTER preserves already-formatted paths (even non-TTY narrow width).
    reg_batch_80 = {
        "revision": 4,
        "projects": [
            {
                "shared_root": "/mnt/cluster-a/team/shared/proj/.qexp",
                "machine_name": "g3",
                "status": "registered",
                "enabled": True,
            },
            {
                "shared_root": "/mnt/cluster-b/team/shared/proj/.qexp",
                "machine_name": "g3",
                "status": "name_mismatch",
                "enabled": False,
                "reason": "name_mismatch",
            },
        ],
    }
    reg_batch_out = views_lifecycle.render_project_register(reg_batch_80, _PLAIN_80)
    assert "/mnt/cluster-a/team/shared/proj" in reg_batch_out
    assert "/mnt/cluster-b/team/shared/proj" in reg_batch_out


def test_mount_qualification_qualified_and_unqualified() -> None:
    ok_res = MountQualificationCommandResult(
        shared_root="/shared/alpha/.qexp",
        qualification_class="class_a",
        qualified=True,
        report_path="/shared/alpha/.qexp/project/mount-qualification.json",
        checks=(
            {"name": "atomic_rename", "passed": True, "rounds_completed": 32, "detail": "ok"},
            {"name": "lock_semantics", "passed": True, "rounds_completed": 32, "detail": "ok"},
            {"name": "dir_fsync", "passed": True, "rounds_completed": 32, "detail": "ok"},
        ),
        summary="Mount qualified as Class A (3 checks).",
        report_digest="sha256:cafebabe",
        qualified_at="2026-12-22T10:20:30Z",
    )
    ok_out = strip_ansi(views_admin.render_mount_qualification(ok_res, _TTY_COLOR_120))
    assert "class_a" in ok_out
    assert "atomic_rename" in ok_out
    assert "lock_semantics" in ok_out
    assert "dir_fsync" in ok_out
    assert "Next:" in ok_out
    ok_det = views_admin.render_mount_qualification(ok_res, _DETAILS_120)
    assert "sha256:cafebabe" in ok_det
    assert "2026-12-22T10:20:30Z" in ok_det

    bad_payload = {
        "shared_root": "/mnt/nfs/proj/.qexp",
        "qualification_class": "unqualified",
        "qualified": False,
        "report_path": "/mnt/nfs/proj/.qexp/project/mount-qualification.json",
        "report_digest": "sha256:deadbeef",
        "qualified_at": "2026-12-22T01:02:03Z",
        "checks": (
            {"name": "atomic_rename", "passed": True, "rounds_completed": 16, "detail": "ok"},
            {"name": "lock_semantics", "passed": False, "rounds_completed": 4, "detail": "lost flock"},
        ),
        "warnings": ("lock coherence failed across endpoints",),
        "summary": "Mount qualification recorded as unqualified (qualified=False).",
    }
    bad_plain = views_admin.render_mount_qualification(bad_payload, _PLAIN_80)
    assert "unqualified" in bad_plain
    assert "lock coherence failed across endpoints" in bad_plain
    assert "two-endpoint probes" in bad_plain
    assert "sha256:deadbeef" not in bad_plain

    bad_det = views_admin.render_mount_qualification(bad_payload, _DETAILS_120)
    assert "sha256:deadbeef" in bad_det
    assert "2026-12-22T01:02:03Z" in bad_det


def test_doctor_verify_repair_and_clean_coverage_and_ids() -> None:
    unver = IntegrityVerifyView(
        shared_root="/shared/alpha/.qexp",
        verified=False,
        checks=(DoctorCheckItem(name="schema", status="passed", summary="Format 7 OK"),),
        findings=(
            {
                "severity": "error",
                "code": "corrupt_blob",
                "task_id": "task-very-long-copyable-id-1234567890",
                "message": "bad crc",
            },
        ),
        coverage=_cov(CoverageState.UNVERIFIED, ReasonRef("projections", "index_unavailable")),
    )
    verify_out = views_admin.render_doctor_verify(unver, _PLAIN_80)
    assert "unverified" in verify_out.lower()
    assert "task-very-long-copyable-id-1234567890" in verify_out
    assert "Observation index is unavailable" in verify_out

    partial = IntegrityVerifyView(
        shared_root="/shared/alpha/.qexp",
        verified=False,
        coverage=_cov(CoverageState.PARTIAL, ReasonRef("projections", "pending_writes")),
    )
    partial_out = views_admin.render_doctor_verify(partial, _PLAIN_80)
    assert "partial" in partial_out.lower()
    assert "0 issues" not in partial_out

    rep = views_admin.render_doctor_repair(
        {
            "shared_root": "/shared/alpha/.qexp",
            "rank_repaired": True,
            "rank_max": 12,
            "obligation_steps": 0,
            "obligations_drained": True,
            "rebuilt_observation_shards": 16,
            "rebuilt_ready_owners": 2,
            "rebuilt_dependency_shards": 16,
        },
        _PLAIN_120,
    )
    long_target = "task-production-finding-target-id-abcdefghijklmnopqrstuvwxyz-0123456789"
    prod_verify = IntegrityVerifyView(
        shared_root="/shared/alpha/.qexp",
        verified=False,
        checks=(DoctorCheckItem(name="tasks", status="fail", summary="Phase tasks completed."),),
        findings=(
            {
                "phase": "tasks",
                "severity": "error",
                "code": "corrupt_task_record",
                "message": "checksum mismatch",
                "target_id": long_target,
                "reason": "storage:corrupt_blob",
            },
        ),
        coverage=_cov(CoverageState.VERIFIED),
    )
    prod_verify_out = views_admin.render_doctor_verify(prod_verify, _PLAIN_80)
    assert long_target in prod_verify_out

    assert "Obligation steps" in rep
    assert "Repair /shared/alpha/.qexp · completed" in rep
    assert "completed · completed" not in rep
    assert "0" in rep
    assert "16" in rep

    clean_dry = views_admin.render_clean(
        {
            "dry_run": True,
            "candidates": ["task-clean-full-id-0001", "task-clean-full-id-0002"],
            "removed": [],
            "skipped": {"task-clean-full-id-0002": ["active_dependent"]},
        },
        _PLAIN_80,
    )
    assert "No metadata deleted." in clean_dry
    assert "task-clean-full-id-0001" in clean_dry
    assert "task-clean-full-id-0002" in clean_dry

    clean_prep = views_admin.render_clean(
        {
            "shared_root": "/shared/alpha/.qexp",
            "prepared_obligations": ["ob-clean-full-id-999"],
            "obligation_steps": 1,
            "obligations_drained": True,
        },
        _PLAIN_80,
    )
    assert "ob-clean-full-id-999" in clean_prep


def test_operation_ready_binding_attempts_and_log_read() -> None:
    op = OperationInspectView(
        operation_id="op-full-copyable-id-1234567890",
        kind="submission",
        status="pending",
        phase="prepare",
        detail={"attempts": 1, "note": "waiting"},
        coverage=_cov(CoverageState.UNVERIFIED, ReasonRef("query", "concurrent_transition")),
    )
    op_out = views_admin.render_operation(op, _PLAIN_80)
    assert "op-full-copyable-id-1234567890" in op_out
    assert "unverified" in op_out.lower()

    ready = ReadyIndexInspectView(
        shared_root="/shared/alpha/.qexp",
        owner_count=1,
        owners=(
            {
                "scope_key": "ready:owner-gpu-pool-alpha",
                "healthy": False,
                "bucket_count": 4,
                "entry_count": 3,
                "coverage_state": "partial",
            },
        ),
        dirty_scopes=("ready:catalog",),
        catalog_present=True,
        coverage=_cov(CoverageState.PARTIAL, ReasonRef("projections", "pending_writes")),
    )
    ready_out = views_admin.render_ready_inspect(ready, _PLAIN_80)
    assert "ready:owner-gpu-pool-alpha" in ready_out
    assert "unhealthy (partial)" in ready_out
    assert "ready:catalog" in ready_out
    assert "Buckets" in ready_out
    assert "4" in ready_out
    assert "Coverage partial" in ready_out
    ready_dirty_tty = views_admin.render_ready_inspect(ready, _TTY_COLOR_120)
    assert f"{GREEN}\u25cf{RESET}" not in ready_dirty_tty

    binding = BindingInspectView(
        runtime_root="/rt",
        project_id="proj-alpha",
        shared_root="/shared/alpha/.qexp",
        canonical_shared_root="/shared/alpha/.qexp",
        binding_gen="gen-7",
        enabled=True,
        local_state={"rev": 3},
        shared_state={"rev": 2},
        consistent=False,
        coverage=_cov(CoverageState.VERIFIED),
    )
    bind_out = views_admin.render_project_binding(binding, _PLAIN_80)
    assert "inconsistent" in bind_out
    assert "gen-7" in bind_out

    att_summary = AttemptSummaryView(
        attempt_id="att-very-long-copyable-id-000011112222",
        task_id="task-very-long-copyable-id-aaaabbbbcccc",
        attempt_number=1,
        phase="failed",
        machine_name="g3",
        lane="gpu",
        exit_code=137,
        reason=ReasonRef("execution", "process_absent"),
    )
    attempts_view = TaskAttemptsView(
        task_id=att_summary.task_id,
        attempts=(att_summary,),
        total_count=1,
        coverage=_cov(CoverageState.UNVERIFIED, ReasonRef("projections", "index_unavailable")),
    )
    att_out = views_admin.render_task_attempts(attempts_view, _PLAIN_80)
    assert att_summary.task_id in att_out
    assert att_summary.attempt_id in att_out
    assert "unverified" in att_out.lower()
    assert "0 total" not in att_out
    assert "137" in att_out
    assert "Next:" not in att_out  # unknown project context suppressed without implicit flag

    attempts_with_proj = {
        "task_id": att_summary.task_id,
        "project_root": "/shared/alpha",
        "attempts": (att_summary,),
        "total_count": 1,
        "coverage": _cov(CoverageState.VERIFIED),
    }
    att_proj_out = views_admin.render_task_attempts(attempts_with_proj, _PLAIN_120)
    assert "Next: qexp admin attempts" in att_proj_out
    assert "--project /shared/alpha" in att_proj_out

    attempts_empty_unver = TaskAttemptsView(
        task_id="task-missing-0001",
        attempts=(),
        total_count=0,
        coverage=_cov(CoverageState.UNVERIFIED, ReasonRef("project", "task_cleaned")),
    )
    empty_unver_out = views_admin.render_task_attempts(attempts_empty_unver, _PLAIN_80)
    assert "0 total" not in empty_unver_out
    assert "No attempts recorded" not in empty_unver_out
    assert "Attempts unavailable" in empty_unver_out
    assert "Task records have already been cleaned" in empty_unver_out

    attempts_verified_cleaned = TaskAttemptsView(
        task_id="task-cleaned-verified-0002",
        attempts=(),
        total_count=0,
        coverage=_cov(CoverageState.VERIFIED),
        reason=ReasonRef("query", "task_cleaned"),
    )
    ver_cleaned_out = views_admin.render_task_attempts(attempts_verified_cleaned, _PLAIN_80)
    assert "0 total" not in ver_cleaned_out
    assert "No attempts recorded" not in ver_cleaned_out
    assert "Attempts unavailable" in ver_cleaned_out
    assert "task cleaned" in ver_cleaned_out.lower()

    att_detail = AttemptDetailView(
        attempt_id=att_summary.attempt_id,
        task_id=att_summary.task_id,
        attempt_number=1,
        phase="running",
        machine_name="g3",
        lane="gpu",
        gpu_ids=(0, 1),
        fencing_token=9,
        launch_id="launch-full-id-5555",
        log_path="/shared/alpha/.qexp/logs/att.log",
        evidence={"pid_alive": True},
        progress=ProgressView(status="active", source="stdout", overall={"pct": 50}),
    )
    detail_out = views_admin.render_task_attempt_show(att_detail, _DETAILS_120)
    assert att_detail.attempt_id in detail_out
    assert "launch-full-id-5555" in detail_out
    assert "GPU 0,1" in detail_out
    assert "pct=50" in detail_out

    log_view = TaskLogRangeView(
        task_id=att_summary.task_id,
        attempt_id=att_summary.attempt_id,
        log_path="/shared/alpha/.qexp/logs/att.log",
        content="epoch 1 loss=0.42\n",
        offset=0,
        bytes_read=18,
        total_bytes=18,
        eof=True,
        coverage=_cov(CoverageState.VERIFIED),
    )
    log_out = views_admin.render_task_log_read(log_view, _PLAIN_80)
    assert att_summary.attempt_id in log_out
    assert "epoch 1 loss=0.42" in log_out
    assert "18" in log_out


@pytest.mark.parametrize(
    ("renderer", "action"),
    (
        (views_admin.render_upgrade_registry_status, "status"),
        (views_admin.render_upgrade_advance, "advance"),
        (views_admin.render_upgrade_project, "plan"),
        (views_admin.render_upgrade_repair, "validate"),
    ),
)
def test_upgrade_static_format7_and_legacy_guidance(renderer: Any, action: str) -> None:
    res = UpgradeActionResult(
        action=action,
        code="NoActiveUpgrade",
        status="no_active_upgrade",
        schema_format=7,
        active_upgrade=False,
        changed=False,
        message=f"No active upgrade to {action}; core runtime supports Format-7 only.",
        guidance="Format-7 projects require no in-place upgrade. Use the external offline migration tool for legacy Format 5/6 roots.",
        shared_root="/shared/alpha/.qexp",
    )
    out = strip_ansi(renderer(res, _TTY_COLOR_120))
    assert "Format-7" in out
    assert "no active upgrade" in out.lower()
    assert "offline migration" in out.lower()

    legacy = UpgradeStatusView(
        shared_root="/shared/legacy/.qexp",
        schema_format=6,
        active_upgrade=False,
        status="unsupported_format",
        message="Legacy Format-6 project detected.",
        coverage=_cov(CoverageState.UNVERIFIED, ReasonRef("project", "unsupported_project_format")),
    )
    legacy_out = renderer(legacy, _PLAIN_80)
    assert "legacy format 6" in legacy_out.lower()
    assert "offline migration" in legacy_out.lower()
    assert "unverified" in legacy_out.lower()

    unknown_schema = UpgradeStatusView(
        shared_root="/shared/broken/.qexp",
        schema_format=None,
        active_upgrade=False,
        status="schema_unreadable",
        message="Schema record unreadable.",
        coverage=_cov(CoverageState.UNVERIFIED, ReasonRef("query", "schema_unreadable")),
    )
    unknown_out = strip_ansi(renderer(unknown_schema, _TTY_COLOR_120))
    assert "Format-7 (no active upgrade)" not in unknown_out
    assert "unverified" in unknown_out.lower()
    assert "Schema format : \u2014" in unknown_out or "Schema format:" in unknown_out
    assert f"{GREEN}\u25cf{RESET}" not in renderer(unknown_schema, _TTY_COLOR_120)


def test_widths_and_plain_non_tty_have_no_ansi() -> None:
    # Sanity check that rendered outputs in plain mode emit zero ANSI escapes across all 22 kinds.
    samples: list[tuple[Any, Any]] = [
        (views_lifecycle.render_machine_init, {"machine_name": "g3", "agent_mode": "daemon", "binding_count": 0}),
        (views_lifecycle.render_project_operation, _proj_res()),
        (
            views_lifecycle.render_project_register,
            {"shared_root": "/shared/a/.qexp", "machine_name": "g3", "enabled": True},
        ),
        (
            views_lifecycle.render_project_list,
            {"projects": [{"shared_root": "/shared/a/.qexp", "machine_name": "g3", "enabled": True}]},
        ),
        (views_lifecycle.render_context, {"shared_root": "/shared/a/.qexp"}),
        (views_lifecycle.render_config, {"agent_mode": "daemon"}),
        (
            views_lifecycle.render_project_up,
            {"outcome": "ready", "shared_root": "/shared/a/.qexp", "machine_name": "g3"},
        ),
        (
            views_lifecycle.render_project_down,
            {"outcome": "disabled", "shared_root": "/shared/a/.qexp", "machine_name": "g3"},
        ),
        (
            views_admin.render_mount_qualification,
            {"shared_root": "/shared/a/.qexp", "qualification_class": "class_a", "qualified": True},
        ),
        (views_admin.render_doctor_verify, {"shared_root": "/shared/a/.qexp", "verified": True}),
        (
            views_admin.render_doctor_repair,
            {"shared_root": "/shared/a/.qexp", "rank_repaired": True, "obligation_steps": 0},
        ),
        (views_admin.render_clean, {"dry_run": True, "candidates": [], "removed": [], "skipped": {}}),
        (views_admin.render_operation, {"operation_id": "op-1", "status": "completed"}),
        (
            views_admin.render_ready_inspect,
            {"shared_root": "/shared/a/.qexp", "owner_count": 0, "catalog_present": True},
        ),
        (views_admin.render_project_binding, {"shared_root": "/shared/a/.qexp", "consistent": True}),
        (views_admin.render_task_attempts, {"task_id": "t-1", "attempts": [], "total_count": 0}),
        (views_admin.render_task_attempt_show, {"task_id": "t-1", "attempt_id": "a-1", "phase": "succeeded"}),
        (
            views_admin.render_task_log_read,
            {"task_id": "t-1", "attempt_id": "a-1", "content": "", "offset": 0, "bytes_read": 0, "eof": True},
        ),
        (views_admin.render_upgrade_registry_status, {"schema_format": 7, "active_upgrade": False}),
        (views_admin.render_upgrade_advance, {"schema_format": 7, "active_upgrade": False}),
        (views_admin.render_upgrade_project, {"schema_format": 7, "active_upgrade": False}),
        (views_admin.render_upgrade_repair, {"schema_format": 7, "active_upgrade": False}),
    ]
    for fn, sample in samples:
        out_80 = fn(sample, _PLAIN_80)
        out_120 = fn(sample, _PLAIN_120)
        assert "\x1b[" not in out_80
        assert "\x1b[" not in out_120
        assert out_80.strip()
        assert out_120.strip()
        assert display_width(out_80.splitlines()[0]) <= 120


def test_render_project_up_deduplicates_agent_status() -> None:
    res = _proj_res("/shared/alpha")
    plan = UpPlan(
        project=res, runtime_root="/rt", register_project=True, start_agent=True, steps=("register", "start_agent")
    )

    started_out = views_lifecycle.render_project_up(
        UpResult(
            outcome="ready",
            plan=plan,
            completed_steps=("register", "start_agent"),
            agent_started=True,
            agent_status="started",
        ),
        _PLAIN_120,
    )
    assert started_out.count("Agent started") == 1

    already_running_out = views_lifecycle.render_project_up(
        UpResult(
            outcome="ready",
            plan=plan,
            completed_steps=("start_agent",),
            agent_started=True,
            agent_status="already_running",
        ),
        _PLAIN_120,
    )
    assert "Agent already running" in already_running_out
    assert "already_running" not in already_running_out
    assert "Agent started" not in already_running_out

    running_false_out = views_lifecycle.render_project_up(
        UpResult(
            outcome="ready",
            plan=plan,
            completed_steps=(),
            agent_started=False,
            agent_status="running",
        ),
        _PLAIN_120,
    )
    assert "Agent already running" in running_false_out
    assert "Agent running" not in running_false_out

    failed_out = views_lifecycle.render_project_up(
        UpResult(
            outcome="failed",
            plan=plan,
            completed_steps=(),
            agent_started=False,
            agent_status="failed",
        ),
        _PLAIN_120,
    )
    assert "Agent not started" in failed_out
    assert "Agent failed" in failed_out
