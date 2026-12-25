"""Wave-7 R7-C5 regression tests for CLI handlers and output views."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp.app.cli.dispatch import CliRuntimeContext

# isort: split
from qqtools.plugins.qexp.app.cli import handlers_everyday, handlers_mgmt_admin
from qqtools.plugins.qexp.app.cli.output.registry import RenderContext
from qqtools.plugins.qexp.app.cli.output.views_health import render_agent_readiness, render_gpu_policy
from qqtools.plugins.qexp.app.cli.output.views_lifecycle import render_config, render_context, render_machine_init
from qqtools.plugins.qexp.app.commands.models import (
    ConfigUpdateResult,
    OperationalError,
    ProjectResolution,
    UpPlan,
    UpResult,
    UsageError,
)
from qqtools.plugins.qexp.kernel import (
    Incarnation,
    MachineName,
    PrincipalCapabilities,
    PrincipalKind,
    ProjectId,
    RuntimeId,
    VerifiedActor,
)


def _render_ctx(*, details: bool = False) -> RenderContext:
    return RenderContext(color=False, unicode=False, terminal_width=120, is_tty=False, details=details, quiet=False)


def _make_ctx(
    tmp_path: Path,
    *,
    project_arg: str | None = None,
    cwd: Path | None = None,
    yes: bool = True,
    no_input: bool = True,
) -> CliRuntimeContext:
    return CliRuntimeContext(
        runtime_root=tmp_path / "rt",
        expected_machine=None,
        project_arg=project_arg,
        output_format="human",
        details=False,
        quiet=False,
        yes=yes,
        no_input=no_input,
        color=False,
        unicode=False,
        terminal_width=120,
        is_tty=False,
        stdin=io.StringIO(""),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        cwd=cwd if cwd is not None else tmp_path,
        env={},
    )


def _proj_res(tmp_path: Path, *, machine: str = "alpha") -> ProjectResolution:
    return ProjectResolution(
        project_root=tmp_path / "proj",
        shared_root=tmp_path / "proj" / ".qexp",
        project_id=ProjectId("prj_0000000000000001"),
        source="explicit",
        machine_name=MachineName(machine),
    )


def _actor(machine: str = "alpha") -> VerifiedActor:
    return VerifiedActor(
        principal=PrincipalKind.CLI,
        machine_name=MachineName(machine),
        runtime_id=RuntimeId("a" * 64),
        registration_generation=Incarnation("gen-1"),
        capabilities=PrincipalCapabilities.SUBMIT_WORK | PrincipalCapabilities.OBSERVE,
    )


# ---------------------------------------------------------------------------
# T3-P1-1: _admin_binding resolves default/current project when omitted
# ---------------------------------------------------------------------------


def test_t3_p1_1_admin_binding_resolves_implicit_project(tmp_path: Path) -> None:
    proj = _proj_res(tmp_path)
    ctx = _make_ctx(tmp_path)
    args = SimpleNamespace(selector=None, project=None)
    calls: list[dict[str, object]] = []

    def _fake_inspect(_facade: object, **kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        return {"ok": True}

    with (
        patch.object(handlers_mgmt_admin, "resolve_project_ctx", return_value=proj) as mock_resolve,
        patch.object(handlers_mgmt_admin, "make_query_facade", return_value=object()),
        patch.object(handlers_mgmt_admin, "inspect_binding", side_effect=_fake_inspect),
    ):
        out = handlers_mgmt_admin._admin_binding(args, ctx)

    assert out.exit_code == 0
    mock_resolve.assert_called_once_with(ctx)
    assert calls == [{"project_id": proj.project_id, "shared_root": proj.shared_root, "runtime_root": tmp_path / "rt"}]


def test_t3_p1_1_admin_binding_falls_back_when_no_project_resolvable(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    args = SimpleNamespace(selector=None, project=None)
    calls: list[dict[str, object]] = []

    def _fake_inspect(_facade: object, **kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        return {"ok": False}

    with (
        patch.object(
            handlers_mgmt_admin,
            "resolve_project_ctx",
            side_effect=OperationalError("no project", code="project_not_found"),
        ),
        patch.object(handlers_mgmt_admin, "make_query_facade", return_value=object()),
        patch.object(handlers_mgmt_admin, "inspect_binding", side_effect=_fake_inspect),
    ):
        handlers_mgmt_admin._admin_binding(args, ctx)

    assert calls == [{"runtime_root": tmp_path / "rt"}]


# ---------------------------------------------------------------------------
# T3-P1-2: render_machine_init recognizes replaced=True and archive_dir
# ---------------------------------------------------------------------------


def test_t3_p1_2_render_machine_init_replaced_and_archive_dir() -> None:
    payload = {
        "runtime_root": "/rt",
        "runtime_id": "c" * 64,
        "old_runtime_id": "b" * 64,
        "machine_name": "gpu-3",
        "agent_mode": "on_demand",
        "lifecycle_state": "STOPPED",
        "registry_revision": 4,
        "binding_count": 2,
        "replaced": True,
        "archive_dir": "/rt/archive-2026",
    }
    out = render_machine_init(payload, _render_ctx())
    assert "reinitialized" in out
    assert "Shared project records preserved." in out
    assert "Archive /rt/archive-2026" in out


# ---------------------------------------------------------------------------
# T3-P1-3: _use selector conflict & render_context clear/set actions
# ---------------------------------------------------------------------------


def test_t3_p1_3_use_conflicting_positional_and_project_flag(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path, project_arg="/projB")
    args = SimpleNamespace(show=False, clear=False, use_path="/projA", project="/projB")
    with pytest.raises(UsageError) as exc_info:
        handlers_everyday._use(args, ctx)
    assert exc_info.value.code == "conflicting_project_selector"


def test_t3_p1_3_use_clear_rejects_explicit_selector(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    args = SimpleNamespace(show=False, clear=True, use_path="/projA", project=None)
    with pytest.raises(UsageError) as exc_info:
        handlers_everyday._use(args, ctx)
    assert exc_info.value.code == "conflicting_flags"


def test_t3_p1_3_render_context_actual_clear_and_set_actions() -> None:
    cleared_true = render_context({"action": "clear", "cleared": True}, _render_ctx())
    assert "Cleared saved default project." in cleared_true

    cleared_false = render_context({"action": "clear", "cleared": False}, _render_ctx())
    assert "Default project is already clear." in cleared_false

    selected = render_context({"action": "set", "shared_root": "/work/proj/.qexp"}, _render_ctx())
    assert "Selected default project:" in selected
    assert "/work/proj" in selected


# ---------------------------------------------------------------------------
# T3-P1-4: render_config handles {"updates": [...]} cleanly
# ---------------------------------------------------------------------------


def test_t3_p1_4_render_config_updates_list() -> None:
    updates = [
        ConfigUpdateResult(
            scope="agent",
            key="machine_name",
            previous_value="old-host",
            new_value="new-host",
            changed=True,
            source_path="/rt/machine.json",
            warnings=("restart recommended",),
        ).to_dict(),
        ConfigUpdateResult(
            scope="agent",
            key="agent_mode",
            previous_value="on_demand",
            new_value="on_demand",
            changed=False,
            source_path="/rt/machine.json",
        ).to_dict(),
    ]
    plain = render_config({"updates": updates}, _render_ctx(details=False))
    assert "Config machine_name" in plain
    assert "updated" in plain
    assert "old-host" in plain
    assert "new-host" in plain
    assert "restart recommended" in plain
    assert "Config agent_mode" in plain
    assert "unchanged" in plain
    assert "/rt/machine.json" not in plain

    det = render_config({"updates": updates}, _render_ctx(details=True))
    assert "/rt/machine.json" in det

    empty = render_config({"updates": []}, _render_ctx())
    assert "No configuration values." in empty


# ---------------------------------------------------------------------------
# T3-P1-5: _porcelain_up confirms --adopt-existing even when plan.steps is empty
# ---------------------------------------------------------------------------


def test_t3_p1_5_porcelain_up_adopt_existing_requires_confirmation_without_yes(tmp_path: Path) -> None:
    proj = _proj_res(tmp_path)
    ctx = _make_ctx(tmp_path, yes=False, no_input=True)
    args = SimpleNamespace(path=str(proj.project_root), adopt_existing=True, init=False, up_machine=None)
    plan = UpPlan(project=proj, runtime_root=tmp_path / "rt", steps=(), init_project=False)

    with (
        patch.object(handlers_everyday, "plan_up", return_value=plan),
        patch.object(handlers_everyday, "execute_up") as mock_exec,
    ):
        with pytest.raises(UsageError) as exc_info:
            handlers_everyday._porcelain_up(args, ctx)
        assert exc_info.value.code == "confirmation_required"
        mock_exec.assert_not_called()


def test_t3_p1_5_porcelain_up_adopt_existing_proceeds_with_yes(tmp_path: Path) -> None:
    proj = _proj_res(tmp_path)
    ctx = _make_ctx(tmp_path, yes=True, no_input=True)
    args = SimpleNamespace(path=str(proj.project_root), adopt_existing=True, init=False, up_machine=None)
    plan = UpPlan(project=proj, runtime_root=tmp_path / "rt", steps=(), init_project=False)
    res = UpResult(outcome="ready", plan=plan)

    with (
        patch.object(handlers_everyday, "plan_up", return_value=plan),
        patch.object(handlers_everyday, "execute_up", return_value=res) as mock_exec,
    ):
        out = handlers_everyday._porcelain_up(args, ctx)

    assert out.exit_code == 0
    mock_exec.assert_called_once()


# ---------------------------------------------------------------------------
# T3-P1-6: _admin_clean returns exit_code=1 when blocked_obligations non-empty
# ---------------------------------------------------------------------------


def test_t3_p1_6_admin_clean_exits_nonzero_on_blocked_obligations(tmp_path: Path) -> None:
    proj = _proj_res(tmp_path)
    ctx = _make_ctx(tmp_path, project_arg=str(proj.project_root))
    args = SimpleNamespace(max_work_items=None, dry_run=False, waive_unregistered_machines=())

    with (
        patch.object(handlers_mgmt_admin, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_mgmt_admin, "_bound_actor", return_value=_actor()),
        patch.object(handlers_mgmt_admin, "_collect_clean_candidates", return_value=(["t1"], "verified", None)),
        patch.object(
            handlers_mgmt_admin,
            "clean_project",
            return_value={"blocked_obligations": [{"id": "ob-1", "reason": "intervention"}]},
        ),
    ):
        out = handlers_mgmt_admin._admin_clean(args, ctx)

    assert out.exit_code == 1


def test_t3_p1_6_admin_clean_exits_zero_when_unblocked(tmp_path: Path) -> None:
    proj = _proj_res(tmp_path)
    ctx = _make_ctx(tmp_path, project_arg=str(proj.project_root))
    args = SimpleNamespace(max_work_items=None, dry_run=False, waive_unregistered_machines=())

    with (
        patch.object(handlers_mgmt_admin, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_mgmt_admin, "_bound_actor", return_value=_actor()),
        patch.object(handlers_mgmt_admin, "_collect_clean_candidates", return_value=(["t1"], "verified", None)),
        patch.object(handlers_mgmt_admin, "clean_project", return_value={"blocked_obligations": []}),
    ):
        out = handlers_mgmt_admin._admin_clean(args, ctx)

    assert out.exit_code == 0


# ---------------------------------------------------------------------------
# T3-P2-1: render_gpu_policy renders "Policy none" for explicit empty list
# ---------------------------------------------------------------------------


def test_t3_p2_1_render_gpu_policy_explicit_empty_list() -> None:
    payload = {
        "key": "gpu_policy",
        "changed": True,
        "new_value": {"mode": "explicit", "configured_gpu_ids": []},
    }
    out = render_gpu_policy(payload, _render_ctx())
    assert "Policy none" in out
    assert "Policy explicit" not in out


# ---------------------------------------------------------------------------
# T3-P2-2: render_agent_readiness renders "unknown" for write_eligible=None
# ---------------------------------------------------------------------------


def test_t3_p2_2_render_agent_readiness_write_eligible_tri_state() -> None:
    payload = {
        "ready": True,
        "projects": [
            {"project_id": "prj_yes", "state": "ready", "write_eligible": True},
            {"project_id": "prj_no", "state": "blocked", "write_eligible": False},
            {"project_id": "prj_unk", "state": "enabled", "write_eligible": None},
        ],
    }
    out = render_agent_readiness(payload, _render_ctx())
    lines = {line.split()[0]: line for line in out.splitlines() if line.strip()}
    assert "yes" in lines["prj_yes"]
    assert "no" in lines["prj_no"]
    assert lines["prj_unk"].split()[-1] == "unknown"


# ---------------------------------------------------------------------------
# T3-P2-3: _task_placement_set wraps MachineName ValidationError into UsageError
# ---------------------------------------------------------------------------


def test_t3_p2_3_task_placement_set_invalid_machine_name_raises_usage_error(tmp_path: Path) -> None:
    proj = _proj_res(tmp_path)
    ctx = _make_ctx(tmp_path, project_arg=str(proj.project_root))
    args = SimpleNamespace(targets=["t1"], group_pool=False, placement_workers=["bad name!"], dry_run=True)

    with (
        patch.object(handlers_mgmt_admin, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_mgmt_admin, "_bound_actor", return_value=_actor()),
        patch.object(handlers_mgmt_admin, "_freeze_write", return_value=["t1"]),
    ):
        with pytest.raises(UsageError) as exc_info:
            handlers_mgmt_admin._task_placement_set(args, ctx)

    assert exc_info.value.code == "invalid_machine_name"
