"""Wave-6 R6-C4 regression tests for CLI views, handlers, and clone workdir resolution."""

from __future__ import annotations

import io
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp.app.cli import dispatch, handlers_everyday, handlers_mgmt_admin  # noqa: F401
from qqtools.plugins.qexp.app.cli.dispatch import CliRuntimeContext
from qqtools.plugins.qexp.app.cli.output.registry import RenderContext
from qqtools.plugins.qexp.app.cli.output.views_health import render_gpu_policy, render_scheduler_diagnostics
from qqtools.plugins.qexp.app.commands import submission
from qqtools.plugins.qexp.app.commands.models import OperationalError, ProjectResolution, UpPlan, UsageError
from qqtools.plugins.qexp.app.queries.models import ReadyIndexInspectView
from qqtools.plugins.qexp.kernel import (
    GroupName,
    Incarnation,
    MachineName,
    PlacementMode,
    PrincipalCapabilities,
    PrincipalKind,
    ProjectId,
    ProofVerdict,
    RuntimeId,
    TaskId,
    TaskPlacement,
    VerifiedActor,
)
from qqtools.plugins.qexp.projections.coverage.vector import CoverageEnvelope, CoverageState
from qqtools.plugins.qexp.storage import StorageError


def _render_ctx() -> RenderContext:
    return RenderContext(color=False, unicode=False, terminal_width=120, is_tty=False, details=False, quiet=False)


def _make_ctx(
    tmp_path: Path,
    *,
    project_arg: str | None = None,
    cwd: Path | None = None,
    yes: bool = True,
) -> CliRuntimeContext:
    return CliRuntimeContext(
        runtime_root=tmp_path / "rt",
        expected_machine=None,
        project_arg=project_arg,
        output_format="human",
        details=False,
        quiet=False,
        yes=yes,
        no_input=True,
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
# T3-P1-1: render_scheduler_diagnostics repair dry-run and apply payloads
# ---------------------------------------------------------------------------


def test_t3_p1_1_diag_repair_dry_run_counts_dict_items() -> None:
    payload = {"dry_run": True, "active": {"items": [{"kind": "fault"}, {"kind": "stale"}]}}
    out = render_scheduler_diagnostics(payload, _render_ctx())
    assert "Active diagnostic entries: 2" in out
    assert "No diagnostic entries." not in out


def test_t3_p1_1_diag_repair_dry_run_accepts_list_active() -> None:
    payload = {"dry_run": True, "active": [{"kind": "fault"}]}
    out = render_scheduler_diagnostics(payload, _render_ctx())
    assert "Active diagnostic entries: 1" in out


def test_t3_p1_1_diag_repair_apply_renders_changed_and_actions() -> None:
    payload = {"runtime_root": "/rt", "actions": ["reset_faults", "cleared_stale_instance"], "changed": True}
    out = render_scheduler_diagnostics(payload, _render_ctx())
    assert "Agent diagnostics repair" in out
    assert "Changed: yes" in out
    assert "reset_faults" in out
    assert "cleared_stale_instance" in out
    assert "No diagnostic entries." not in out


def test_t3_p1_1_diag_repair_apply_no_changes() -> None:
    payload = {"runtime_root": "/rt", "actions": [], "changed": False}
    out = render_scheduler_diagnostics(payload, _render_ctx())
    assert "Agent diagnostics repair" in out
    assert "Changed: no" in out
    assert "No diagnostic entries." not in out


def test_t3_p1_1_diag_repair_preserves_legacy_repaired_shape() -> None:
    payload = {"repaired": True, "removed_files": ["telemetry.json"]}
    out = render_scheduler_diagnostics(payload, _render_ctx())
    assert "Repaired: yes (1 file(s) updated)" in out


# ---------------------------------------------------------------------------
# T3-P1-2: _admin_ready_inspect --limit validation and owners slicing
# ---------------------------------------------------------------------------


def _sample_ready_view(tmp_path: Path, count: int = 4) -> ReadyIndexInspectView:
    return ReadyIndexInspectView(
        coverage=CoverageEnvelope(state=CoverageState.VERIFIED, verdict=ProofVerdict.VERIFIED),
        shared_root=str(tmp_path / "proj" / ".qexp"),
        owner_count=count,
        owners=tuple({"scope_key": f"s{i}", "healthy": True} for i in range(count)),
        dirty_scopes=(),
        catalog_present=True,
    )


def test_t3_p1_2_admin_ready_inspect_slices_owners_and_validates_bounds(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path, project_arg=str(tmp_path / "proj"))
    proj = _proj_res(tmp_path)
    view = _sample_ready_view(tmp_path, count=4)
    with (
        patch.object(handlers_mgmt_admin, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_mgmt_admin, "make_query_facade", return_value=object()),
        patch.object(handlers_mgmt_admin, "inspect_ready_index", return_value=view),
    ):
        res = handlers_mgmt_admin._admin_ready_inspect(SimpleNamespace(limit=2), ctx)
        assert isinstance(res.payload, dict)
        assert len(res.payload["owners"]) == 2
        assert [o["scope_key"] for o in res.payload["owners"]] == ["s0", "s1"]

        with pytest.raises(UsageError) as exc_low:
            handlers_mgmt_admin._admin_ready_inspect(SimpleNamespace(limit=0), ctx)
        assert exc_low.value.code == "invalid_argument"

        with pytest.raises(UsageError) as exc_high:
            handlers_mgmt_admin._admin_ready_inspect(SimpleNamespace(limit=201), ctx)
        assert exc_high.value.code == "invalid_argument"


# ---------------------------------------------------------------------------
# T3-P1-3: render_gpu_policy receipt reads configured_gpu_ids
# ---------------------------------------------------------------------------


def test_t3_p1_3_render_gpu_policy_shows_configured_gpu_ids() -> None:
    payload = {
        "key": "gpu_policy",
        "changed": True,
        "new_value": {"mode": "explicit", "configured_gpu_ids": [0, 1]},
    }
    out = render_gpu_policy(payload, _render_ctx())
    assert "Policy 0,1" in out
    assert "Policy explicit" not in out


def test_t3_p1_3_render_gpu_policy_auto_mode() -> None:
    payload = {
        "key": "gpu_policy",
        "changed": False,
        "new_value": {"mode": "auto", "configured_gpu_ids": None},
    }
    out = render_gpu_policy(payload, _render_ctx())
    assert "Policy auto" in out


# ---------------------------------------------------------------------------
# T3-P1-4: clone_task working_directory expansion, cwd base, and validation
# ---------------------------------------------------------------------------


def _fake_clone_source(wd: str = "/orig/dir") -> dict[str, Any]:
    return {
        "command": ("echo", "hi"),
        "working_directory": wd,
        "requested_gpus": 1,
        "requested_cpus": None,
        "name": "t1",
        "group_name": GroupName("g1"),
        "placement": TaskPlacement(mode=PlacementMode.GROUP),
        "priority": "normal",
        "depends_on_task_ids": (),
        "env": None,
        "env_capture": None,
        "live_progress": None,
        "extra_spec": {},
    }


def test_t3_p1_4_clone_task_expands_tilde_and_resolves_against_cwd(tmp_path: Path) -> None:
    captured_wds: list[str] = []

    def _capture_submit(request: Any, **kwargs: Any) -> Any:
        captured_wds.append(request.items[0].working_directory)
        return SimpleNamespace(task_ids=("t_new",))

    base_cwd = tmp_path / "custom_cwd"
    with (
        patch.object(submission, "_read_clone_source", return_value=_fake_clone_source()),
        patch.object(submission, "submit_tasks", side_effect=_capture_submit),
    ):
        submission.clone_task(
            TaskId("0123456789ab"),
            shared_root=tmp_path / "proj" / ".qexp",
            actor=_actor(),
            working_directory="sub/dir",
            cwd=base_cwd,
        )
        submission.clone_task(
            TaskId("0123456789ab"),
            shared_root=tmp_path / "proj" / ".qexp",
            actor=_actor(),
            working_directory="~/exp",
            cwd=base_cwd,
        )

    assert captured_wds[0] == str(base_cwd / "sub" / "dir")
    assert captured_wds[1] == os.path.expanduser("~/exp")


@pytest.mark.parametrize("bad_wd", ["", "/tmp/bad\x00path"])
def test_t3_p1_4_clone_task_rejects_empty_and_nul_workdir(tmp_path: Path, bad_wd: str) -> None:
    with patch.object(submission, "_read_clone_source", return_value=_fake_clone_source()):
        with pytest.raises(UsageError) as exc_info:
            submission.clone_task(
                TaskId("0123456789ab"),
                shared_root=tmp_path / "proj" / ".qexp",
                actor=_actor(),
                working_directory=bad_wd,
                cwd=tmp_path,
            )
    assert exc_info.value.code == "invalid_working_directory"


# ---------------------------------------------------------------------------
# T3-P2-1: _porcelain_retry wraps target-collection observation errors
# ---------------------------------------------------------------------------


def test_t3_p2_1_porcelain_retry_wraps_observation_error(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    proj = _proj_res(tmp_path)
    args = SimpleNamespace(targets=["@failed"], group=None, supersede_attempt=None)
    with (
        patch.object(handlers_everyday, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_everyday, "make_query_facade", return_value=object()),
        patch.object(handlers_everyday, "collect_frozen_targets", side_effect=StorageError("disk read failed")),
    ):
        with pytest.raises(OperationalError) as exc_info:
            handlers_everyday._porcelain_retry(args, ctx)
    assert exc_info.value.code == "coverage_unverified"
    assert exc_info.value.details.get("empty_items_on_observation_error") is True


# ---------------------------------------------------------------------------
# T3-P2-2: _porcelain_up honors -p /path --adopt-existing
# ---------------------------------------------------------------------------


def test_t3_p2_2_porcelain_up_adopt_existing_accepts_project_flag(tmp_path: Path) -> None:
    proj = _proj_res(tmp_path)
    ctx = _make_ctx(tmp_path, project_arg=str(proj.project_root), yes=True)
    args = SimpleNamespace(path=None, adopt_existing=True, up_machine=None, init=False)
    fake_plan = UpPlan(project=proj, runtime_root=str(tmp_path / "rt"), steps=(), init_project=False)
    fake_res = SimpleNamespace(to_dict=lambda: {"status": "ok"}, changed=False, outcome="ready", warnings=())
    with (
        patch.object(handlers_everyday, "plan_up", return_value=fake_plan) as mock_plan,
        patch.object(handlers_everyday, "execute_up", return_value=fake_res) as mock_exec,
    ):
        handlers_everyday._porcelain_up(args, ctx)
    assert mock_plan.call_args.args[1] == str(proj.project_root)
    assert mock_exec.call_args.kwargs["allow_supersede"] is True


def test_t3_p2_2_porcelain_up_adopt_existing_rejects_no_explicit_target(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path, project_arg=None, yes=True)
    args = SimpleNamespace(path=None, adopt_existing=True, up_machine=None, init=False)
    with pytest.raises(UsageError) as exc_info:
        handlers_everyday._porcelain_up(args, ctx)
    assert exc_info.value.code == "invalid_adopt_scope"


# ---------------------------------------------------------------------------
# T3-P2-3: _agent_config_set rejects empty/whitespace --name
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_name", ["", "   "])
def test_t3_p2_3_agent_config_set_rejects_blank_name(tmp_path: Path, bad_name: str) -> None:
    ctx = _make_ctx(tmp_path)
    args = SimpleNamespace(
        name=bad_name,
        agent_mode=None,
        external_vram_policy=None,
        external_vram_threshold_mib=None,
        log_max_size=None,
    )
    with pytest.raises(UsageError) as exc_info:
        handlers_mgmt_admin._agent_config_set(args, ctx)
    assert exc_info.value.code == "invalid_machine_name"
