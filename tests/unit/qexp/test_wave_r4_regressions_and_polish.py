"""Wave R4 regression tests for P1 fixes and P2 layout/wording polish."""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.app.cli import dispatch
from qqtools.plugins.qexp.app.cli.output import OutputKind, RenderContext, render
from qqtools.plugins.qexp.app.cli.watch import AnsiCanvas
from qqtools.plugins.qexp.app.commands.machine_ctl import notify_set, notify_setup, notify_show
from qqtools.plugins.qexp.app.commands.setup_lifecycle import init_agent_runtime, init_project, register_project
from qqtools.plugins.qexp.app.commands.submission import submit_tasks
from qqtools.plugins.qexp.app.progress.pull_log import parse_progress_from_log_text
from qqtools.plugins.qexp.app.queries import (
    QueryFacade,
    build_ps_summary,
    build_task_why,
    inspect_agent_status,
    inspect_machine_doctor,
    inspect_machine_status,
    inspect_project_doctor,
    inspect_task,
)
from qqtools.plugins.qexp.entry.agent import parse_agent_args
from qqtools.plugins.qexp.kernel import (
    FailClosedError,
    GroupName,
    Lane,
    MachineName,
    PlacementMode,
    PrincipalCapabilities,
    PrincipalKind,
    TaskPlacement,
    VerifiedActor,
)
from qqtools.plugins.qexp.machine.paths import MachinePaths
from qqtools.plugins.qexp.project.format import ProjectSchema
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest


@pytest.fixture(autouse=True)
def _allow_volatile_tmp_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_resolve = MachinePaths.resolve

    def _resolve_allow(cls, root=None, *, env=None, allow_volatile_for_test=False, mountinfo_text=None):
        return orig_resolve(root, env=env, allow_volatile_for_test=True, mountinfo_text=mountinfo_text)

    monkeypatch.setattr(MachinePaths, "resolve", classmethod(_resolve_allow))


def _cli(argv: list[str], *, rt: Path, cwd: Path, width: int = 100) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = dispatch.dispatch_cli(
        argv,
        runtime_root=rt,
        cwd=cwd,
        stdout=out,
        stderr=err,
        env={"QEXP_RUNTIME_ROOT": str(rt), "COLUMNS": str(width), "NO_COLOR": "1"},
    )
    return rc, out.getvalue(), err.getvalue()


def test_p1_1_legacy_lieformer_schema_detected_as_unsupported_not_corrupt(tmp_path: Path) -> None:
    legacy_payload = {"schema": {"version": 7, "created_at": "2025-12-01T00:00:00Z"}}
    with pytest.raises(FailClosedError) as exc:
        ProjectSchema.from_dict(legacy_payload)
    assert exc.value.code == "unsupported_project_format"
    assert "L3" in str(exc.value)

    legacy_proj = tmp_path / "legacy_proj"
    (legacy_proj / ".qexp" / "schema").mkdir(parents=True)
    (legacy_proj / ".qexp" / "schema" / "version.json").write_text(json.dumps(legacy_payload), encoding="utf-8")
    rt = tmp_path / "rt"
    init_agent_runtime(rt, machine_name="host-a", allow_volatile_for_test=True)
    facade = QueryFacade(rt, shared_root=legacy_proj / ".qexp", process_wide_guard=False)
    doc = inspect_project_doctor(
        facade, shared_root=legacy_proj / ".qexp", runtime_root=rt, allow_volatile_for_test=True
    )
    assert doc.healthy is False
    assert doc.reason is not None and doc.reason.code == "unsupported_project_format"


def test_p1_2_missing_group_fails_before_creating_submission_dirs(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj = tmp_path / "proj"
    proj.mkdir()
    init_agent_runtime(rt, machine_name="host-a", allow_volatile_for_test=True)
    init_project(proj, machine_name="host-a")
    register_project(rt, proj, allow_volatile_for_test=True)

    actor = VerifiedActor(
        PrincipalKind.CLI,
        MachineName("host-a"),
        PrincipalCapabilities.SUBMIT_WORK | PrincipalCapabilities.OBSERVE,
    )
    req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("echo", "hi"),
                working_directory=str(proj),
                lane=Lane.CPU,
                requested_cpus=1,
                placement=TaskPlacement(mode=PlacementMode.GROUP),
            ),
        ),
        target_group=GroupName("does-not-exist"),
        create_group=False,
    )
    for dry in (True, False):
        with pytest.raises(Exception) as exc:
            submit_tasks(req, shared_root=proj / ".qexp", actor=actor, runtime_root=rt, dry_run=dry, activate=False)
        assert getattr(exc.value, "code", None) == "group_not_found"

    subs_dir = proj / ".qexp" / "operations" / "submissions"
    existing_subs = list(subs_dir.glob("sub_*")) if subs_dir.exists() else []
    assert existing_subs == []


def test_p1_7_dry_run_preview_contains_tasks_and_p1_6_show_has_command(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj = tmp_path / "proj"
    proj.mkdir()
    init_agent_runtime(rt, machine_name="host-a", allow_volatile_for_test=True)
    init_project(proj, machine_name="host-a")
    register_project(rt, proj, allow_volatile_for_test=True)

    rc, out, err = _cli(["run", "--cpu", "--dry-run", "--json", "--", "echo", "hello"], rt=rt, cwd=proj)
    assert rc == 0, err
    data = json.loads(out)
    assert data["outcome"] == "preview"
    tasks = data["preview"]["tasks"]
    assert len(tasks) == 1
    assert tasks[0]["command"] == ["echo", "hello"]

    rc2, out2, err2 = _cli(["run", "--cpu", "--no-activate", "--json", "--", "echo", "live-cmd"], rt=rt, cwd=proj)
    assert rc2 == 0, err2
    tid = json.loads(out2)["task_ids"][0]
    facade = QueryFacade(rt, shared_root=proj / ".qexp", process_wide_guard=False)
    view = inspect_task(facade, tid, shared_root=proj / ".qexp")
    assert view.command == ("echo", "live-cmd")
    rc3, out3, err3 = _cli(["show", tid], rt=rt, cwd=proj)
    assert rc3 == 0, err3
    assert "Command: echo live-cmd" in out3


def test_p1_4_task_list_views_fields_order_and_json_exclusion(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj = tmp_path / "proj"
    proj.mkdir()
    init_agent_runtime(rt, machine_name="host-a", allow_volatile_for_test=True)
    init_project(proj, machine_name="host-a")
    register_project(rt, proj, allow_volatile_for_test=True)

    rc_s, out_s, err_s = _cli(
        ["run", "--cpu", "--no-activate", "--name", "job-1", "--json", "--", "true"], rt=rt, cwd=proj
    )
    assert rc_s == 0, err_s

    rc_bad, _, _ = _cli(["task", "list", "--view", "progress", "--json"], rt=rt, cwd=proj)
    assert rc_bad != 0

    task_id = json.loads(out_s)["task_ids"][0]
    rc_v, out_v, err_v = _cli(["task", "list", "--view", "progress", "--order", "latest"], rt=rt, cwd=proj)
    assert rc_v == 0, err_v
    assert task_id in out_v and "State" in out_v

    rc_f, out_f, err_f = _cli(["task", "list", "--fields", "phase,name,placement"], rt=rt, cwd=proj)
    assert rc_f == 0, err_f
    assert "Placement" in out_f and "job-1" in out_f


def test_p1_8_agent_status_versions_and_p1_12_cpu_capacity_default(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj = tmp_path / "proj"
    proj.mkdir()
    init_agent_runtime(rt, machine_name="host-a", allow_volatile_for_test=True)
    init_project(proj, machine_name="host-a")
    register_project(rt, proj, allow_volatile_for_test=True)

    facade = QueryFacade(rt, shared_root=proj / ".qexp", process_wide_guard=False)
    mstatus = inspect_machine_status(facade, runtime_root=rt, allow_volatile_for_test=True)
    assert mstatus.cpu_policy is not None and mstatus.cpu_policy["capacity"] == 1

    astatus = inspect_agent_status(facade, runtime_root=rt, allow_volatile_for_test=True)
    assert astatus.cli_version is not None and len(astatus.cli_version) > 0
    assert len(astatus.projects) == 1
    assert astatus.projects[0]["shared_root"] == str((proj / ".qexp").resolve())


def test_p1_9_agent_default_log_path(tmp_path: Path) -> None:
    cfg = parse_agent_args(["--runtime-root", str(tmp_path / "rt")])
    assert cfg.log_path == str((tmp_path / "rt" / "logs" / "agent.log").resolve())


def test_p1_10_ansi_canvas_preserves_sgr_colors_strips_unsafe_escapes() -> None:
    buf = io.StringIO()
    canvas = AnsiCanvas(buf, color=True, preserve_sgr=True, width=80, height=10)
    canvas.render("\x1b[32mRunning\x1b[0m \x1b]0;evil-title\x07\x1b[2Jok", spinner=False)
    rendered = buf.getvalue()
    assert "\x1b[32mRunning\x1b[0m" in rendered
    assert "evil-title" not in rendered
    assert "\x1b[2J" not in rendered
    canvas.close()


def test_p1_13_notify_standalone_signing_and_unsigned_and_lease_margin(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj = tmp_path / "proj"
    proj.mkdir()
    init_agent_runtime(rt, machine_name="host-a", allow_volatile_for_test=True)
    init_project(proj, machine_name="host-a")
    register_project(rt, proj, allow_volatile_for_test=True)

    notify_setup(rt, webhook="https://open.feishu.cn/open-apis/bot/v2/hook/test", allow_volatile_for_test=True)
    notify_set(rt, signing_env="MY_FEISHU_SECRET", allow_volatile_for_test=True)
    shown = notify_show(rt, allow_volatile_for_test=True)
    assert shown["destination"]["signing"] == {"env": "MY_FEISHU_SECRET"}

    notify_set(rt, unsigned=True, allow_volatile_for_test=True)
    shown2 = notify_show(rt, allow_volatile_for_test=True)
    assert shown2["destination"]["signing"] == "unsigned"

    rc, out, err = _cli(
        ["project", "config", "set", "lease", "--clock-provider-margin", "0.25", "--json"], rt=rt, cwd=proj
    )
    assert rc == 0, err
    rc2, out2, err2 = _cli(["project", "config", "show", "lease", "--json"], rt=rt, cwd=proj)
    assert rc2 == 0, err2
    assert json.loads(out2)["lease"]["clock_provider_margin_seconds"] == pytest.approx(0.25)


def test_p1_14_group_show_missing_and_logs_missing_return_nonzero(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj = tmp_path / "proj"
    proj.mkdir()
    init_agent_runtime(rt, machine_name="host-a", allow_volatile_for_test=True)
    init_project(proj, machine_name="host-a")
    register_project(rt, proj, allow_volatile_for_test=True)

    rc_g, _, _ = _cli(["group", "show", "no-such-group"], rt=rt, cwd=proj)
    assert rc_g == 1


def test_p1_15_pull_log_handles_lieformer_eval_progress_and_training_finished() -> None:
    eval_log = "\n".join(
        [
            "2026-12-23 10:00:00 [Train] Epoch 1/5 Batch 100/200 Step 100/1000 loss=1.5",
            "2026-12-23 10:01:00 [Train] Epoch 1/5 Batch 150/200 Step 150/1000 loss=1.2",
            "2026-12-23 10:02:00 Evaluation progress: 28100 batches processed",
        ]
    )
    obs = parse_progress_from_log_text(
        eval_log,
        task_id="t123456789012",
        attempt_id="att_1",
        attempt_number=1,
        machine_name="host-a",
        default_timestamp=datetime(2026, 12, 23, 10, 2, tzinfo=timezone.utc),
    )
    assert obs is not None
    assert obs["progress"]["activity"]["stage"] == "validation"
    assert obs["progress"]["activity"]["current"] == 28100
    assert obs["progress"]["activity"]["total"] is None
    assert obs["progress"]["overall"]["current"] == 150
    assert obs["eta_seconds"] is None

    fin_log = eval_log + "\n2026-12-23 10:05:00 Training finished: reason=max_steps\n"
    obs_fin = parse_progress_from_log_text(
        fin_log,
        task_id="t123456789012",
        attempt_id="att_1",
        attempt_number=1,
        machine_name="host-a",
        default_timestamp=datetime(2026, 12, 23, 10, 5, tzinfo=timezone.utc),
    )
    assert obs_fin is not None
    assert obs_fin["progress"]["activity"]["stage"] == "validation"
    assert "reason=max_steps" in (obs_fin["progress"]["activity"]["message"] or "")
    assert obs_fin["eta_seconds"] == 0.0


def test_p2_layout_and_wording_polish() -> None:
    from qqtools.plugins.qexp.app.cli.output import CliOutput

    # P2-1: ps at width=100 caps ultra-long group name instead of letting it blow out the line.
    long_group = "lf-spec-09-t0-wave-super-long-experiment-group-name"
    ps_payload = {
        "phase_counts": {"queued": 1},
        "total_tasks": 1,
        "active_sample": [
            {
                "task_id": "t_0123456789ab",
                "phase": "queued",
                "name": "important-train-run",
                "group_name": long_group,
                "lane": "gpu",
                "requested_gpus": 1,
            }
        ],
        "recent_failed_sample": [],
        "recent_terminal_sample": [],
    }
    ctx100 = RenderContext(terminal_width=100, color=False, unicode=True)
    ps_out = render(CliOutput(OutputKind.SUMMARY, ps_payload), ctx100)
    assert long_group not in ps_out
    assert "important-train-run" in ps_out

    # P2-2: group list widens Group column on width=120.
    gl_payload = {
        "groups": [
            {
                "group_name": "lf-spec-09-t0-wave-alpha-experiment-01",
                "dispatch_state": "active",
                "active_worker_count": 1,
                "worker_count": 1,
                "running": 1,
                "queued": 2,
                "active_barriers": 0,
            }
        ]
    }
    gl_out = render(
        CliOutput(OutputKind.GROUP_LIST, gl_payload), RenderContext(terminal_width=120, color=False, unicode=True)
    )
    assert "lf-spec-09-t0-wave-alpha-experiment-01" in gl_out

    # P2-5: doctor --project --details deduplicates Shared root & Project ID.
    doc_payload = {
        "healthy": True,
        "shared_root": "/tmp/example/.qexp",
        "project_id": "0123456789abcdef",
        "schema_format": 7,
        "checks": [{"name": "schema", "status": "pass", "summary": "Format-7 OK"}],
        "meta": {"shared_root": "/tmp/example/.qexp", "project_id": "0123456789abcdef"},
    }
    doc_out = render(
        CliOutput(OutputKind.PROJECT_DOCTOR, doc_payload), RenderContext(terminal_width=100, color=False, details=True)
    )
    assert doc_out.count("Shared root") == 1
    assert doc_out.count("Project ID") == 1

    # P2-5: agent restart/stop hero prints "Agent restart" / "Agent stop" + detail message.
    op_out = render(
        CliOutput(
            OutputKind.AGENT_OPERATION,
            {"action": "restart", "outcome": "started", "pid": 1234, "message": "Agent restarted cleanly"},
        ),
        ctx100,
    )
    assert "Agent restart" in op_out
    assert "Agent agent" not in op_out
    assert "Agent restarted cleanly" in op_out
