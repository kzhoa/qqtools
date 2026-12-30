"""End-to-end CLI and view tests for qexp queue priority."""

from __future__ import annotations

import io
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.app.cli import completion, dispatch
from qqtools.plugins.qexp.app.cli.output import views_queue, views_task
from qqtools.plugins.qexp.app.cli.output.registry import OutputKind, RenderContext
from qqtools.plugins.qexp.app.cli.parser import build_parser
from qqtools.plugins.qexp.app.cli.spec import get_command_spec
from qqtools.plugins.qexp.app.commands import activation as cmd_activation
from qqtools.plugins.qexp.app.commands import submission as cmd_submission
from qqtools.plugins.qexp.app.commands.setup_lifecycle import init_agent_runtime, init_project, register_project
from qqtools.plugins.qexp.entry import cli as entry_cli
from qqtools.plugins.qexp.kernel import MachineName
from qqtools.plugins.qexp.machine.paths import MachinePaths


def _run_cli(
    argv: list[str],
    *,
    cwd: Path,
    runtime_root: Path,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    rc = entry_cli.main(
        argv,
        runtime_root=runtime_root,
        stdin=io.StringIO(""),
        stdout=out,
        stderr=err,
        cwd=cwd,
        env=env or {},
    )
    return rc, out.getvalue(), err.getvalue()


@pytest.fixture()
def cli_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    proj_root = tmp_path / "proj"
    rt_root = tmp_path / "rt"
    proj_root.mkdir()
    rt_root.mkdir()
    resolved_rt_root = Path(os.path.realpath(rt_root))

    orig_resolve = MachinePaths.resolve

    def _resolve_for_cli_project(
        cls: type[MachinePaths],
        root: Path | str | None = None,
        *,
        env: Mapping[str, str] | None = None,
        allow_volatile_for_test: bool = False,
        mountinfo_text: str | None = None,
    ) -> MachinePaths:
        effective_allow = allow_volatile_for_test
        if not effective_allow:
            env_map = os.environ if env is None else env
            raw_target: Path | str | None = root
            if raw_target is None:
                env_val = env_map.get("QEXP_MACHINE_RUNTIME_ROOT")
                raw_target = env_val if isinstance(env_val, str) and env_val.strip() else None
            if raw_target is not None:
                try:
                    if Path(os.path.realpath(os.fspath(raw_target))) == resolved_rt_root:
                        effective_allow = True
                except OSError:
                    pass
        return orig_resolve(
            root,
            env=env,
            allow_volatile_for_test=effective_allow,
            mountinfo_text=mountinfo_text,
        )

    def _stub_ensure_local_agent_active(*args: Any, **kwargs: Any) -> cmd_activation.ActivationResult:
        return cmd_activation.ActivationResult(
            outcome="already_running",
            instance_id="0" * 32,
            pid=1,
            detail="unit_test_stub",
        )

    monkeypatch.setattr(MachinePaths, "resolve", classmethod(_resolve_for_cli_project))
    # Prevent unit tests from spawning real detached background agent daemons into rt_root.
    monkeypatch.setattr(cmd_activation, "ensure_local_agent_active", _stub_ensure_local_agent_active)
    monkeypatch.setattr(cmd_submission, "ensure_local_agent_active", _stub_ensure_local_agent_active)

    init_agent_runtime(rt_root, machine_name=MachineName("m1"), agent_mode="daemon", allow_volatile_for_test=True)
    res = init_project(proj_root, machine_name=MachineName("m1"))
    register_project(rt_root, res.shared_root, enabled=True, machine_name=MachineName("m1"))
    yield proj_root, rt_root


def test_parser_and_completion_priority_and_expedite() -> None:
    parser = build_parser()
    assert parser.parse_args(["group", "create", "g1", "--priority", "high"]).priority == "high"
    assert parser.parse_args(["group", "create", "g1"]).priority == "normal"
    assert parser.parse_args(["group", "set", "g1", "--priority", "low"]).priority == "low"
    assert parser.parse_args(["group", "set", "g1", "--live-progress"]).live_progress_choice is True
    assert parser.parse_args(["task", "expedite", "tsk_0123456789abcdef"]).clear is False
    assert parser.parse_args(["task", "expedite", "tsk_0123456789abcdef", "--clear", "--dry-run"]).clear is True
    assert parser.parse_args(["run", "--expedite", "--", "echo", "hi"]).expedite is True
    assert parser.parse_args(["clone", "@last", "--expedite"]).expedite is True

    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["group", "create", "g1", "--priority", "urgent"])
    assert exc.value.code == 2

    # Dry-run read-only guard allowlist
    ns = parser.parse_args(["task", "expedite", "tsk_0123456789abcdef", "--dry-run"])
    spec = get_command_spec(ns)
    assert spec is not None
    assert dispatch.is_pure_read_only(spec, ns) is True

    # Completion offers @last only for task expedite (no @queued)
    assert completion.complete_tokens(["qexp", "task", "expedite", "@"]) == ("@last",)
    assert set(completion.complete_tokens(["qexp", "group", "set", "g1", "--priority", ""])) == {
        "low",
        "normal",
        "high",
    }


def test_group_create_and_set_priority_cli_end_to_end(cli_project: tuple[Path, Path]) -> None:
    proj_root, rt_root = cli_project
    base = ["-p", str(proj_root)]

    # group create with --priority high
    rc, out, _ = _run_cli(
        [*base, "group", "create", "g1", "--priority", "high", "--json"], cwd=proj_root, runtime_root=rt_root
    )
    assert rc == 0, out
    data = json.loads(out)
    assert data["priority"] == "high"

    # group set with no flags -> exit 2
    rc, out, err = _run_cli([*base, "group", "set", "g1", "--json"], cwd=proj_root, runtime_root=rt_root)
    assert rc == 2
    assert "empty_group_config_update" in (out + err)

    # group set --live-progress alone preserves group-progress-policy
    rc, out, _ = _run_cli(
        [*base, "group", "set", "g1", "--live-progress", "--json"], cwd=proj_root, runtime_root=rt_root
    )
    assert rc == 0, out
    data = json.loads(out)
    assert data["applies_to"] == "new_submissions"
    assert data["live_progress"] is True
    assert "progress_policy" in data

    # group set --priority low emits group-state-change with applies_to
    rc, out, _ = _run_cli(
        [*base, "group", "set", "g1", "--priority", "low", "--json"], cwd=proj_root, runtime_root=rt_root
    )
    assert rc == 0, out
    data = json.loads(out)
    assert data["action"] == "set"
    assert data["priority"] == "low"
    assert data["applies_to"] == "existing_and_new_tasks"

    # combined group set --priority high --live-progress preserves applies_to
    rc, out, _ = _run_cli(
        [*base, "group", "set", "g1", "--priority", "high", "--live-progress", "--json"],
        cwd=proj_root,
        runtime_root=rt_root,
    )
    assert rc == 0, out
    data = json.loads(out)
    assert data["priority"] == "high"
    assert data["applies_to"] == "existing_and_new_tasks"
    assert data["live_progress"] is True
    assert "progress_policy" in data
    assert data["progress_applies_to"] == "new_submissions"

    # restore low for subsequent assertions
    rc, out, _ = _run_cli(
        [*base, "group", "set", "g1", "--priority", "low", "--json"], cwd=proj_root, runtime_root=rt_root
    )
    assert rc == 0, out

    # human group list & group show surface priority
    rc, out, _ = _run_cli([*base, "group", "list"], cwd=proj_root, runtime_root=rt_root)
    assert rc == 0, out
    assert "Priority" in out
    assert "low" in out

    rc, out, err = _run_cli([*base, "group", "show", "g1"], cwd=proj_root, runtime_root=rt_root)
    assert rc == 0, out + err
    assert "priority low" in out


def test_run_clone_expedite_manifest_precedence_and_task_expedite_cli(cli_project: tuple[Path, Path]) -> None:
    proj_root, rt_root = cli_project
    base = ["-p", str(proj_root)]

    # run --expedite -- echo hi
    rc, out, _ = _run_cli(
        [*base, "run", "--expedite", "--no-activate", "--json", "--", "echo", "hi"], cwd=proj_root, runtime_root=rt_root
    )
    assert rc == 0, out
    tid_exp = json.loads(out)["task_ids"][0]

    # clone defaults to expedited=False
    rc, out, _ = _run_cli([*base, "clone", tid_exp, "--no-activate", "--json"], cwd=proj_root, runtime_root=rt_root)
    assert rc == 0, out
    tid_clone_default = json.loads(out)["task_ids"][0]

    # clone --expedite sets expedited=True
    rc, out, _ = _run_cli(
        [*base, "clone", tid_clone_default, "--expedite", "--no-activate", "--json"],
        cwd=proj_root,
        runtime_root=rt_root,
    )
    assert rc == 0, out
    tid_clone_exp = json.loads(out)["task_ids"][0]

    # show --json reflects expedited
    for tid, expected in ((tid_exp, True), (tid_clone_default, False), (tid_clone_exp, True)):
        rc, out, _ = _run_cli([*base, "show", tid, "--json"], cwd=proj_root, runtime_root=rt_root)
        assert rc == 0, out
        assert json.loads(out)["expedited"] is expected

    # manifest precedence: omitting --expedite preserves task.expedited=True; passing --expedite overrides False
    manifest = proj_root / "tasks.yaml"
    manifest.write_text(
        "tasks:\n"
        "  - name: m_exp\n"
        "    command: [echo, one]\n"
        "    expedited: true\n"
        "  - name: m_norm\n"
        "    command: [echo, two]\n"
        "    expedited: false\n",
        encoding="utf-8",
    )
    rc, out, _ = _run_cli(
        [*base, "run", "-f", str(manifest), "--no-activate", "--json"], cwd=proj_root, runtime_root=rt_root
    )
    assert rc == 0, out
    m_ids = list(json.loads(out)["task_ids"])
    rc, out, _ = _run_cli([*base, "show", m_ids[0], "--json"], cwd=proj_root, runtime_root=rt_root)
    assert json.loads(out)["expedited"] is True
    rc, out, _ = _run_cli([*base, "show", m_ids[1], "--json"], cwd=proj_root, runtime_root=rt_root)
    assert json.loads(out)["expedited"] is False

    # Passing --expedite overrides manifest expedited=False
    rc, out, _ = _run_cli(
        [*base, "run", "-f", str(manifest), "--expedite", "--no-activate", "--json"],
        cwd=proj_root,
        runtime_root=rt_root,
    )
    assert rc == 0, out
    m_ids2 = list(json.loads(out)["task_ids"])
    rc, out, _ = _run_cli([*base, "show", m_ids2[1], "--json"], cwd=proj_root, runtime_root=rt_root)
    assert json.loads(out)["expedited"] is True

    # task expedite @queued rejected with phase_handle_not_allowed
    rc, out, err = _run_cli([*base, "task", "expedite", "@queued", "--json"], cwd=proj_root, runtime_root=rt_root)
    assert rc == 2
    assert "phase_handle_not_allowed" in (out + err)

    # task expedite --dry-run creates no new lock files
    locks_dir = proj_root / ".qexp" / "locks"
    locks_before = set(locks_dir.iterdir()) if locks_dir.exists() else set()
    rc, out, _ = _run_cli(
        [*base, "task", "expedite", tid_clone_default, "--dry-run", "--json"], cwd=proj_root, runtime_root=rt_root
    )
    assert rc == 0, out
    locks_after = set(locks_dir.iterdir()) if locks_dir.exists() else set()
    assert locks_after == locks_before

    # task expedite sets then --clear --dry-run previews clear accurately, then --clear clears
    rc, out, _ = _run_cli([*base, "task", "expedite", tid_clone_default, "--json"], cwd=proj_root, runtime_root=rt_root)
    assert rc == 0, out
    rc, out, _ = _run_cli([*base, "show", tid_clone_default, "--json"], cwd=proj_root, runtime_root=rt_root)
    assert json.loads(out)["expedited"] is True

    rc, out, _ = _run_cli(
        [*base, "task", "expedite", tid_clone_default, "--clear", "--dry-run", "--json"],
        cwd=proj_root,
        runtime_root=rt_root,
    )
    assert rc == 0, out
    dry_item = json.loads(out)["items"][0]
    assert dry_item["status"] == "dry_run"
    assert dry_item["message"] == "Would clear expedited flag (dry-run)."
    assert dry_item["details"] == {"dry_run": True, "expedited": False}

    rc, out, _ = _run_cli(
        [*base, "task", "expedite", tid_clone_default, "--clear", "--json"], cwd=proj_root, runtime_root=rt_root
    )
    assert rc == 0, out
    rc, out, _ = _run_cli([*base, "show", tid_clone_default, "--json"], cwd=proj_root, runtime_root=rt_root)
    assert json.loads(out)["expedited"] is False


def test_views_queue_cross_machine_order_and_task_details() -> None:
    ctx = RenderContext(terminal_width=120, color=False, unicode=False, details=True)
    payload: dict[str, Any] = {
        "coverage": {"state": "verified"},
        "machines": [
            {
                "machine_name": "m1",
                "capacity_known": True,
                "visible_gpus": [0, 1],
                "usable_gpus": 2,
                "candidates": [
                    {
                        "task_id": "tsk_borrow_exp",
                        "name": "borrow-exp",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 1,
                        "role": "borrow",
                        "status": "waiting_capacity",
                        "group_priority": "normal",
                        "expedited": True,
                        "effective_priority": "expedited",
                    },
                    {
                        "task_id": "tsk_prim_low",
                        "name": "prim-low",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 5,
                        "role": "primary",
                        "status": "waiting_capacity",
                        "group_priority": "low",
                        "expedited": False,
                        "effective_priority": "low",
                    },
                    {
                        "task_id": "tsk_prim_high",
                        "name": "prim-high",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 9,
                        "role": "primary",
                        "status": "waiting_capacity",
                        "group_priority": "high",
                        "expedited": False,
                        "effective_priority": "high",
                    },
                    {
                        "task_id": "tsk_prim_norm",
                        "name": "prim-norm",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 2,
                        "role": "primary",
                        "status": "waiting_capacity",
                        "group_priority": "normal",
                        "expedited": False,
                        "effective_priority": "normal",
                    },
                ],
            }
        ],
    }
    rendered = views_queue.render_queue(payload, ctx)
    # Exact order: primary high -> primary normal -> primary low -> borrow expedited
    i_high = rendered.index("tsk_prim_high")
    i_norm = rendered.index("tsk_prim_norm")
    i_low = rendered.index("tsk_prim_low")
    i_borrow_exp = rendered.index("tsk_borrow_exp")
    assert i_high < i_norm < i_low < i_borrow_exp
    assert "expedited" in rendered
    assert "high" in rendered
    assert "low" in rendered
    assert "normal" not in rendered.lower().replace("prim-norm", "")

    # render_task_show & render_task_why display priority fields in --details
    task_payload = {
        "task_id": "tsk_prim_high",
        "phase": "queued",
        "ready": False,
        "group_name": "g1",
        "group_priority": "high",
        "expedited": False,
        "effective_priority": "high",
        "queue_rank": 9,
        "coverage": {"state": "verified"},
        "observation_state": "available",
        "lane": "gpu",
    }
    show_out = views_task.render_task_show(task_payload, ctx)
    why_out = views_task.render_task_why(task_payload, ctx)
    for text in (show_out, why_out):
        assert "Group priority" in text
        assert "Task expedited" in text
        assert "Effective priority" in text
        assert "Queue rank" in text
        assert "high" in text

    # render_group_state_change shows priority and applies_to
    gs_out = views_queue.render_group_state_change(
        {
            "group_name": "g1",
            "action": "set",
            "dispatch_state": "active",
            "priority": "low",
            "applies_to": "existing_and_new_tasks",
        },
        ctx,
    )
    assert "low" in gs_out
    assert "existing and new tasks" in gs_out

    assert OutputKind.TASK_QUEUE_CONTROL is not None

    # Positional QueueControlItemResult keeps new expedited fields at the end.
    from qqtools.plugins.qexp.kernel import PlacementMode, ReasonRef, Revision, TaskId, TaskPlacement, TxId
    from qqtools.plugins.qexp.project.queue_controls import QueueControlItemResult

    item = QueueControlItemResult(
        TaskId("c5zxbmxv5h0m"),
        "updated",
        Revision(2),
        1,
        0,
        False,
        True,
        TaskPlacement(mode=PlacementMode.GROUP),
        TaskPlacement(mode=PlacementMode.GROUP),
        ReasonRef("queue", "ok"),
        "detail",
        TxId("tx-1"),
    )
    assert item.previous_paused is False
    assert item.paused is True
    assert item.detail == "detail"
    assert item.tx_id == TxId("tx-1")
    assert item.previous_expedited is None
    assert item.expedited is None
