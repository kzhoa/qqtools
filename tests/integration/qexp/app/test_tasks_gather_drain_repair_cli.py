"""Integration tests for W5-D: D11 gather/ungather, D15 task list, D18 drain timeout, D01 repair exit matrix, D10 ps idle."""

from __future__ import annotations

import io
import json
import shlex
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel
from qqtools.plugins.qexp.app.cli.output.registry import RenderContext
from qqtools.plugins.qexp.app.cli.output.views_task import render_summary, render_task_page, render_task_queue_control
from qqtools.plugins.qexp.app.cli.parser import TASK_LIST_FIELD_NAMES, build_parser
from qqtools.plugins.qexp.app.commands.setup_lifecycle import (
    init_agent_runtime,
    init_project,
    plan_up,
    register_project,
)
from qqtools.plugins.qexp.app.commands.submission import submit_tasks
from qqtools.plugins.qexp.entry.cli import main
from qqtools.plugins.qexp.machine.paths import MachinePaths
from qqtools.plugins.qexp.project import SubmissionItemInput, SubmissionRequest


@pytest.fixture(autouse=True)
def _allow_volatile_tmp_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_resolve = MachinePaths.resolve

    def _resolve_allow(cls, root=None, *, env=None, allow_volatile_for_test=False, mountinfo_text=None):
        return orig_resolve(root, env=env, allow_volatile_for_test=True, mountinfo_text=mountinfo_text)

    monkeypatch.setattr(MachinePaths, "resolve", classmethod(_resolve_allow))


def _cli(argv: list[str], *, rt: Path, cwd: Path) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    rc = main(
        ["--runtime-root", str(rt), *argv],
        env={"QEXP_RUNTIME_ROOT": str(rt)},
        cwd=cwd,
        stdout=out,
        stderr=err,
    )
    return rc, out.getvalue(), err.getvalue()


def _setup_env(tmp_path: Path, *, machine: str = "host-a") -> tuple[Path, Path, Path]:
    rt = tmp_path / "rt"
    proj = tmp_path / "proj"
    proj.mkdir()
    init_agent_runtime(rt, machine_name=machine, agent_mode="daemon", allow_volatile_for_test=True)
    shared_root = init_project(proj, machine_name=machine).shared_root
    register_project(rt, proj, allow_volatile_for_test=True)
    return rt, proj, shared_root


def _actor(machine: str = "host-a") -> kernel.VerifiedActor:
    return kernel.VerifiedActor(
        kernel.PrincipalKind.CLI,
        kernel.MachineName(machine),
        kernel.effective_capabilities(kernel.PrincipalKind.CLI),
    )


def _submit_gpu_task(shared_root: Path, *, name: str, machine: str = "host-a", gpus: int = 2) -> str:
    sub = submit_tasks(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=("true",),
                    working_directory=str(shared_root.parent),
                    lane=kernel.Lane.GPU,
                    requested_gpus=gpus,
                    name=name,
                    placement=kernel.TaskPlacement(
                        mode=kernel.PlacementMode.MACHINES,
                        machines=(kernel.MachineName(machine),),
                    ),
                ),
            ),
        ),
        shared_root=shared_root,
        actor=_actor(machine),
    )
    return str(sub.task_ids[0])


def _submit_cpu_task(shared_root: Path, *, name: str, machine: str = "host-a") -> str:
    sub = submit_tasks(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=("true",),
                    working_directory=str(shared_root.parent),
                    lane=kernel.Lane.CPU,
                    requested_gpus=0,
                    requested_cpus=1,
                    name=name,
                    placement=kernel.TaskPlacement(
                        mode=kernel.PlacementMode.MACHINES,
                        machines=(kernel.MachineName(machine),),
                    ),
                ),
            ),
        ),
        shared_root=shared_root,
        actor=_actor(machine),
    )
    return str(sub.task_ids[0])


# ---------------------------------------------------------------------------
# D11: Gather & Ungather metadata and batch receipt
# ---------------------------------------------------------------------------


def test_gather_and_ungather_preserve_placement_and_emit_worker_hint(tmp_path: Path) -> None:
    rt, proj, shared_root = _setup_env(tmp_path)
    tid = _submit_gpu_task(shared_root, name="gather-demo", machine="host-a", gpus=2)

    # 1. Gather --dry-run (JSON)
    rc, out, _ = _cli(
        ["-p", str(proj), "task", "gather", tid, "--worker", "host-a", "--dry-run", "--json"],
        rt=rt,
        cwd=proj,
    )
    assert rc == 1, out
    dry_json = json.loads(out)
    item = dry_json["items"][0]
    assert item["task_id"] == tid
    assert item["details"]["target_machine"] == "host-a"
    assert item["details"]["worker"] == "host-a"
    assert item["details"]["preserved_placement_mode"] == "machines"
    assert item["details"]["preserved_placement_machines"] == ["host-a"]

    # 2. Gather --dry-run (human)
    rc, human_dry, _ = _cli(
        ["-p", str(proj), "task", "gather", tid, "--worker", "host-a", "--dry-run"],
        rt=rt,
        cwd=proj,
    )
    assert tid in human_dry
    assert "Preserved placement: host-a" in human_dry
    assert "queue --worker host-a" in human_dry

    # 3. Gather real (JSON)
    rc, out, _ = _cli(
        ["-p", str(proj), "task", "gather", tid, "--worker", "host-a", "--json"],
        rt=rt,
        cwd=proj,
    )
    assert rc == 0, out
    real_json = json.loads(out)
    ritem = real_json["items"][0]
    assert ritem["status"] == "applied"
    assert ritem["details"]["target_machine"] == "host-a"
    assert ritem["details"]["worker"] == "host-a"
    assert ritem["details"]["preserved_placement_mode"] == "machines"
    assert ritem["details"]["preserved_placement_machines"] == ["host-a"]

    # 4. Gather real (human) on already-active noop still shows preserved placement + hint + full Task ID
    rc, human_noop, _ = _cli(
        ["-p", str(proj), "task", "gather", tid, "--worker", "host-a"],
        rt=rt,
        cwd=proj,
    )
    assert tid in human_noop
    assert "Preserved placement: host-a" in human_noop
    assert "queue --worker host-a" in human_noop

    # 5. Ungather --dry-run (JSON + human) — real producer sets eligible=True when reservation exists
    rc, out, _ = _cli(
        ["-p", str(proj), "task", "ungather", tid, "--dry-run", "--json"],
        rt=rt,
        cwd=proj,
    )
    ug_dry = json.loads(out)
    ug_item = ug_dry["items"][0]
    assert ug_item["details"]["preserved_placement_mode"] == "machines"
    assert ug_item["details"]["preserved_placement_machines"] == ["host-a"]
    assert ug_item["details"]["target_machine"] == "host-a"
    assert ug_item["details"]["eligible"] is True

    rc, ug_dry_human, _ = _cli(
        ["-p", str(proj), "task", "ungather", tid, "--dry-run"],
        rt=rt,
        cwd=proj,
    )
    assert "1 previewed" in ug_dry_human
    assert "0 skipped" in ug_dry_human
    assert "queue --worker host-a" in ug_dry_human

    # 6. Ungather real (human)
    rc, ug_human, _ = _cli(
        ["-p", str(proj), "task", "ungather", tid],
        rt=rt,
        cwd=proj,
    )
    assert rc == 0, ug_human
    assert tid in ug_human
    assert "Preserved placement: host-a" in ug_human


def test_queue_control_receipt_ungather_hint_dry_run_and_conflict() -> None:
    ctx = RenderContext(color=False, unicode=False, terminal_width=120, is_tty=False, project_path="/tmp/demo")
    # 1. ungather and ungather:dry_run with worker emit queue --worker <m>
    for op in ("ungather", "ungather:dry_run"):
        out = render_task_queue_control(
            {
                "operation": op,
                "applied_count": 0 if op.endswith(":dry_run") else 1,
                "skipped_count": 1 if op.endswith(":dry_run") else 0,
                "failed_count": 0,
                "conflict_count": 0,
                "items": [
                    {
                        "task_id": "tsk_u1",
                        "status": "skipped" if op.endswith(":dry_run") else "applied",
                        "message": "Ungather test",
                        "details": {
                            "target_machine": "host-b",
                            "worker": "host-b",
                            "preserved_placement_mode": "group",
                            "preserved_placement_machines": [],
                            **({"dry_run": True, "eligible": True} if op.endswith(":dry_run") else {}),
                        },
                    }
                ],
            },
            ctx,
        )
        assert "queue --worker host-b" in out
        assert "Preserved placement: group" in out
        if op.endswith(":dry_run"):
            assert "1 previewed" in out
            assert "0 applied" in out

    # 2. ungather with no previous reservation omits --worker
    no_res = render_task_queue_control(
        {
            "operation": "ungather",
            "applied_count": 0,
            "skipped_count": 1,
            "failed_count": 0,
            "conflict_count": 0,
            "items": [
                {
                    "task_id": "tsk_u2",
                    "status": "skipped",
                    "message": "No active gather.",
                    "details": {"preserved_placement_mode": "group", "preserved_placement_machines": []},
                }
            ],
        },
        ctx,
    )
    assert "queue --worker" not in no_res

    # 3. multi-item receipt associates task ID and worker from the same item
    multi = render_task_queue_control(
        {
            "operation": "gather",
            "applied_count": 2,
            "skipped_count": 0,
            "failed_count": 0,
            "conflict_count": 0,
            "items": [
                {"task_id": "tsk_no_worker", "status": "skipped", "message": "none", "details": {}},
                {
                    "task_id": "tsk_with_worker",
                    "status": "applied",
                    "message": "armed",
                    "details": {"target_machine": "gpu-2", "worker": "gpu-2"},
                },
            ],
        },
        ctx,
    )
    assert "queue --worker gpu-2" in multi
    assert "show tsk_with_worker" in multi
    assert "show tsk_no_worker" not in multi

    # 4. conflict-only receipt reports conflict explicitly and does not look clean
    conflict = render_task_queue_control(
        {
            "operation": "gather",
            "applied_count": 0,
            "skipped_count": 0,
            "failed_count": 0,
            "conflict_count": 1,
            "items": [
                {"task_id": "tsk_c1", "status": "conflict", "message": "slot occupied", "details": {}},
            ],
        },
        ctx,
    )
    assert "1 conflict" in conflict
    assert "0 applied" in conflict
    assert "tsk_c1" in conflict

    # 5. Fallback counting (no aggregate counts): dry-run preview not double-counted as skipped, not_found counted as failed
    fallback = render_task_queue_control(
        {
            "operation": "ungather:dry_run",
            "items": [
                {
                    "task_id": "tsk_prev",
                    "status": "skipped",
                    "message": "would ungather",
                    "details": {"dry_run": True, "eligible": True, "target_machine": "host-b", "worker": "host-b"},
                },
                {
                    "task_id": "tsk_miss",
                    "status": "not_found",
                    "message": "missing",
                    "details": {"dry_run": True},
                },
            ],
        },
        ctx,
    )
    assert "1 previewed" in fallback
    assert "0 skipped" in fallback
    assert "1 failed" in fallback


# ---------------------------------------------------------------------------
# D15: Canonical task-list field registry, help text, and executable continuation
# ---------------------------------------------------------------------------


def test_task_list_help_lists_canonical_fields() -> None:
    import re
    from contextlib import redirect_stdout

    parser = build_parser()
    buf = io.StringIO()
    with redirect_stdout(buf), pytest.raises(SystemExit) as exc:
        parser.parse_args(["task", "list", "--help"])
    assert exc.value.code == 0
    # Collapse argparse line-wrap whitespace, joining hyphenated words split at EOL.
    flat = re.sub(r"-\s+", "-", buf.getvalue())
    flat = " ".join(flat.split())
    for field in TASK_LIST_FIELD_NAMES:
        assert field in flat, f"missing field {field!r} in task list --help"


def test_task_list_continuation_preserves_view_and_fields(tmp_path: Path) -> None:
    rt, proj, shared_root = _setup_env(tmp_path)
    _submit_cpu_task(shared_root, name="t1")
    _submit_cpu_task(shared_root, name="t2")

    # Test --view continuation
    rc, page1_view, _ = _cli(
        ["-p", str(proj), "task", "list", "--view", "progress", "--page-size", "1"],
        rt=rt,
        cwd=proj,
    )
    assert rc == 0, page1_view
    next_line = next(line for line in page1_view.splitlines() if line.strip().startswith("Next: qexp task list"))
    assert "--view progress" in next_line
    assert "--page-size 1" in next_line
    assert "--cursor " in next_line
    argv_next = shlex.split(next_line.strip().removeprefix("Next: qexp "))
    rc2, page2_view, err2 = _cli(argv_next, rt=rt, cwd=proj)
    assert rc2 == 0, err2
    # Page 1 and page 2 preserve the exact same progress-view preset columns.
    page1_header = page1_view.splitlines()[0].split()
    page2_header = page2_view.splitlines()[0].split()
    assert page1_header == page2_header
    assert "Overall" in page1_header and "Activity" in page1_header

    # Test --fields continuation
    rc, page1_fields, _ = _cli(
        ["-p", str(proj), "task", "list", "--fields", "task,state,name", "--page-size", "1"],
        rt=rt,
        cwd=proj,
    )
    assert rc == 0, page1_fields
    next_line_f = next(line for line in page1_fields.splitlines() if line.strip().startswith("Next: qexp task list"))
    assert "--fields task,state,name" in next_line_f
    assert "--page-size 1" in next_line_f
    argv_next_f = shlex.split(next_line_f.strip().removeprefix("Next: qexp "))
    rc2f, page2_fields, err2f = _cli(argv_next_f, rt=rt, cwd=proj)
    assert rc2f == 0, err2f
    assert "Name" in page2_fields


def test_task_list_continuation_option_like_filters_and_quoting() -> None:
    ctx = RenderContext(color=False, unicode=False, terminal_width=120, is_tty=False, project_path="/tmp/my proj")
    rendered = render_task_page(
        {
            "items": [],
            "has_more": True,
            "next_cursor": "cur_abc",
            "view": "progress",
            "name": "--view with spaces",
            "group": "g_alpha-1",
            "phase": "queued",
            "order": "latest",
            "page_size": 5,
            "project_path": "/tmp/my proj",
        },
        ctx,
    )
    next_line = next(line for line in rendered.splitlines() if line.strip().startswith("Next: qexp task list"))
    assert "'--name=--view with spaces'" in next_line
    assert "--view progress" in next_line
    assert "--order latest" in next_line
    assert "--page-size 5" in next_line
    argv = shlex.split(next_line.strip().removeprefix("Next: qexp "))
    ns = build_parser().parse_args(argv)
    assert ns.name == "--view with spaces"
    assert ns.group == "g_alpha-1"
    assert ns.phase == "queued"
    assert ns.view == "progress"
    assert ns.cursor == "cur_abc"
    assert ns.project == "/tmp/my proj"
    assert ns.order == "latest"


# ---------------------------------------------------------------------------
# D18: project drain --timeout duration syntax
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("30s", 30.0), ("5m", 300.0), ("1.5", 1.5), ("1.5s", 1.5), ("0", 0.0)],
)
def test_project_drain_timeout_accepts_durations(raw: str, expected: float) -> None:
    parser = build_parser()
    ns = parser.parse_args(["project", "drain", "/tmp/p", "--timeout", raw])
    assert ns.timeout == pytest.approx(expected)


@pytest.mark.parametrize("raw", ["-1s", "-1", "nan", "inf", "bogus"])
def test_project_drain_timeout_rejects_invalid(raw: str) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["project", "drain", "/tmp/p", "--timeout", raw])
    assert exc.value.code == 2


@pytest.mark.parametrize(("raw", "expected"), [("1e-3", 1e-3), ("+1", 1.0), ("1.", 1.0), ("1.5s", 1.5)])
def test_other_fractional_duration_callers_keep_float_syntax(raw: str, expected: float) -> None:
    ns = build_parser().parse_args(["agent", "start", "--timeout", raw])
    assert ns.timeout == pytest.approx(expected)


# ---------------------------------------------------------------------------
# D01: admin repair exit matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("res", "extra_flags", "expected_rc"),
    [
        (
            {"outcome": "completed", "complete": True, "healthy": True, "blocked_count": 0, "warnings": []},
            [],
            0,
        ),
        (
            {"outcome": "partial", "complete": False, "healthy": False, "blocked_count": 0, "warnings": []},
            [],
            0,
        ),
        (
            {"outcome": "partial", "complete": False, "healthy": False, "blocked_count": 0, "warnings": []},
            ["--strict"],
            1,
        ),
        (
            {"outcome": "blocked", "complete": False, "healthy": False, "blocked_count": 1, "warnings": []},
            [],
            1,
        ),
        (
            {"outcome": "blocked", "complete": False, "healthy": False, "blocked_count": 1, "warnings": []},
            ["--strict"],
            1,
        ),
        (
            {"outcome": "completed", "complete": True, "healthy": False, "blocked_count": 0, "warnings": []},
            [],
            1,
        ),
        (
            {"outcome": "completed", "complete": True, "healthy": True, "blocked_count": 0, "warnings": ["minor"]},
            ["--strict"],
            0,
        ),
        (
            {"outcome": "blocked", "complete": True, "healthy": False, "blocked_count": 0, "warnings": []},
            [],
            1,
        ),
        (
            {"outcome": "completed", "complete": True, "healthy": True, "blocked_count": 1, "warnings": []},
            [],
            1,
        ),
        (
            {"complete": False, "healthy": False, "blocked_count": 0, "warnings": []},
            [],
            0,
        ),
        (
            {"complete": False, "healthy": False, "blocked_count": 0, "warnings": []},
            ["--strict"],
            1,
        ),
    ],
)
def test_admin_repair_exit_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    res: dict[str, Any],
    extra_flags: list[str],
    expected_rc: int,
) -> None:
    rt, proj, _ = _setup_env(tmp_path)
    from qqtools.plugins.qexp.app.cli import dispatch, handlers_mgmt_admin

    assert dispatch.HANDLER_REGISTRY
    monkeypatch.setattr(handlers_mgmt_admin, "audit_repair_project", lambda *a, **kw: dict(res))
    rc, out, err = _cli(
        ["-p", str(proj), "admin", "repair", *extra_flags, "--json"],
        rt=rt,
        cwd=proj,
    )
    assert rc == expected_rc, f"stdout={out!r} stderr={err!r}"


# ---------------------------------------------------------------------------
# D10: ps idle render (merged <=5 terminal rows, failed count in footer, no stale failure hint)
# ---------------------------------------------------------------------------


def test_ps_idle_render_merges_terminal_rows_and_suppresses_stale_failure_hint() -> None:
    terminal_sample = [
        {"task_id": f"tsk_{i}", "phase": "failed" if i % 2 == 0 else "succeeded", "name": f"job-{i}"} for i in range(6)
    ]
    payload = {
        "project_name": "demo",
        "project_path": "/tmp/demo",
        "total_tasks": 10,
        "phase_counts": {"running": 0, "queued": 0, "blocked": 0, "succeeded": 4, "failed": 5, "cancelled": 1},
        "active_sample": [],
        "recent_failed_sample": [{"task_id": "tsk_stale", "phase": "failed", "name": "stale-fail"}],
        "recent_terminal_sample": terminal_sample,
        "coverage": {"state": "verified"},
        "agent_running": True,
    }
    ctx = RenderContext(color=False, unicode=False, terminal_width=120, is_tty=False, project_path="/tmp/demo")
    text = render_summary(payload, ctx)
    # Single unified Recent completed (5) section — no separate stale Failed section!
    assert "Recent completed (5):" in text
    assert "Failed (" not in text
    assert "tsk_stale" not in text
    # Settled footer preserves historical failed count alongside succeeded and cancelled
    assert "4 succeeded, 5 failed, 1 cancelled" in text
    # No stale failure retry/why hint emitted when idle
    assert "qexp retry" not in text
    assert "qexp why" not in text


@pytest.mark.parametrize("cov_state", ["unverified", "partial"])
def test_ps_non_verified_coverage_suppresses_stale_failure_hints(cov_state: str) -> None:
    payload = {
        "project_name": "demo",
        "project_path": "/tmp/demo",
        "total_tasks": None,
        "phase_counts": {},
        "active_sample": [],
        "recent_failed_sample": [{"task_id": "tsk_stale", "phase": "failed", "name": "stale-fail"}],
        "recent_terminal_sample": [],
        "coverage": {"state": cov_state},
        "agent_running": True,
    }
    ctx = RenderContext(color=False, unicode=False, terminal_width=120, is_tty=False, project_path="/tmp/demo")
    text = render_summary(payload, ctx)
    assert f"Observation {cov_state}" in text
    assert "qexp why" not in text
    assert "qexp retry" not in text


def test_project_register_forwards_detailed_adoption_disclosure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt, proj, _ = _setup_env(tmp_path)
    from qqtools.plugins.qexp.app.cli import dispatch, handlers_mgmt_admin

    assert dispatch.HANDLER_REGISTRY

    class _FakeResult:
        def to_dict(self) -> dict[str, Any]:
            return {
                "project_id": "0123456789abcdef",
                "shared_root": str(proj / ".qexp"),
                "machine_name": "host-a",
                "adopted": True,
                "previous_runtime_id": "rt_old",
                "previous_registration_generation": "gen_1",
                "adopted_active_claims": [],
                "adopted_active_claims_verified": True,
                "adopted_active_claims_status": "verified",
                "adoption_warnings": [],
                "adoption": {"adopted": True, "active_claims_status": "verified"},
            }

    monkeypatch.setattr(handlers_mgmt_admin, "register_project_detailed", lambda *a, **kw: _FakeResult())
    rc, out, err = _cli(["project", "register", str(proj), "--adopt-existing", "--json"], rt=rt, cwd=proj)
    assert rc == 0, err
    payload = json.loads(out)
    assert payload["projects"][0]["adopted"] is True
    assert payload["projects"][0]["adopted_active_claims_status"] == "verified"
    assert payload["registered"][0]["adoption"]["adopted"] is True


def test_cli_project_aliases_persist_only_physical_roots(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    init_agent_runtime(rt, machine_name="host-a", allow_volatile_for_test=True)
    projects = tmp_path / "projects"
    projects.mkdir()
    parent = tmp_path / "shortcut"
    parent.symlink_to(projects)
    project = projects / "lieformer"
    root = project / ".qexp"
    alias = tmp_path / "alias"

    def run(*args: str) -> dict[str, Any]:
        rc, out, err = _cli([*args, "--json"], rt=rt, cwd=tmp_path)
        assert rc == 0, (out, err)
        return json.loads(out)

    run("project", "init", "shortcut/lieformer")
    alias.symlink_to(project)
    identity = json.loads((root / "project/identity.json").read_text())
    assert identity["canonical_shared_root"] == str(root)
    for path in (parent / project.name, alias / ".qexp", project):
        binding = run("project", "register", str(path))["projects"][0]
        assert binding["shared_root"] == str(root)
        assert binding["project_id"] == identity["project_id"]
    assert run("project", "list")["count"] == 1
    plan = plan_up(rt, alias)
    assert plan.project.shared_root == root
    assert not plan.init_project and not plan.register_project
    run("use", "alias", "-p", str(project))
    run("project", "status", "-p", str(alias))
    run("project", "disable", str(alias), "-p", str(project))
    run("project", "enable", str(parent / project.name))
    alias.unlink()
    alias.symlink_to(tmp_path)
    assert run("use", "--show")["shared_root"] == str(root)
    for name, key in (("projects-inventory.json", "entries"), ("projects-registry.json", "bindings")):
        entries = json.loads((rt / name).read_text())[key]
        assert [entry["shared_root"] for entry in entries] == [str(root)]


def test_cli_project_rejects_invalid_aliases_and_linked_control_directory(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    init_agent_runtime(rt, machine_name="host-a", allow_volatile_for_test=True)
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "missing")
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    project = tmp_path / "project"
    project.mkdir()
    control = tmp_path / "foreign"
    control.mkdir()
    (project / ".qexp").symlink_to(control)
    for path in (dangling, loop, project, project / ".qexp"):
        for command in (["project", "init"], ["project", "register"], ["use"]):
            rc, out, err = _cli([*command, str(path), "--json"], rt=rt, cwd=tmp_path)
            assert rc == 1, (out, err)
            assert json.loads(out)["error"]["code"] == "invalid_project_path"
    assert not (tmp_path / "missing").exists()
    assert not list(control.iterdir())
    assert not (rt / "cli/saved-context.json").exists()


def test_physical_resolution_rejected_before_io_under_local_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp import storage
    from qqtools.plugins.qexp.app.project_path import resolve_project_path

    key = storage.LockKey("local", 10, tmp_path / "machine.lock")
    with storage.LockHierarchy().exclusive(key, create=True):
        with monkeypatch.context() as patch:
            patch.setattr(Path, "lstat", lambda *_: pytest.fail("unexpected directory inspection"))
            with pytest.raises(storage.LockOrderViolationError):
                resolve_project_path(tmp_path)
            with pytest.raises(storage.LockOrderViolationError):
                storage.classify_filesystem_mount(tmp_path)
    assert resolve_project_path(tmp_path) == tmp_path
