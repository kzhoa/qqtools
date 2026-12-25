"""Regression tests for Round-2 CLI and management glue fixes."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from qqtools.plugins.qexp.app.cli import dispatch as _dispatch  # noqa: F401
from qqtools.plugins.qexp.app.cli import handlers_mgmt_admin as h
from qqtools.plugins.qexp.app.cli.dispatch import CliRuntimeContext
from qqtools.plugins.qexp.app.cli.output.registry import RenderContext
from qqtools.plugins.qexp.app.cli.output.views_lifecycle import render_project_operation, render_project_register
from qqtools.plugins.qexp.app.cli.parser import build_parser
from qqtools.plugins.qexp.app.commands.models import OperationalError, UsageError
from qqtools.plugins.qexp.app.commands.task_ops import ALLOWED_PHASE_HANDLES_BY_COMMAND
from qqtools.plugins.qexp.app.queries.models import AttemptSummaryView, TaskAttemptsView
from qqtools.plugins.qexp.app.queries.tasks import list_task_attempts
from qqtools.plugins.qexp.kernel import (
    Digest,
    Incarnation,
    MachineName,
    ProjectId,
    ProofVerdict,
    ReasonRef,
    RuntimeId,
    TaskId,
)
from qqtools.plugins.qexp.projections.coverage import CoverageEnvelope, CoverageState


def _make_ctx(
    tmp_path: Path,
    *,
    yes: bool = False,
    output_format: str = "human",
    project_arg: str | None = None,
    expected_machine: str | None = None,
) -> CliRuntimeContext:
    return CliRuntimeContext(
        runtime_root=tmp_path / "rt",
        expected_machine=expected_machine,
        project_arg=project_arg,
        output_format=output_format,
        details=False,
        quiet=False,
        yes=yes,
        no_input=True,
        color=False,
        unicode=True,
        terminal_width=120,
        is_tty=False,
        stdin=SimpleNamespace(read=lambda: ""),  # type: ignore[arg-type]
        stdout=SimpleNamespace(write=lambda _s: 0),  # type: ignore[arg-type]
        stderr=SimpleNamespace(write=lambda _s: 0),  # type: ignore[arg-type]
        cwd=tmp_path,
        env={},
    )


def _make_proj(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        project_root=tmp_path / "proj",
        shared_root=tmp_path / "proj" / ".qexp",
        project_id=ProjectId("proj-test-001"),
        source="explicit",
        machine_name=None,
    )


def test_clean_rejects_empty_and_whitespace_task_id_in_parser_and_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parser = build_parser()
    for bad in ("", "   "):
        with pytest.raises(SystemExit):
            parser.parse_args(["admin", "clean", "-p", str(tmp_path), "--task-id", bad])

    proj = _make_proj(tmp_path)
    obs = MagicMock()
    facade = MagicMock()
    facade.observation_query_store.return_value = obs
    monkeypatch.setattr(h, "make_query_facade", lambda *_a, **_kw: facade)
    args = argparse.Namespace(task_id="", group=None, older_than="30d", limit=100, dry_run=True)
    with pytest.raises(UsageError):
        h._collect_clean_candidates(proj, args, _make_ctx(tmp_path))
    obs.list_tasks.assert_not_called()


def test_project_register_adopt_existing_restrictions_and_from_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _make_ctx(tmp_path)
    monkeypatch.setattr(h, "resolve_runtime_root", lambda _ctx: tmp_path / "rt")

    with pytest.raises(UsageError):
        h._project_register(argparse.Namespace(paths=[], from_pool=True, adopt_existing=True), ctx)
    with pytest.raises(UsageError):
        h._project_register(argparse.Namespace(paths=["a", "b"], from_pool=False, adopt_existing=True), ctx)

    pool_mock = MagicMock(
        return_value={
            "projects": [],
            "registered": [],
            "failures": [{"project_id": "p1"}],
            "count": 0,
            "failed_count": 1,
            "revision": 2,
        }
    )
    monkeypatch.setattr(h, "register_projects_from_pool", pool_mock)
    out = h._project_register(argparse.Namespace(paths=[], from_pool=True, adopt_existing=False), ctx)
    pool_mock.assert_called_once()
    assert out.exit_code == 1
    rendered = render_project_register(
        out.payload, RenderContext(color=False, unicode=False, terminal_width=120, details=False)
    )
    assert "No project entries." not in rendered
    assert "failed" in rendered.lower()


def test_agent_init_forwards_confirm_replace_and_optional_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called: dict[str, object] = {}

    def fake_init(rt_root, **kwargs):
        called.update(kwargs)
        return {"machine_name": "m1"}

    monkeypatch.setattr(h, "init_agent_runtime", fake_init)
    monkeypatch.setattr(h, "resolve_runtime_root", lambda _ctx: tmp_path / "rt")
    args = argparse.Namespace(init_machine="m1", agent_mode=None, detach_old_runtime=True, yes=True)
    h._agent_init(args, _make_ctx(tmp_path, yes=False))
    assert called["confirm_replace"] is True
    assert called["agent_mode"] is None
    assert "loop_interval_s" not in called
    assert called["detach_old_runtime"] is True


def test_admin_retire_delegates_clock_policy_and_rejects_changed_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not hasattr(h, "_now_clock")
    proj = _make_proj(tmp_path)
    ctx = _make_ctx(tmp_path)
    previews = [
        {
            "machine_name": "gpu-1",
            "registration_generation": "gen-1",
            "expected_revision": 7,
            "status": "eligible",
            "lease_expires_at": "2026-12-24T00:00:00Z",
            "can_retire": True,
            "active_task_ids": ["task-1"],
            "blockers": ["lease_not_expired"],
            "clock_observation_id": "obs-1",
            "inventory_digest": "a" * 64,
        },
        {
            "machine_name": "gpu-1",
            "registration_generation": "gen-1",
            "expected_revision": 8,
            "status": "eligible",
            "lease_expires_at": "2026-12-24T00:00:00Z",
            "can_retire": True,
            "active_task_ids": [],
            "blockers": [],
            "clock_observation_id": "obs-2",
            "inventory_digest": "b" * 64,
        },
    ]
    seen_clocks: list[object] = []

    def fake_preview(*_a, **kw):
        seen_clocks.append(kw.get("reclaimer_clock"))
        return previews.pop(0)

    monkeypatch.setattr(h, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(
        h, "observe_local_clock", lambda **_kw: (_ for _ in ()).throw(AssertionError("should delegate"))
    )
    monkeypatch.setattr(h, "preview_retire_machine", fake_preview)
    retire_mock = MagicMock(return_value={"status": "retired"})
    monkeypatch.setattr(h, "retire_machine", retire_mock)

    plan_out = h._admin_retire(
        argparse.Namespace(path=str(proj.project_root), project_machine="gpu-1", plan=True, apply=None), ctx
    )
    plan_id = plan_out.payload["plan_id"]
    assert seen_clocks == [None]
    rendered = render_project_operation(
        plan_out.payload, RenderContext(color=False, unicode=False, terminal_width=120, details=False)
    )
    assert plan_id in rendered
    assert "Eligible to retire: yes" in rendered
    assert "lease_not_expired" in rendered
    assert "task-1" in rendered

    # Changed revision/inventory produces a different plan_id and rejects apply.
    with pytest.raises(OperationalError) as exc_info:
        h._admin_retire(
            argparse.Namespace(path=str(proj.project_root), project_machine="gpu-1", plan=False, apply=plan_id), ctx
        )
    assert exc_info.value.code == "plan_id_mismatch"
    retire_mock.assert_not_called()

    # Matching preview applies with reclaimer_clock=None so configured LeasePolicy is used.
    matched_preview = {
        "machine_name": "gpu-1",
        "registration_generation": "gen-1",
        "expected_revision": 9,
        "status": "eligible",
        "lease_expires_at": "2026-12-24T00:00:00Z",
        "can_retire": True,
        "active_task_ids": [],
        "blockers": [],
        "clock_observation_id": "obs-3",
        "inventory_digest": "c" * 64,
    }
    monkeypatch.setattr(h, "preview_retire_machine", lambda *_a, **_kw: matched_preview)
    plan_id_9 = h._retire_plan_id(
        project_id=proj.project_id.value,
        machine_name="gpu-1",
        generation="gen-1",
        expected_revision=9,
        inventory_digest="c" * 64,
    )
    apply_out = h._admin_retire(
        argparse.Namespace(path=str(proj.project_root), project_machine="gpu-1", plan=False, apply=plan_id_9), ctx
    )
    assert apply_out.exit_code == 0
    _, kwargs = retire_mock.call_args
    assert kwargs["expected_generation"] == "gen-1"
    assert kwargs["expected_revision"] == 9
    assert kwargs["expected_inventory_digest"] == "c" * 64
    assert kwargs["reclaimer_clock"] is None


def test_admin_rebind_advances_full_sequence_and_renders_expected_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _make_ctx(tmp_path)
    proj = _make_proj(tmp_path)
    binding = SimpleNamespace(
        project_id=proj.project_id,
        machine_name=MachineName("gpu-1"),
        shared_root=str(proj.shared_root),
        runtime_id=RuntimeId("b" * 64),
    )
    reg = SimpleNamespace(
        machine_name=MachineName("gpu-1"),
        registration_generation=Incarnation("gen-old"),
        status="retired",
        retired_at="2026-12-24T00:00:00Z",
    )
    precheck_requests: list[object] = []
    precheck_digest = Digest("a" * 64)
    fake_precheck_result = SimpleNamespace(
        passed=True,
        precheck_digest=precheck_digest,
        checked_at="2026-12-24T01:02:03Z",
        failure_reasons=(),
    )

    def fake_precheck(req):
        precheck_requests.append(req)
        return fake_precheck_result

    fake_pstore = SimpleNamespace(
        reader=SimpleNamespace(read_lease_policy=lambda: object()),
        inspect_retirement_evidence=lambda *_a, **_kw: SimpleNamespace(record=reg),
        precheck_successor_registration=fake_precheck,
    )
    monkeypatch.setattr(
        h,
        "resolve_machine_paths",
        lambda _ctx: SimpleNamespace(root=tmp_path / "rt", config_file=tmp_path / "rt" / "config.json"),
    )
    monkeypatch.setattr(
        h,
        "ProjectRegistry",
        lambda _paths: SimpleNamespace(
            load_snapshot=lambda: SimpleNamespace(confirmed_recoveries={}),
            resolve_selector=lambda _snap, _sel: binding,
        ),
    )
    monkeypatch.setattr(h, "ProjectStore", lambda _root: fake_pstore)
    monkeypatch.setattr(h, "observe_local_clock", lambda **_kw: object())
    monkeypatch.setattr(h, "CapacityLedger", lambda _paths: object())

    op_state = {"phase": "prepared"}
    seen_actions: list[tuple[str, object]] = []

    def fake_recovery(_paths, _reg, _ledger):
        return SimpleNamespace(
            read_operation=lambda op_id: SimpleNamespace(
                operation_id=op_id,
                project_id=proj.project_id,
                machine_name=MachineName("gpu-1"),
                previous_generation=Incarnation("gen-old"),
                successor_generation=Incarnation("gen-succ"),
                phase=op_state["phase"],
                precheck_outcome=None,
            )
        )

    def fake_rebind(_root, _pid, *, action, **kw):
        seen_actions.append((action, kw.get("precheck_outcome")))
        if action == "preview":
            return {
                "action": "preview",
                "project_id": proj.project_id.value,
                "can_prepare": True,
                "expected_digest": "d" * 64,
            }
        if action == "prepare":
            op_state["phase"] = "prepared"
            return {"action": "prepare", "operation_id": kw["operation_id"], "phase": "prepared"}
        if action == "install_successor":
            op_state["phase"] = "awaiting_precheck"
            return {"action": "install_successor", "operation_id": kw["operation_id"], "phase": "awaiting_precheck"}
        if action == "record_precheck":
            op_state["phase"] = "awaiting_confirmation"
            return {"action": "record_precheck", "operation_id": kw["operation_id"], "phase": "awaiting_confirmation"}
        return {"action": "confirm", "operation_id": kw["operation_id"], "status": "confirmed"}

    monkeypatch.setattr(h, "RecoveryStore", fake_recovery)
    monkeypatch.setattr(h, "rebind_project", fake_rebind)

    prev = h._admin_rebind(
        argparse.Namespace(
            selector="p1", operation_id=None, expected=None, authorize_rebind=False, confirm_generation=None
        ),
        ctx,
    )
    rendered = render_project_operation(
        prev.payload, RenderContext(color=False, unicode=False, terminal_width=120, details=False)
    )
    assert "d" * 64 in rendered

    h._admin_rebind(
        argparse.Namespace(
            selector="p1", operation_id="op-0001", expected="d" * 64, authorize_rebind=True, confirm_generation=None
        ),
        ctx,
    )
    h._admin_rebind(
        argparse.Namespace(
            selector="p1", operation_id="op-0001", expected=None, authorize_rebind=False, confirm_generation=None
        ),
        ctx,
    )
    h._admin_rebind(
        argparse.Namespace(
            selector="p1", operation_id="op-0001", expected=None, authorize_rebind=False, confirm_generation=None
        ),
        ctx,
    )
    conf = h._admin_rebind(
        argparse.Namespace(
            selector="p1", operation_id="op-0001", expected=None, authorize_rebind=False, confirm_generation="gen-succ"
        ),
        ctx,
    )
    assert [a for a, _ in seen_actions] == ["preview", "prepare", "install_successor", "record_precheck", "confirm"]
    assert len(precheck_requests) == 1
    req = precheck_requests[0]
    assert req.machine_name == MachineName("gpu-1")
    assert req.previous_generation == Incarnation("gen-old")
    assert req.successor_runtime_id == RuntimeId("b" * 64)
    assert req.successor_generation == Incarnation("gen-succ")
    assert req.shared_root == str(proj.shared_root)
    outcome = seen_actions[3][1]
    assert outcome is not None
    assert outcome.passed is True
    assert outcome.precheck_digest == precheck_digest
    assert outcome.checked_at == "2026-12-24T01:02:03Z"
    assert outcome.failure_reasons == ()
    assert conf.payload["status"] == "confirmed"


def test_admin_rebind_failed_precheck_returns_nonzero_and_renders_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp.app.commands import admin_ops

    ctx = _make_ctx(tmp_path)
    proj = _make_proj(tmp_path)
    rt_root = tmp_path / "rt"
    rt_root.mkdir(parents=True, exist_ok=True)
    binding = SimpleNamespace(
        project_id=proj.project_id,
        machine_name=MachineName("gpu-1"),
        shared_root=str(proj.shared_root),
        runtime_id=RuntimeId("b" * 64),
    )
    reg = SimpleNamespace(
        machine_name=MachineName("gpu-1"),
        registration_generation=Incarnation("gen-old"),
        status="retired",
        retired_at="2026-12-24T00:00:00Z",
    )
    precheck_digest = Digest("e" * 64)
    failure_reasons = (
        ReasonRef("recovery", "missing_shared_marker"),
        ReasonRef("recovery", "stale_generation"),
    )
    fake_precheck_result = SimpleNamespace(
        passed=False,
        precheck_digest=precheck_digest,
        checked_at="2026-12-24T02:03:04Z",
        failure_reasons=failure_reasons,
    )
    fake_pstore = SimpleNamespace(
        reader=SimpleNamespace(read_lease_policy=lambda: object()),
        inspect_retirement_evidence=lambda *_a, **_kw: SimpleNamespace(record=reg),
        precheck_successor_registration=lambda _req: fake_precheck_result,
    )
    fake_recovery_store = SimpleNamespace(
        read_operation=lambda op_id: SimpleNamespace(
            operation_id=op_id,
            project_id=proj.project_id,
            machine_name=MachineName("gpu-1"),
            previous_generation=Incarnation("gen-old"),
            successor_generation=Incarnation("gen-succ"),
            phase="awaiting_precheck",
            precheck_outcome=None,
        ),
        record_precheck_result=lambda _pid, _op_id, _outcome: SimpleNamespace(phase="awaiting_precheck"),
    )

    monkeypatch.setattr(
        h,
        "resolve_machine_paths",
        lambda _ctx: SimpleNamespace(root=rt_root, config_file=rt_root / "config.json"),
    )
    monkeypatch.setattr(
        h,
        "ProjectRegistry",
        lambda _paths: SimpleNamespace(
            load_snapshot=lambda: SimpleNamespace(confirmed_recoveries={}),
            resolve_selector=lambda _snap, _sel: binding,
        ),
    )
    monkeypatch.setattr(h, "ProjectStore", lambda _root: fake_pstore)
    monkeypatch.setattr(h, "observe_local_clock", lambda **_kw: object())
    monkeypatch.setattr(h, "CapacityLedger", lambda _paths: object())
    monkeypatch.setattr(h, "RecoveryStore", lambda *_a, **_kw: fake_recovery_store)

    monkeypatch.setattr(admin_ops, "_resolve_paths", lambda *_a, **_kw: SimpleNamespace(root=rt_root))
    monkeypatch.setattr(admin_ops, "ProjectRegistry", lambda _paths: object())
    monkeypatch.setattr(admin_ops, "CapacityLedger", lambda _paths: object())
    monkeypatch.setattr(admin_ops, "RecoveryStore", lambda *_a, **_kw: fake_recovery_store)
    monkeypatch.setattr(h, "rebind_project", admin_ops.rebind_project)

    out = h._admin_rebind(
        argparse.Namespace(
            selector="p1",
            operation_id="op-fail-01",
            expected=None,
            authorize_rebind=False,
            confirm_generation=None,
        ),
        ctx,
    )
    assert out.exit_code == 1
    assert out.payload["precheck_passed"] is False
    assert out.payload["status"] == "failed"
    assert out.payload["failure_reasons"] == list(failure_reasons)
    assert out.payload["phase"] == "awaiting_precheck"

    rendered = render_project_operation(
        out.payload, RenderContext(color=False, unicode=False, terminal_width=120, details=False)
    )
    assert "failed" in rendered.lower()
    assert "completed" not in rendered.lower()


def test_group_create_distinguishes_empty_workers_from_omitted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = _make_proj(tmp_path)
    ctx = _make_ctx(tmp_path)
    seen: list[object] = []
    monkeypatch.setattr(h, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(h, "local_actor", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        h, "create_group", lambda _root, _name, *, workers=None, actor=None: seen.append(workers) or {"ok": True}
    )

    h._group_create(argparse.Namespace(name="g1", workers=[]), ctx)
    h._group_create(argparse.Namespace(name="g2", workers=None), ctx)
    assert seen == [{}, None]


def test_group_list_uses_list_groups_page_and_preserves_filter_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _make_proj(tmp_path)
    ctx = _make_ctx(tmp_path, project_arg=str(proj.project_root), expected_machine="gpu-2")
    monkeypatch.setattr(h, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(h, "make_query_facade", lambda *_a, **_kw: object())
    monkeypatch.setattr(h, "resolve_runtime_root", lambda _ctx: tmp_path / "rt")
    page_mock = MagicMock(
        return_value={"items": [], "groups": [], "filters": {"all_groups": True, "page_size": 10}, "has_more": False}
    )
    monkeypatch.setattr(h, "list_groups_page", page_mock)

    out = h._group_list(
        argparse.Namespace(
            page_size="10", cursor="cur1", all_groups=True, dispatch="active", worker_state="active", attention=True
        ),
        ctx,
    )
    assert page_mock.call_args.kwargs == {
        "shared_root": proj.shared_root,
        "page_size": 10,
        "cursor": "cur1",
        "all_groups": True,
        "dispatch": "active",
        "worker_state": "active",
        "attention": True,
    }
    assert out.payload["filters"]["project"] == str(proj.project_root)
    assert out.payload["filters"]["runtime_root"] == str(tmp_path / "rt")
    assert out.payload["filters"]["expect_machine"] == "gpu-2"


def test_group_show_unreadable_exits_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = _make_proj(tmp_path)
    ctx = _make_ctx(tmp_path)
    monkeypatch.setattr(h, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(h, "make_query_facade", lambda *_a, **_kw: object())
    monkeypatch.setattr(
        h,
        "show_group",
        lambda *_a, **_kw: SimpleNamespace(
            reason=None,
            coverage=SimpleNamespace(state=CoverageState.UNVERIFIED),
            warnings=("group_unreadable",),
        ),
    )
    out = h._group_show(argparse.Namespace(name="g1", progress=False), ctx)
    assert out.exit_code == 1


def test_task_list_order_view_fields_and_page_aware_enrichment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = _make_proj(tmp_path)
    ctx = _make_ctx(tmp_path)
    monkeypatch.setattr(h, "resolve_project_ctx", lambda *_a, **_kw: proj)

    with pytest.raises(UsageError):
        h._task_list(
            argparse.Namespace(
                view="progress",
                fields="queue-rank",
                order="latest",
                page_size=None,
                cursor=None,
                phase=None,
                group=None,
                name=None,
                limit=None,
            ),
            ctx,
        )
    with pytest.raises(UsageError):
        h._parse_task_list_fields("rank,queue-rank")
    for bad_fields in ("task,,name", ",name", "name,", "", "   "):
        with pytest.raises(UsageError):
            h._parse_task_list_fields(bad_fields)
    for bad_limit in (0, 1001):
        with pytest.raises(UsageError):
            h._task_list(
                argparse.Namespace(
                    view=None,
                    fields=None,
                    order="task-id",
                    page_size=None,
                    cursor=None,
                    phase=None,
                    group=None,
                    name=None,
                    limit=bad_limit,
                ),
                ctx,
            )
    with pytest.raises(UsageError):
        h._task_list(
            argparse.Namespace(
                view=None,
                fields=None,
                order="task-id",
                page_size="1001",
                cursor=None,
                phase=None,
                group=None,
                name=None,
                limit=None,
            ),
            ctx,
        )
    assert h._parse_task_list_fields("queue-rank,activity,report-age,claimed-machine,location") == (
        "task",
        "queue-rank",
        "activity",
        "report-age",
        "claimed-machine",
        "location",
    )

    items = tuple({"task_id": f"t{i:03d}"} for i in range(65))
    seen_budget: list[int] = []
    facade = MagicMock()
    facade.run_read_only.side_effect = lambda fn: fn()
    monkeypatch.setattr(h, "make_query_facade", lambda *_a, **_kw: facade)
    monkeypatch.setattr(
        h, "_enrich_ps_rows", lambda _f, _l, _r, rows, *, budget, **_kw: (seen_budget.extend(budget), rows)[1]
    )
    page_mock = MagicMock(return_value=SimpleNamespace(items=items, to_dict=lambda: {"items": list(items)}))
    monkeypatch.setattr(h, "list_tasks_page", page_mock)

    # claimed-machine alone must NOT trigger _enrich_ps_rows
    h._task_list(
        argparse.Namespace(
            view=None,
            fields="claimed-machine",
            order="task-id",
            page_size="65",
            cursor=None,
            phase=None,
            group=None,
            name=None,
            limit=None,
        ),
        ctx,
    )
    assert seen_budget == []

    h._task_list(
        argparse.Namespace(
            view="progress",
            fields=None,
            order="latest",
            page_size="65",
            cursor=None,
            phase=None,
            group=None,
            name=None,
            limit=None,
        ),
        ctx,
    )
    assert page_mock.call_args.kwargs["order"] == "latest"
    assert seen_budget == [65]


def test_admin_clean_dry_run_uses_assess_cleanup_eligibility(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = _make_proj(tmp_path)
    ctx = _make_ctx(tmp_path)
    monkeypatch.setattr(h, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(h, "_collect_clean_candidates", lambda *_a, **_kw: (["t1", "t2"], "verified", None))
    monkeypatch.setattr(
        h,
        "assess_cleanup_eligibility",
        lambda *_a, **_kw: {
            "eligible_task_ids": ["t1"],
            "blocked_task_ids": ["t2"],
            "blocked": {"t2": [{"code": "dependent_retained", "message": "retained dependent"}]},
        },
    )
    out = h._admin_clean(
        argparse.Namespace(
            dry_run=True, max_work_items=64, older_than="30d", task_id=None, waive_unregistered_machines=[]
        ),
        ctx,
    )
    assert out.payload["eligible_task_ids"] == ["t1"]
    assert out.payload["blocked_task_ids"] == ["t2"]
    assert out.payload["skipped"] == {"t2": [{"code": "dependent_retained", "message": "retained dependent"}]}
    assert out.payload["count"] == 1

    # Unverified coverage dry-run must NOT report candidates as eligible.
    monkeypatch.setattr(h, "_collect_clean_candidates", lambda *_a, **_kw: (["t1", "t2"], "unverified", None))
    unver = h._admin_clean(
        argparse.Namespace(
            dry_run=True, max_work_items=64, older_than="30d", task_id=None, waive_unregistered_machines=[]
        ),
        ctx,
    )
    assert unver.exit_code == 6
    assert unver.payload["eligible_task_ids"] == []
    assert unver.payload["count"] == 0

    # Non-dry-run returns clean_project mapping directly with completion-state keys intact.
    monkeypatch.setattr(h, "_collect_clean_candidates", lambda *_a, **_kw: (["t1"], "verified", None))
    clean_res = {
        "cleaned": ["t1"],
        "obligation_states": {"o1": "completed"},
        "completed_obligations": ["o1"],
        "waiting_obligations": [],
        "blocked_obligations": [],
    }
    monkeypatch.setattr(h, "clean_project", lambda *_a, **_kw: clean_res)
    done = h._admin_clean(
        argparse.Namespace(
            dry_run=False, max_work_items=64, older_than="30d", task_id=None, waive_unregistered_machines=[]
        ),
        ctx,
    )
    assert done.payload is clean_res


def test_admin_check_forwards_max_work_items(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = _make_proj(tmp_path)
    ctx = _make_ctx(tmp_path)
    monkeypatch.setattr(h, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(h, "make_query_facade", lambda *_a, **_kw: object())
    verify_mock = MagicMock(
        return_value=SimpleNamespace(verified=True, warnings=(), coverage=SimpleNamespace(state=CoverageState.VERIFIED))
    )
    monkeypatch.setattr(h, "verify_integrity", verify_mock)
    h._admin_check(argparse.Namespace(max_work_items=7, identity=False, strict=False), ctx)
    assert verify_mock.call_args.kwargs["max_work_items"] == 7


def test_task_attempts_bounds_cursor_and_single_numbered_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _make_proj(tmp_path)
    ctx = _make_ctx(tmp_path)
    monkeypatch.setattr(h, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(h, "make_query_facade", lambda *_a, **_kw: object())

    # Numbered lookup calls show_task_attempt once (no list_task_attempts double-collect).
    tid = "0123456789ab"
    cov = CoverageEnvelope(state=CoverageState.VERIFIED, verdict=ProofVerdict.VERIFIED)
    att_mock = MagicMock(return_value=TaskAttemptsView(tid, (), 0, coverage=cov))
    show_mock = MagicMock(return_value=SimpleNamespace(attempt_id="a2", phase="succeeded", reason=None))
    monkeypatch.setattr(h, "list_task_attempts", att_mock)
    monkeypatch.setattr(h, "show_task_attempt", show_mock)

    h._task_attempts(argparse.Namespace(task_id=tid, attempt_number=2, limit=20, cursor=None), ctx)
    att_mock.assert_not_called()
    assert show_mock.call_args.kwargs["attempt_number"] == 2

    # Unreadable evidence must not be misclassified as attempt_not_found.
    show_mock.return_value = SimpleNamespace(
        attempt_id="unavailable", phase="unavailable", reason=ReasonRef("query", "task_unreadable")
    )
    with pytest.raises(OperationalError) as exc_info:
        h._task_attempts(argparse.Namespace(task_id=tid, attempt_number=2, limit=20, cursor=None), ctx)
    assert exc_info.value.code == "task_unreadable"

    # Default limit is 20; out-of-range limits fail with UsageError.
    h._task_attempts(argparse.Namespace(task_id=tid, attempt_number=None, limit=None, cursor="cur"), ctx)
    assert att_mock.call_args.kwargs["limit"] == 20
    assert att_mock.call_args.kwargs["cursor"] == "cur"
    for bad_limit in (0, 101):
        with pytest.raises(UsageError):
            h._task_attempts(argparse.Namespace(task_id=tid, attempt_number=None, limit=bad_limit, cursor=None), ctx)


def test_list_task_attempts_populates_next_cursor_has_more_and_total_count(tmp_path: Path) -> None:
    import json
    from datetime import datetime, timezone

    from qqtools.plugins.qexp import kernel, project, storage
    from qqtools.plugins.qexp.app.queries import QueryFacade
    from qqtools.plugins.qexp.kernel.models import TaskPlacement
    from qqtools.plugins.qexp.project.task_cell import (
        TaskAggregate,
        TaskCellStore,
        TaskSchedulingState,
        TaskSpecRef,
        TxDecisionRecord,
        TxDecisionTable,
    )

    root = tmp_path / "shared" / ".qexp"
    rt = tmp_path / "rt"
    rt.mkdir(parents=True, exist_ok=True)
    store = storage.DurableStore()
    actor = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=kernel.MachineName("m1"))
    proj = project.ProjectStore(root, storage=store, require_class_a_for_multiwriter=False)
    proj.initialize_project(
        actor=actor,
        project_id=ProjectId("proj-page-real"),
        updated_at=datetime(2026, 12, 24, 5, 0, 0, tzinfo=timezone.utc),
    )
    layout = proj.layout
    facade = QueryFacade(rt, shared_root=root, process_wide_guard=False, store=store)
    tid = TaskId("0123456789ab")
    att_dir = layout.shared_root / "attempts" / tid.value
    att_dir.mkdir(parents=True, exist_ok=True)
    dig = Digest(storage.canonical_json_digest({"spec": "paging"}))
    hot = {}
    for i in range(1, 5):
        aid = kernel.AttemptId(tid, i)
        rel = f"attempts/{tid.value}/{i}.json"
        (layout.shared_root / rel).write_text(
            json.dumps(
                {
                    "schema_format": project.FORMAT_VERSION,
                    "kind": "attempt_archive",
                    "task_id": tid.value,
                    "attempt_id": aid.value,
                    "attempt_number": i,
                    "phase": "succeeded",
                    "machine_name": "m1",
                    "exit_code": 0,
                }
            ),
            encoding="utf-8",
        )
        hot[f"tx-{i}"] = TxDecisionRecord(
            tx_id=kernel.TxId(f"tx-{i}"),
            subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
            op_kind="archive",
            rev=1,
            outcome="committed",
            commit_nonce=f"n{i}",
            input_digest=dig,
            summary={"archive_attempt_ref": rel, "attempt_id": aid.value},
        )
    task = TaskAggregate(
        task_id=tid,
        name="t-paging",
        phase="succeeded",
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/tmp",
            spec_digest=dig,
            inline_spec={"command": ["echo", "ok"]},
        ),
        scheduling=TaskSchedulingState(queue_rank=1),
        placement=TaskPlacement(mode=kernel.PlacementMode.GROUP),
        created_at="2026-12-24T05:00:00Z",
        updated_at="2026-12-24T05:00:00Z",
        phase_changed_at="2026-12-24T05:00:00Z",
        tx_decisions=TxDecisionTable(hot=hot),
        rev=kernel.Revision(1),
    )
    cells = TaskCellStore(layout, storage=store, locks=proj.locks)
    init_tx = kernel.TxId(f"tx-init-{tid.value}")
    res = cells.publish_task_via_tx(
        proj._services().project_tx,
        tid,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=init_tx,
        build_update=lambda _cur: cells.prepare_overflows(task, tx_id=init_tx) + ((),),
        actor=actor,
    )
    assert res.outcome == "won"

    p1 = list_task_attempts(facade, tid, limit=2, cursor=None)
    assert [a.attempt_number for a in p1.attempts] == [1, 2]
    assert p1.has_more is True
    assert p1.next_cursor == "2"
    assert p1.total_count is None
    assert p1.coverage.state is CoverageState.VERIFIED

    p2 = list_task_attempts(facade, tid, limit=2, cursor=p1.next_cursor)
    assert [a.attempt_number for a in p2.attempts] == [3, 4]
    assert p2.has_more is False
    assert p2.next_cursor is None
    assert p2.total_count == 4
    assert p2.coverage.state is CoverageState.VERIFIED


def test_mutation_handlers_pass_allowed_phase_handles_and_placement_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _make_proj(tmp_path)
    ctx = _make_ctx(tmp_path)
    seen: list[tuple[str, object]] = []
    monkeypatch.setattr(h, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(h, "make_query_facade", lambda *_a, **_kw: object())
    monkeypatch.setattr(h, "local_actor", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        h,
        "collect_frozen_targets",
        lambda _root, _t, **kw: (seen.append(("handles", kw.get("allowed_phase_handles"))), ("t1", "t2"))[1],
    )
    res_obj = SimpleNamespace(
        items=(), aborted=False, failed_count=0, conflict_count=0, skipped_count=0, to_dict=lambda: {"items": []}
    )
    monkeypatch.setattr(h, "pause_tasks", lambda *_a, **_kw: res_obj)
    monkeypatch.setattr(h, "resume_tasks", lambda *_a, **_kw: res_obj)
    monkeypatch.setattr(h, "move_tasks", lambda *_a, **_kw: res_obj)
    seen_placement_dry_runs: list[bool] = []
    monkeypatch.setattr(
        h,
        "set_task_placement",
        lambda *_a, **kw: (seen_placement_dry_runs.append(bool(kw.get("dry_run"))), res_obj)[1],
    )

    h._task_pause(argparse.Namespace(targets=["@queued"], dry_run=True), ctx)
    h._task_resume(argparse.Namespace(targets=["@queued"], dry_run=True), ctx)
    h._task_move(argparse.Namespace(targets=["@queued"], front=True, dry_run=True), ctx)
    out = h._task_placement_set(
        argparse.Namespace(targets=["t1", "t2"], group_pool=True, placement_workers=None, dry_run=True), ctx
    )

    assert seen == [
        ("handles", ALLOWED_PHASE_HANDLES_BY_COMMAND["pause"]),
        ("handles", ALLOWED_PHASE_HANDLES_BY_COMMAND["resume"]),
        ("handles", ALLOWED_PHASE_HANDLES_BY_COMMAND["move"]),
        ("handles", ALLOWED_PHASE_HANDLES_BY_COMMAND["placement_set"]),
    ]
    assert seen_placement_dry_runs == [True, True]
    assert out.payload.operation == "placement_set"


def test_register_projects_from_pool_does_not_recreate_removed_inventory_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M1: interleaved removal before upsert commit fails closed with inventory_missing_entry."""
    from qqtools.plugins.qexp.app.commands import setup_lifecycle
    from qqtools.plugins.qexp.machine import MachinePaths, ProjectRegistry

    rt = tmp_path / "rt"
    p1 = tmp_path / "p1" / ".qexp"
    p2 = tmp_path / "p2" / ".qexp"
    setup_lifecycle.init_agent_runtime(rt, machine_name="node-a", allow_volatile_for_test=True)
    setup_lifecycle.init_project(p1, machine_name="node-a")
    setup_lifecycle.init_project(p2, machine_name="node-a")
    b1 = setup_lifecycle.register_project(rt, p1, allow_volatile_for_test=True)
    b2 = setup_lifecycle.register_project(rt, p2, allow_volatile_for_test=True)

    # Remove p2 from registry only, turning it into a legitimate inventory-only entry.
    paths = MachinePaths.resolve(rt, allow_volatile_for_test=True)
    reg = ProjectRegistry(paths)
    snap = reg.load_uncached()
    inv = reg.load_inventory()
    reg._write_snapshot(
        type(snap)(
            revision=snap.revision.next(),
            bindings=(b1,),
            active_recoveries=snap.active_recoveries,
            confirmed_recoveries=snap.confirmed_recoveries,
        )
    )
    assert any(e["project_id"] == b2.project_id.value for e in inv["entries"])

    # Simulate another command deleting p2's inventory entry between pool enumeration and upsert commit.
    orig_upsert = ProjectRegistry.upsert_binding
    removed_once = False

    def _interleaved_upsert(self, binding, **kwargs):
        nonlocal removed_once
        if binding.project_id == b2.project_id and not removed_once:
            removed_once = True
            self.remove_inventory_entry(b2.project_id.value)
        return orig_upsert(self, binding, **kwargs)

    monkeypatch.setattr(ProjectRegistry, "upsert_binding", _interleaved_upsert)

    res = setup_lifecycle.register_projects_from_pool(rt, allow_volatile_for_test=True)
    assert removed_once is True
    assert res["count"] == 1
    assert [row["project_id"] for row in res["registered"]] == [b1.project_id.value]
    assert res["failed_count"] == 1
    assert res["failures"][0]["project_id"] == b2.project_id.value
    assert res["failures"][0]["code"] == "inventory_missing_entry"
    assert all(e["project_id"] != b2.project_id.value for e in reg.load_inventory()["entries"])
    assert all(b.project_id != b2.project_id for b in reg.load_uncached().bindings)


def test_upsert_binding_first_enrollment_inventory_before_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M2: first enrollment persists inventory before registry and remains cleanly retryable."""
    from qqtools.plugins.qexp.machine import (
        MachineIdentity,
        MachinePaths,
        ProjectBinding,
        ProjectRegistry,
        RegistryError,
    )

    paths = MachinePaths.resolve(tmp_path / "rt", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths).load_or_initialize()
    reg = ProjectRegistry(paths)
    shared = tmp_path / "proj-a" / ".qexp"
    shared.mkdir(parents=True)
    binding = ProjectBinding(
        project_id=ProjectId("proj-first-001"),
        shared_root=str(shared),
        machine_name=MachineName("node-a"),
        enabled=True,
        binding_generation=Incarnation("gen-001"),
        runtime_id=ident.runtime_id,
        runtime_root=str(paths.root),
    )

    # Case 1: inventory write fails -> registry stays completely untouched and retryable.
    orig_write_inv = ProjectRegistry._write_inventory
    monkeypatch.setattr(
        ProjectRegistry, "_write_inventory", lambda _self, _inv: (_ for _ in ()).throw(OSError("disk full"))
    )
    with pytest.raises(RegistryError) as exc_info:
        reg.upsert_binding(binding)
    assert exc_info.value.code == "inventory_mirror_incomplete"
    assert reg.load_uncached().bindings == ()
    assert reg.load_uncached().revision.value == 0
    assert reg.load_inventory()["entries"] == []

    # Case 2: inventory write succeeds, registry write fails -> valid inventory-only entry remains, retry succeeds.
    monkeypatch.setattr(ProjectRegistry, "_write_inventory", orig_write_inv)
    orig_write_snap = ProjectRegistry._write_snapshot
    monkeypatch.setattr(
        ProjectRegistry, "_write_snapshot", lambda _self, _snap: (_ for _ in ()).throw(OSError("snap fail"))
    )
    with pytest.raises(OSError, match="snap fail"):
        reg.upsert_binding(binding)
    assert reg.load_uncached().bindings == ()
    inv_after = reg.load_inventory()
    assert inv_after["entries"] == [{"project_id": "proj-first-001", "shared_root": str(shared), "enabled": True}]

    # Retry succeeds and reuses the existing inventory entry without duplicating or bumping inventory rev.
    monkeypatch.setattr(ProjectRegistry, "_write_snapshot", orig_write_snap)
    snap_ok = reg.upsert_binding(binding)
    assert [b.project_id for b in snap_ok.bindings] == [binding.project_id]
    assert reg.load_inventory() == inv_after


def test_project_remove_inventory_only_and_project_list_visibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M3: CLI project remove handles inventory-only dict; project list merges inventory visibility."""
    import json

    from qqtools.plugins.qexp.app.cli.output.views_lifecycle import render_project_list
    from qqtools.plugins.qexp.app.commands import setup_lifecycle
    from qqtools.plugins.qexp.app.commands.context import save_context
    from qqtools.plugins.qexp.machine import MachinePaths, ProjectRegistry

    rt = tmp_path / "rt"
    p_live = tmp_path / "live" / ".qexp"
    p_inv_only = tmp_path / "inv-only" / ".qexp"
    setup_lifecycle.init_agent_runtime(rt, machine_name="node-a", allow_volatile_for_test=True)
    setup_lifecycle.init_project(p_live, machine_name="node-a")
    setup_lifecycle.init_project(p_inv_only, machine_name="node-a")
    b_live = setup_lifecycle.register_project(rt, p_live, allow_volatile_for_test=True)
    b_inv_only = setup_lifecycle.register_project(rt, p_inv_only, allow_volatile_for_test=True)

    paths = MachinePaths.resolve(rt, allow_volatile_for_test=True)
    reg = ProjectRegistry(paths)
    snap = reg.load_uncached()
    reg._write_snapshot(
        type(snap)(
            revision=snap.revision.next(),
            bindings=(b_live,),
            active_recoveries=snap.active_recoveries,
            confirmed_recoveries=snap.confirmed_recoveries,
        )
    )
    # Diverge live project's stored inventory enabled flag (effective=True, inventory=False).
    inv = reg.load_inventory()
    entries = []
    for entry in inv["entries"]:
        if entry["project_id"] == b_live.project_id.value:
            entries.append({**entry, "enabled": False})
        else:
            entries.append(entry)
    reg._write_inventory({"schema_version": 2, "revision": inv["revision"] + 1, "entries": entries})
    save_context(rt, p_live, project_id=b_live.project_id)

    ctx = _make_ctx(tmp_path)
    monkeypatch.setattr(h, "resolve_machine_paths", lambda _ctx: paths)
    monkeypatch.setattr(h, "resolve_runtime_root", lambda _ctx: rt)

    list_out = h._project_list(argparse.Namespace(), ctx)
    assert list_out.exit_code == 0
    payload = list_out.payload
    assert payload["registry_revision"] == reg.load_uncached().revision.value
    assert payload["inventory_revision"] == reg.load_inventory()["revision"]
    assert payload["saved_project_root"] == str(p_live)
    by_id = {row["project_id"]: row for row in payload["projects"]}
    assert by_id[b_live.project_id.value]["enabled"] is False
    assert by_id[b_live.project_id.value]["effective_enabled"] is True
    assert by_id[b_live.project_id.value]["inventory_enabled"] is False
    assert by_id[b_live.project_id.value]["inventory_converged"] is False
    assert by_id[b_live.project_id.value]["status"] == "enabled"
    assert by_id[b_inv_only.project_id.value]["effective_enabled"] is None
    assert by_id[b_inv_only.project_id.value]["inventory_enabled"] is True
    assert by_id[b_inv_only.project_id.value]["inventory_converged"] is True
    assert by_id[b_inv_only.project_id.value]["status"] == "inventory_only"

    # JSON serializable + human rendering (summary and details).
    assert json.loads(json.dumps(payload))["count"] == 2
    human = render_project_list(payload, RenderContext(color=False, unicode=False, terminal_width=120, details=False))
    assert "saved only" in human
    assert "effective: enabled, inventory: disabled" in human
    assert "default context" in human
    details = render_project_list(payload, RenderContext(color=False, unicode=False, terminal_width=120, details=True))
    assert f"Registry rev {payload['registry_revision']}" in details
    assert f"Inventory rev {payload['inventory_revision']}" in details

    # Remove the inventory-only entry through the CLI handler (must not crash with AttributeError).
    orig_remove = h.remove_project
    monkeypatch.setattr(
        h,
        "remove_project",
        lambda rt_root, selector, **kw: orig_remove(rt_root, selector, allow_volatile_for_test=True, **kw),
    )
    rm_out = h._project_remove(argparse.Namespace(selector=b_inv_only.project_id.value), ctx)
    assert rm_out.exit_code == 0
    assert rm_out.payload["action"] == "remove"
    assert rm_out.payload["binding"]["project_id"] == b_inv_only.project_id.value
    assert rm_out.payload["binding"]["inventory_only_removed"] is True
    assert all(e["project_id"] != b_inv_only.project_id.value for e in reg.load_inventory()["entries"])


def test_project_list_conflict_missing_inv_details_cue_pool_oserror_and_remove_mirror_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover Astra follow-ups: conflict dual rows, missing inventory cue, pool OSError, remove mirror error."""
    from qqtools.plugins.qexp.app.cli.output.views_lifecycle import render_project_list
    from qqtools.plugins.qexp.app.commands import setup_lifecycle
    from qqtools.plugins.qexp.machine import MachinePaths, ProjectRegistry, RegistryError

    rt = tmp_path / "rt"
    p1 = tmp_path / "p1" / ".qexp"
    p2 = tmp_path / "p2" / ".qexp"
    setup_lifecycle.init_agent_runtime(rt, machine_name="node-a", allow_volatile_for_test=True)
    setup_lifecycle.init_project(p1, machine_name="node-a")
    setup_lifecycle.init_project(p2, machine_name="node-a")
    b1 = setup_lifecycle.register_project(rt, p1, allow_volatile_for_test=True)
    b2 = setup_lifecycle.register_project(rt, p2, allow_volatile_for_test=True)

    paths = MachinePaths.resolve(rt, allow_volatile_for_test=True)
    reg = ProjectRegistry(paths)

    # (a) Conflicting project_id with different root keeps both rows visible in project list.
    conflict_root = str(tmp_path / "moved-p1" / ".qexp")
    inv = reg.load_inventory()
    reg._write_inventory(
        {
            "schema_version": 2,
            "revision": inv["revision"] + 1,
            "entries": [
                {"project_id": b1.project_id.value, "shared_root": conflict_root, "enabled": False},
                {"project_id": b2.project_id.value, "shared_root": b2.shared_root, "enabled": True},
            ],
        }
    )
    ctx = _make_ctx(tmp_path)
    monkeypatch.setattr(h, "resolve_machine_paths", lambda _ctx: paths)
    out = h._project_list(argparse.Namespace(), ctx)
    conflict_rows = [r for r in out.payload["projects"] if r["project_id"] == b1.project_id.value]
    assert len(conflict_rows) == 2
    by_root = {r["shared_root"]: r for r in conflict_rows}
    assert by_root[b1.shared_root]["status"] == "conflicting"
    assert by_root[b1.shared_root]["inventory_enabled"] is None
    assert by_root[b1.shared_root]["inventory_converged"] is False
    assert by_root[conflict_root]["status"] == "conflicting"
    assert by_root[conflict_root]["effective_enabled"] is None
    assert by_root[conflict_root]["inventory_enabled"] is False
    assert by_root[conflict_root]["inventory_converged"] is False

    # (d) render_project_list missing inventory wording + --details divergence cue.
    human = render_project_list(
        out.payload, RenderContext(color=False, unicode=False, terminal_width=120, details=False)
    )
    assert "effective: enabled, inventory: missing" in human
    details = render_project_list(
        out.payload, RenderContext(color=False, unicode=False, terminal_width=120, details=True)
    )
    assert "Some project inventory mirrors are still syncing." in details

    # Restore clean inventory for (b) and (c).
    reg._write_inventory(inv)

    # (b) OSError during pool enrollment records entry failure and continues to next entry.
    orig_reg_proj = setup_lifecycle.register_project
    calls: list[str] = []

    def _oserror_on_first(rt_root, shared_root, **kwargs):
        calls.append(str(shared_root))
        if str(shared_root) == b1.shared_root:
            raise OSError("transient io error")
        return orig_reg_proj(rt_root, shared_root, **kwargs)

    monkeypatch.setattr(setup_lifecycle, "register_project", _oserror_on_first)
    pool_res = setup_lifecycle.register_projects_from_pool(rt, allow_volatile_for_test=True)
    assert len(calls) == 2
    assert pool_res["count"] == 1
    assert pool_res["failed_count"] == 1
    assert pool_res["failures"][0]["project_id"] == b1.project_id.value
    assert "transient io error" in pool_res["failures"][0]["error"]

    # (c) inventory_mirror_incomplete on remove_project preserves code/details and omits blocker message.
    setup_lifecycle.disable_project(rt, b2.project_id.value, allow_volatile_for_test=True)

    def _mirror_fail(_self, *_a, **_kw):
        raise RegistryError(
            "inventory_mirror_incomplete",
            "Registry committed removal at revision 9, but inventory mirror failed: boom",
            details={"registry_committed": True, "registry_revision": 9},
        )

    monkeypatch.setattr(ProjectRegistry, "remove_binding", _mirror_fail)
    with pytest.raises(OperationalError) as exc_info:
        setup_lifecycle.remove_project(rt, b2.project_id.value, allow_volatile_for_test=True)
    assert exc_info.value.code == "inventory_mirror_incomplete"
    assert "active responsibilities" not in str(exc_info.value)
    assert exc_info.value.details == {"registry_committed": True, "registry_revision": 9}
