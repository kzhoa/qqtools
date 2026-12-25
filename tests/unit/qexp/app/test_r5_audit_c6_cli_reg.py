"""Wave-5 R5-C6 regression tests for CLI, submission idempotency, up, and registry loss."""

from __future__ import annotations

import io
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp.app.cli import dispatch, handlers_everyday
from qqtools.plugins.qexp.app.cli.dispatch import CliRuntimeContext
from qqtools.plugins.qexp.app.commands import setup_lifecycle, submission
from qqtools.plugins.qexp.app.commands.manifest import parse_manifest_file
from qqtools.plugins.qexp.app.commands.models import OperationalError, ProjectResolution, UpPlan, UsageError
from qqtools.plugins.qexp.kernel import (
    ExpectedRevision,
    GroupName,
    Incarnation,
    MachineName,
    OperationId,
    PrincipalCapabilities,
    PrincipalKind,
    ProjectId,
    Revision,
    RuntimeId,
    TaskId,
    VerifiedActor,
)
from qqtools.plugins.qexp.machine import MachinePaths, ProjectRegistry, RegistryError
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest


def _make_ctx(
    tmp_path: Path,
    *,
    stdout: io.StringIO | None = None,
    stderr: io.StringIO | None = None,
    stdin: io.StringIO | None = None,
    output_format: str = "json",
    project_arg: str | None = None,
    runtime_root: Path | None = None,
    yes: bool = False,
    no_input: bool = False,
) -> CliRuntimeContext:
    return CliRuntimeContext(
        runtime_root=runtime_root or tmp_path / "rt",
        expected_machine=None,
        project_arg=project_arg,
        output_format=output_format,  # type: ignore[arg-type]
        details=False,
        quiet=False,
        yes=yes,
        no_input=no_input,
        color=False,
        unicode=False,
        terminal_width=120,
        is_tty=False,
        stdin=stdin if stdin is not None else io.StringIO(""),
        stdout=stdout if stdout is not None else io.StringIO(),
        stderr=stderr if stderr is not None else io.StringIO(),
        cwd=tmp_path,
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
# T3-P1-01: post-commit @last warning emitted once & never escapes as rejected
# ---------------------------------------------------------------------------


def test_t3_p1_01_last_pointer_warning_not_written_twice_or_interrupted_in_submit(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj = _proj_res(tmp_path)
    stream = io.StringIO()
    req = SubmissionRequest(
        items=(SubmissionItemInput(command=("echo", "hi"), working_directory=str(tmp_path), requested_gpus=1),),
        idempotency_key="idem-last-warn",
    )

    fake_prepared = SimpleNamespace(
        operation_id=OperationId("sub_000000000000000000000001"),
        prepared_rev=Revision(1),
        idempotency_key="idem-last-warn",
        reused_existing=False,
        manifest=SimpleNamespace(state="PREPARED", page_count=0),
    )
    fake_sub_result = SimpleNamespace(
        operation_id=OperationId("sub_000000000000000000000001"),
        task_ids=(TaskId("a" * 12),),
        group_name=None,
        replayed=False,
        allocated_rank_range=None,
        group_seq_range=None,
    )

    class _FakeStore:
        def __init__(self) -> None:
            self.reader = SimpleNamespace(read_group=lambda *a, **kw: None)

        def lookup_existing_submission(self, *a: Any, **kw: Any) -> None:
            return None

        def validate_submission_prerequisites(self, *a: Any, **kw: Any) -> None:
            return None

        def prepare_submission(self, *a: Any, **kw: Any) -> Any:
            return fake_prepared

        def continue_submission(self, *a: Any, **kw: Any) -> Any:
            return fake_sub_result

    res = submission.submit_tasks(
        req,
        shared_root=proj.shared_root,
        runtime_root=rt,
        project=proj,
        project_id=proj.project_id,
        actor=_actor(),
        activate=False,
        disclosure_stream=stream,
        project_store=_FakeStore(),
        require_class_a_for_multiwriter=False,
    )
    assert res.outcome == "committed"
    assert res.task_ids == ("a" * 12,)
    # Normal commit succeeds with no @last warning.
    assert res.warnings == ()

    # Now force save_last_pointer to fail and verify disclosure_stream does NOT receive a duplicate @last warning.
    stream2 = io.StringIO()
    with patch(
        "qqtools.plugins.qexp.app.commands.submission.save_last_pointer",
        side_effect=OSError("disk full"),
    ):
        res2 = submission.submit_tasks(
            req,
            shared_root=proj.shared_root,
            runtime_root=rt,
            project=proj,
            project_id=proj.project_id,
            actor=_actor(),
            activate=False,
            disclosure_stream=stream2,
            project_store=_FakeStore(),
            require_class_a_for_multiwriter=False,
        )
    assert res2.outcome == "committed"
    assert res2.task_ids == ("a" * 12,)
    assert any("Failed to update @last pointer" in w for w in res2.warnings)
    # Direct write to disclosure_stream was removed so dispatch emits the warning only once via stderr_lines.
    assert "@last" not in stream2.getvalue()

    # Interrupting stderr inside dispatch must not turn a committed receipt into rejected.
    class _FailOnWarningStderr(io.StringIO):
        def write(self, s: str) -> int:
            if "@last" in s:
                raise KeyboardInterrupt("operator interrupted warning")
            return super().write(s)

    out_buf = io.StringIO()
    err_buf = _FailOnWarningStderr()
    ctx = _make_ctx(tmp_path, stdout=out_buf, stderr=err_buf, runtime_root=rt, output_format="json")
    args = SimpleNamespace(
        manifest_file=None,
        argv=["echo", "hi"],
        group=None,
        name=None,
        cwd=str(tmp_path),
        cpu=True,
        gpus=None,
        cpus=None,
        env_assignments=[],
        inherit_env="none",
        live_progress_override=None,
        depends_on=[],
        front=False,
        workers=None,
        placement_workers=None,
        idempotency_key="idem-last-warn",
        dry_run=False,
        no_activate=True,
    )
    with (
        patch.object(handlers_everyday, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_everyday, "_local_runtime_id", return_value=None),
        patch.object(handlers_everyday, "local_actor", return_value=_actor()),
        patch.object(handlers_everyday, "local_machine_name", return_value="alpha"),
        patch.object(handlers_everyday, "make_query_facade", return_value=SimpleNamespace()),
        patch.object(handlers_everyday, "submit_tasks", return_value=res2),
    ):
        cli_out = handlers_everyday._porcelain_run(args, ctx)
    assert cli_out.payload.outcome == "committed"
    assert cli_out.payload.task_ids == ("a" * 12,)
    assert cli_out.stderr_lines == res2.warnings
    assert "@last" not in err_buf.getvalue()

    # Even if stderr raises KeyboardInterrupt when emitting stderr_lines in dispatch, JSON receipt is already emitted.
    fake_spec = SimpleNamespace(output_kinds=("submission",), handler="run", path=("run",))
    dispatch._emit_output(cli_out, fake_spec, ctx, args)
    emitted = json.loads(out_buf.getvalue())
    assert emitted["outcome"] == "committed"
    assert emitted["task_ids"] == ["a" * 12]


# ---------------------------------------------------------------------------
# T3-P1-02: manifest worker GPU limit preserved with --workers current
# ---------------------------------------------------------------------------


def test_t3_p1_02_manifest_gpu_limit_preserved_with_workers_current(tmp_path: Path) -> None:
    def _make_manifest(limit: int) -> Path:
        p = tmp_path / f"m_{limit}.yaml"
        p.write_text(
            f"group:\n"
            f"  name: g1\n"
            f"  workers:\n"
            f"    primary:\n"
            f"      alpha: {limit}\n"
            f"tasks:\n"
            f"  - key: job\n"
            f"    command: [echo, hi]\n"
            f"    requested_gpus: 1\n",
            encoding="utf-8",
        )
        return p

    proj = _proj_res(tmp_path, machine="alpha")
    captured: list[SubmissionRequest] = []

    def _capture_submit(req: SubmissionRequest, **kw: Any) -> Any:
        captured.append(req)
        return SimpleNamespace(
            outcome="committed",
            task_ids=("t_000000000001",),
            warnings=(),
            activation=None,
            error=None,
        )

    for limit in (1, 2):
        manifest_path = _make_manifest(limit)
        args = SimpleNamespace(
            manifest_file=str(manifest_path),
            argv=[],
            group=None,
            name=None,
            cwd=None,
            cpu=False,
            gpus=None,
            cpus=None,
            env_assignments=[],
            inherit_env="none",
            live_progress_override=None,
            depends_on=[],
            front=False,
            workers="current",
            placement_workers=None,
            only=None,
            deps=None,
            idempotency_key="idem-gpu-limit",
            dry_run=False,
            no_activate=True,
        )
        ctx = _make_ctx(tmp_path, runtime_root=tmp_path / "rt")
        with (
            patch.object(handlers_everyday, "resolve_project_ctx", return_value=proj),
            patch.object(handlers_everyday, "_local_runtime_id", return_value=None),
            patch.object(handlers_everyday, "local_actor", return_value=_actor("alpha")),
            patch.object(handlers_everyday, "local_machine_name", return_value="alpha"),
            patch.object(handlers_everyday, "make_query_facade", return_value=SimpleNamespace()),
            patch.object(handlers_everyday, "submit_tasks", side_effect=_capture_submit),
        ):
            handlers_everyday._porcelain_run(args, ctx)

    assert len(captured) == 2
    assert captured[0].raw_worker_delta == {"alpha": {"scheduling_role": "primary", "gpu_limit_gpus": 1}}
    assert captured[1].raw_worker_delta == {"alpha": {"scheduling_role": "primary", "gpu_limit_gpus": 2}}
    assert captured[0].raw_expected_active_workers == ("current",)
    assert captured[1].raw_expected_active_workers == ("current",)
    assert captured[0].raw_worker_delta != captured[1].raw_worker_delta


# ---------------------------------------------------------------------------
# T3-P1-03: --workers @all preserves raw selector & allows empty-roster replay
# ---------------------------------------------------------------------------


def test_t3_p1_03_workers_all_retains_raw_selector_and_allows_empty_roster_lookup(tmp_path: Path) -> None:
    d1, raw1 = handlers_everyday._parse_workers_delta_with_raw(
        "@all", group="g1", current_machine="alpha", eligible_machines=("alpha",)
    )
    d2, raw2 = handlers_everyday._parse_workers_delta_with_raw(
        "@all", group="g1", current_machine="alpha", eligible_machines=("alpha", "beta")
    )
    assert list(d1) == ["alpha"]
    assert list(d2) == ["alpha", "beta"]
    assert raw1 == {"@all": {"scheduling_role": "primary", "gpu_limit_gpus": None}}
    assert raw2 == raw1

    # Empty roster raises without allow_empty_all.
    with pytest.raises(OperationalError) as exc_info:
        handlers_everyday._parse_workers_delta_with_raw(
            "@all", group="g1", current_machine="alpha", eligible_machines=()
        )
    assert exc_info.value.code == "no_eligible_machines"

    # With allow_empty_all=True, returns empty worker_delta and preserves raw @all for idempotency lookup.
    d_empty, raw_empty = handlers_everyday._parse_workers_delta_with_raw(
        "@all", group="g1", current_machine="alpha", eligible_machines=(), allow_empty_all=True
    )
    assert d_empty == {}
    assert raw_empty == raw1

    # submit_tasks performs lookup_existing_submission FIRST; new op with empty @all raises no_eligible_machines.
    req = SubmissionRequest(
        items=(SubmissionItemInput(command=("echo", "hi"), working_directory=str(tmp_path), requested_gpus=1),),
        target_group=GroupName("g1"),
        create_group=True,
        worker_delta={},
        raw_worker_delta=raw_empty,
        raw_expected_active_workers=("@all",),
        idempotency_key="idem-all",
    )

    class _EmptyLookupStore:
        def __init__(self) -> None:
            self.reader = SimpleNamespace(read_group=lambda *a, **kw: None)
            self.looked_up = False

        def lookup_existing_submission(self, *a: Any, **kw: Any) -> None:
            self.looked_up = True
            return None

    store_miss = _EmptyLookupStore()
    with pytest.raises(OperationalError) as exc_miss:
        submission.submit_tasks(
            req,
            shared_root=tmp_path / "proj" / ".qexp",
            runtime_root=tmp_path / "rt",
            project=_proj_res(tmp_path),
            project_id=ProjectId("prj_0000000000000001"),
            actor=_actor(),
            activate=False,
            project_store=store_miss,
            require_class_a_for_multiwriter=False,
        )
    assert store_miss.looked_up is True
    assert exc_miss.value.code == "no_eligible_machines"

    # When existing submission IS found, empty-roster @all replays without raising no_eligible_machines.
    fake_prepared = SimpleNamespace(
        operation_id=OperationId("sub_000000000000000000000002"),
        prepared_rev=Revision(1),
        idempotency_key="idem-all",
        reused_existing=True,
        manifest=SimpleNamespace(state="COMMITTED", page_count=0),
    )

    class _ReplayStore:
        def __init__(self) -> None:
            self.reader = SimpleNamespace(read_group=lambda *a, **kw: None)

        def lookup_existing_submission(self, *a: Any, **kw: Any) -> Any:
            return fake_prepared

        def prepare_submission(self, *a: Any, **kw: Any) -> Any:
            return fake_prepared

        def continue_submission(self, *a: Any, **kw: Any) -> Any:
            return SimpleNamespace(
                operation_id=OperationId("sub_000000000000000000000002"),
                task_ids=(TaskId("b" * 12),),
                group_name=GroupName("g1"),
                replayed=True,
                allocated_rank_range=None,
                group_seq_range=None,
            )

    replay_res = submission.submit_tasks(
        req,
        shared_root=tmp_path / "proj" / ".qexp",
        runtime_root=tmp_path / "rt",
        project=_proj_res(tmp_path),
        project_id=ProjectId("prj_0000000000000001"),
        actor=_actor(),
        activate=False,
        project_store=_ReplayStore(),
        require_class_a_for_multiwriter=False,
    )
    assert replay_res.outcome == "committed"
    assert replay_res.task_ids == ("b" * 12,)

    # Real CLI _porcelain_run with --workers @all and --idempotency-key must defer roster enumeration
    # until after lookup_existing_submission misses (so a roster read failure cannot block replay).
    def _boom_roster() -> Any:
        raise OSError("roster unavailable")

    def _submit_expect_deferred(req_in: SubmissionRequest, **kw: Any) -> Any:
        assert kw.get("resolve_deferred_workers") is not None
        assert req_in.raw_worker_delta == {"@all": {"scheduling_role": "primary", "gpu_limit_gpus": None}}
        assert req_in.raw_expected_active_workers == ("@all",)
        assert req_in.worker_delta == {}
        return SimpleNamespace(
            outcome="committed",
            task_ids=("b" * 12,),
            warnings=(),
            activation=None,
            error=None,
        )

    cli_args = SimpleNamespace(
        manifest_file=None,
        argv=["echo", "hi"],
        group="g1",
        name=None,
        cwd=str(tmp_path),
        cpu=True,
        gpus=None,
        cpus=None,
        env_assignments=[],
        inherit_env="none",
        live_progress_override=None,
        depends_on=[],
        front=False,
        workers="@all",
        placement_workers=None,
        idempotency_key="idem-all",
        dry_run=False,
        no_activate=True,
    )
    fake_facade = SimpleNamespace(
        project_reader=lambda *a, **kw: SimpleNamespace(list_eligible_machine_names=_boom_roster)
    )
    with (
        patch.object(handlers_everyday, "resolve_project_ctx", return_value=_proj_res(tmp_path)),
        patch.object(handlers_everyday, "_local_runtime_id", return_value=None),
        patch.object(handlers_everyday, "local_actor", return_value=_actor()),
        patch.object(handlers_everyday, "local_machine_name", return_value="alpha"),
        patch.object(handlers_everyday, "make_query_facade", return_value=fake_facade),
        patch.object(handlers_everyday, "submit_tasks", side_effect=_submit_expect_deferred),
    ):
        cli_out = handlers_everyday._porcelain_run(cli_args, _make_ctx(tmp_path, runtime_root=tmp_path / "rt"))
    assert cli_out.payload.outcome == "committed"


# ---------------------------------------------------------------------------
# T3-P1-04: whitespace-padded ' @queued ' cannot bypass bulk / supersede checks
# ---------------------------------------------------------------------------


def test_t3_p1_04_cancel_strips_selector_before_bulk_and_supersede_checks(tmp_path: Path) -> None:
    proj = _proj_res(tmp_path)
    ctx = _make_ctx(tmp_path, yes=False, no_input=True)

    # --supersede-attempt ' @queued ' must be rejected as invalid_supersede_scope.
    args_sup = SimpleNamespace(
        targets=[" @queued "],
        group=None,
        all=False,
        supersede_attempt="att_000000000001",
    )
    with (
        patch.object(handlers_everyday, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_everyday, "local_machine_name", return_value="alpha"),
    ):
        with pytest.raises(UsageError) as exc_sup:
            handlers_everyday._porcelain_cancel(args_sup, ctx)
    assert exc_sup.value.code == "invalid_supersede_scope"

    # --no-input ' @queued ' must trigger bulk confirmation and refuse without --yes.
    args_bulk = SimpleNamespace(
        targets=[" @queued "],
        group=None,
        all=False,
        supersede_attempt=None,
    )
    frozen = (
        SimpleNamespace(
            task_id=TaskId("a" * 12),
            phase="queued",
            attempt_id=None,
            fencing_token=None,
        ),
    )
    with (
        patch.object(handlers_everyday, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_everyday, "local_machine_name", return_value="alpha"),
        patch.object(handlers_everyday, "make_query_facade", return_value=SimpleNamespace()),
        patch.object(handlers_everyday, "collect_frozen_targets", return_value=frozen),
    ):
        with pytest.raises(UsageError) as exc_bulk:
            handlers_everyday._porcelain_cancel(args_bulk, ctx)
    assert exc_bulk.value.code == "confirmation_required"

    # retry --supersede-attempt ' @failed ' must also be rejected as invalid_supersede_scope.
    args_retry_sup = SimpleNamespace(
        targets=[" @failed "],
        group=None,
        supersede_attempt="att_000000000001",
    )
    with (
        patch.object(handlers_everyday, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_everyday, "local_machine_name", return_value="alpha"),
    ):
        with pytest.raises(UsageError) as exc_retry_sup:
            handlers_everyday._porcelain_retry(args_retry_sup, ctx)
    assert exc_retry_sup.value.code == "invalid_supersede_scope"


# ---------------------------------------------------------------------------
# T3-P1-05: execute_up refuses unapproved init / changed root or project_id
# ---------------------------------------------------------------------------


def test_t3_p1_05_execute_up_aborts_on_unapproved_init_or_replan_drift(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj_root = tmp_path / "proj"
    shared_root = proj_root / ".qexp"
    pid1 = ProjectId("prj_0000000000000001")
    pid2 = ProjectId("prj_0000000000000002")

    def _plan(*, init_project: bool, sroot: Path = shared_root, pid: ProjectId | None = pid1) -> UpPlan:
        return UpPlan(
            project=ProjectResolution(
                project_root=sroot.parent,
                shared_root=sroot,
                project_id=pid,
                source="explicit",
                machine_name=MachineName("alpha"),
            ),
            runtime_root=str(rt),
            init_project=init_project,
            register_project=True,
            enable_project=False,
            start_agent=True,
            steps=("init_project", "register_project", "start_agent")
            if init_project
            else ("register_project", "start_agent"),
            warnings=(),
        )

    # Replan sees uninitialized project when allow_init=False -> fail closed without calling init_project.
    with (
        patch.object(setup_lifecycle, "plan_up", return_value=_plan(init_project=True, pid=None)),
        patch.object(setup_lifecycle, "init_project") as mock_init,
    ):
        with pytest.raises(OperationalError) as exc_init:
            setup_lifecycle.execute_up(
                rt,
                proj_root,
                allow_init=False,
                expected_shared_root=shared_root,
                expected_project_id=None,
                allow_volatile_for_test=True,
            )
    assert exc_init.value.code == "project_not_initialized"
    mock_init.assert_not_called()

    # Replan sees different canonical shared_root -> abort.
    other_shared = tmp_path / "other" / ".qexp"
    with patch.object(setup_lifecycle, "plan_up", return_value=_plan(init_project=False, sroot=other_shared)):
        with pytest.raises(OperationalError) as exc_root:
            setup_lifecycle.execute_up(
                rt,
                proj_root,
                allow_init=False,
                expected_shared_root=shared_root,
                expected_project_id=pid1,
                allow_volatile_for_test=True,
            )
    assert exc_root.value.code == "up_plan_changed"

    # Replan sees different project_id -> abort.
    with patch.object(setup_lifecycle, "plan_up", return_value=_plan(init_project=False, sroot=shared_root, pid=pid2)):
        with pytest.raises(OperationalError) as exc_pid:
            setup_lifecycle.execute_up(
                rt,
                proj_root,
                allow_init=False,
                expected_shared_root=shared_root,
                expected_project_id=pid1,
                allow_volatile_for_test=True,
            )
    assert exc_pid.value.code == "up_plan_changed"

    # Approved up --init preview where project did not exist (expected_project_id=None) must fail closed
    # if replanning discovers an already-initialized Project.
    with (
        patch.object(setup_lifecycle, "plan_up", return_value=_plan(init_project=False, sroot=shared_root, pid=pid1)),
        patch.object(setup_lifecycle, "register_project_detailed") as mock_reg,
    ):
        with pytest.raises(OperationalError) as exc_appeared:
            setup_lifecycle.execute_up(
                rt,
                proj_root,
                allow_init=True,
                expected_shared_root=shared_root,
                expected_project_id=None,
                allow_volatile_for_test=True,
            )
    assert exc_appeared.value.code == "up_plan_changed"
    mock_reg.assert_not_called()


# ---------------------------------------------------------------------------
# T4-P1-01: missing projects-registry.json with non-empty inventory fails closed
# ---------------------------------------------------------------------------


def test_t4_p1_01_missing_registry_with_inventory_entries_blocks_pool_replay(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj_root = tmp_path / "proj"
    setup_lifecycle.init_agent_runtime(rt, machine_name="alpha", allow_volatile_for_test=True)
    setup_lifecycle.init_project(proj_root, machine_name="alpha")
    setup_lifecycle.register_project(rt, proj_root, allow_volatile_for_test=True)
    # Disable in registry; simulate stale inventory mirror still saying enabled=True, then lose registry.json.
    setup_lifecycle.disable_project(rt, proj_root, allow_volatile_for_test=True)
    paths = MachinePaths(rt, allow_volatile_for_test=True)
    inv_path = paths.root / "projects-inventory.json"
    inv = json.loads(inv_path.read_text(encoding="utf-8"))
    inv["entries"][0]["enabled"] = True
    inv_path.write_text(json.dumps(inv), encoding="utf-8")
    paths.projects_registry_file.unlink()

    registry = ProjectRegistry(paths)
    with pytest.raises(RegistryError) as exc_rec:
        registry.reconcile_inventory_from_registry()
    assert exc_rec.value.code == "binding_registry_lost"

    with pytest.raises(RegistryError) as exc_rm:
        registry.remove_inventory_entry(inv["entries"][0]["project_id"])
    assert exc_rm.value.code == "binding_registry_lost"

    with pytest.raises(OperationalError) as exc_pool:
        setup_lifecycle.register_projects_from_pool(rt, allow_volatile_for_test=True)
    assert exc_pool.value.code == "binding_registry_lost"
    assert exc_pool.value.remediation


def test_t4_p1_01_fresh_runtime_with_empty_inventory_is_not_registry_loss(tmp_path: Path) -> None:
    rt = tmp_path / "fresh_rt"
    setup_lifecycle.init_agent_runtime(rt, machine_name="alpha", allow_volatile_for_test=True)
    paths = MachinePaths(rt, allow_volatile_for_test=True)
    assert not paths.projects_registry_file.exists()
    res = ProjectRegistry(paths).reconcile_inventory_from_registry()
    assert res == {"repaired": [], "inventory_revision": 0}
