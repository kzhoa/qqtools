"""Focused unit regression tests for Round-3 Audit Fix Track R3-C4."""

from __future__ import annotations

import argparse
import io
import json
import shlex
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from qqtools.plugins.qexp.app.cli import dispatch, handlers_everyday, handlers_mgmt_admin
from qqtools.plugins.qexp.app.cli.parser import build_parser, preprocess_argv
from qqtools.plugins.qexp.app.commands import (
    admin_ops,
    context,
    group_ops,
    setup_lifecycle,
    submission,
    task_ops,
    wait_logs,
)
from qqtools.plugins.qexp.app.commands.models import (
    BatchMutationItem,
    BatchMutationResult,
    FrozenTaskTarget,
    OperationalError,
    ProjectResolution,
    UsageError,
)
from qqtools.plugins.qexp.app.progress.policy import reset_progress_policy, set_progress_policy, show_progress_policy
from qqtools.plugins.qexp.app.queries.models import CoverageEnvelope, CoverageState
from qqtools.plugins.qexp.entry import cli as entry_cli
from qqtools.plugins.qexp.kernel import (
    AttemptId,
    BootId,
    FencingToken,
    Incarnation,
    InstanceId,
    MachineName,
    OperationId,
    PrincipalKind,
    ProjectId,
    ReasonRef,
    Revision,
    RuntimeId,
    TaskId,
    VerifiedActor,
)
from qqtools.plugins.qexp.machine import ActiveRecoveryFence, ProjectBinding, RegistrySnapshot
from qqtools.plugins.qexp.project import ProjectLayout
from qqtools.plugins.qexp.storage import DurableStore, StrictJsonCodec


def _make_ctx(
    tmp_path: Path,
    *,
    runtime_root: Path | None = None,
    project_arg: str | None = None,
    output_format: str = "human",
    yes: bool = False,
    no_input: bool = True,
    stdin_text: str = "",
) -> dispatch.CliRuntimeContext:
    return dispatch.CliRuntimeContext(
        runtime_root=runtime_root,
        expected_machine=None,
        project_arg=project_arg,
        output_format=output_format,  # type: ignore[arg-type]
        details=False,
        quiet=False,
        yes=yes,
        no_input=no_input,
        color=False,
        unicode=False,
        terminal_width=100,
        is_tty=False,
        stdin=io.StringIO(stdin_text),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        cwd=tmp_path,
        env={"HOME": str(tmp_path / "home")},
    )


def _make_proj(tmp_path: Path, machine: str = "host-a") -> ProjectResolution:
    root = tmp_path / "proj"
    shared = root / ".qexp"
    return ProjectResolution(
        project_root=root,
        shared_root=shared,
        project_id=ProjectId("p12345678901"),
        source="cli",
        machine_name=MachineName(machine),
    )


def _make_frozen(task_id: str = "0123456789ab", phase: str = "running", aid: str | None = None) -> FrozenTaskTarget:
    tid = TaskId(task_id)
    attempt = None if aid is None else AttemptId.parse(aid)
    return FrozenTaskTarget(
        task_id=tid,
        expected_task_rev=Revision(2),
        phase=phase,
        attempt_id=attempt,
        fencing_token=FencingToken(1) if attempt is not None else None,
        group_name=None,
    )


# ---------------------------------------------------------------------------
# A3-1: Clustered short options containing -p
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["-p", "/A", "cancel", "-yp/B", "--all"],
        ["-yp/A", "run", "echo", "--json"],
        ["-p", "/A", "run", "-qp/B", "echo", "--json"],
        ["ps", "-wp/B"],
        ["-p", "/A", "logs", "-fp/B", "0123456789ab"],
    ],
)
def test_a3_1_clustered_short_p_rejected(argv: list[str]) -> None:
    with pytest.raises(ValueError, match="Clustered short option containing -p"):
        preprocess_argv(argv)


def test_a3_1_non_clustered_value_options_and_payload_allowed() -> None:
    assert preprocess_argv(["run", "-fapp.yaml", "echo", "-yp/B"]) == [
        "run",
        "-fapp.yaml",
        "--",
        "echo",
        "-yp/B",
    ]


def test_a3_1_entry_cli_rejects_clustered_short_p(tmp_path: Path) -> None:
    out, err = io.StringIO(), io.StringIO()
    code = entry_cli.main(
        ["-p", "/A", "cancel", "-yp/B", "--all"],
        stdout=out,
        stderr=err,
        cwd=tmp_path,
        env={"HOME": str(tmp_path)},
    )
    assert code == 2
    assert "Clustered short option containing -p" in err.getvalue()


# ---------------------------------------------------------------------------
# A3-2 & A3-14: Blank/whitespace -p and positional paths
# ---------------------------------------------------------------------------


def test_a3_14_status_check_blank_project_rejected(tmp_path: Path) -> None:
    out, err = io.StringIO(), io.StringIO()
    code = dispatch.dispatch_cli(
        ["status", "--check", "-p", "   ", "--json"],
        stdout=out,
        stderr=err,
        cwd=tmp_path,
        env={"HOME": str(tmp_path)},
    )
    assert code == 2
    payload = json.loads(out.getvalue())
    assert payload["error"]["code"] == "invalid_project_arg"


def test_a3_2_project_init_register_drain_reject_blank_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path, runtime_root=tmp_path / "rt")
    with pytest.raises(UsageError) as exc_init:
        handlers_mgmt_admin._project_init(argparse.Namespace(path=""), ctx)
    assert exc_init.value.code == "invalid_project_arg"

    reg_called = False

    def _fail_reg(*_args, **_kwargs):
        nonlocal reg_called
        reg_called = True
        raise AssertionError("register_project_detailed should not be called")

    monkeypatch.setattr(handlers_mgmt_admin, "register_project_detailed", _fail_reg)
    with pytest.raises(UsageError) as exc_reg:
        handlers_mgmt_admin._project_register(
            argparse.Namespace(paths=[str(tmp_path / "ok"), "  "], adopt_existing=False, from_pool=False),
            ctx,
        )
    assert exc_reg.value.code == "invalid_project_arg"
    assert not reg_called

    with pytest.raises(UsageError) as exc_drain:
        handlers_mgmt_admin._project_drain(
            argparse.Namespace(path="", wait=False, timeout=None),
            ctx,
        )
    assert exc_drain.value.code == "invalid_project_arg"


# ---------------------------------------------------------------------------
# A3-3 & A3-18: Selector kind preservation and admin binding conflict check
# ---------------------------------------------------------------------------


def test_a3_3_selector_kind_conflict_rejected() -> None:
    with pytest.raises(UsageError) as exc:
        dispatch.select_project_or_path("foo", "./foo")
    assert exc.value.code == "conflicting_project_selector"

    with pytest.raises(ValueError, match="conflicting values for --project"):
        preprocess_argv(["up", "-p", "foo", "-p", "./foo"])

    with pytest.raises(UsageError) as exc_dot:
        dispatch.select_project_or_path(".foo", "./.foo")
    assert exc_dot.value.code == "conflicting_project_selector"

    assert dispatch.select_project_or_path("./foo", "./sub/../foo") == "./foo"


def test_a3_18_admin_binding_rejects_conflicting_selectors(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path, runtime_root=tmp_path / "rt")
    with pytest.raises(UsageError) as exc:
        handlers_mgmt_admin._admin_binding(argparse.Namespace(selector="/A", project="/B"), ctx)
    assert exc.value.code == "conflicting_project_selector"


# ---------------------------------------------------------------------------
# A3-4: Non-default --runtime-root in doctor optional_actions & name_mismatch
# ---------------------------------------------------------------------------


def test_a3_4_doctor_optional_actions_include_runtime_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    alt_rt = tmp_path / "alt rt"
    ctx = _make_ctx(tmp_path, runtime_root=alt_rt)
    binding = SimpleNamespace(
        project_id=ProjectId("p12345678901"),
        shared_root=str(tmp_path / "proj" / ".qexp"),
        enabled=False,
    )
    res_view = SimpleNamespace(
        by_project_gpus={},
        by_project_cpus={},
        census_complete=True,
        capacity_uncertain=False,
        backpressure_active=False,
        drain_shared_count=0,
        cleanup_count=0,
    )
    monkeypatch.setattr(handlers_everyday, "inspect_reservations", lambda *_a, **_k: res_view)
    actions = handlers_everyday._project_optional_actions(
        ctx,
        facade=MagicMock(),
        rt_root=alt_rt,
        shared_root=tmp_path / "proj" / ".qexp",
        bindings=[binding],
        roster_known=True,
    )
    assert len(actions) == 1
    assert f"--runtime-root '{alt_rt}'" in actions[0]["command"]
    assert "project remove" in actions[0]["command"]


# ---------------------------------------------------------------------------
# A3-5: Scoped O1 remote registration remediation
# ---------------------------------------------------------------------------


def test_a3_5_remote_registration_remediation_scoped_and_read_only_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    proj_root = tmp_path / "proj A"
    shared_root = proj_root / ".qexp"
    fake_store = SimpleNamespace(
        layout=SimpleNamespace(shared_root=shared_root),
        reader=SimpleNamespace(
            read_machine_registration=lambda *_a, **_k: SimpleNamespace(status="retired"),
        ),
        lookup_existing_submission=lambda *_a, **_k: None,
        validate_submission_prerequisites=lambda *_a, **_k: None,
    )
    monkeypatch.setattr(submission, "_build_wired_project_store", lambda *_a, **_k: fake_store)
    req = SimpleNamespace(
        target_group=None,
        create_group=False,
        idempotency_key=None,
        env_capture=None,
        items=(
            SimpleNamespace(
                placement=SimpleNamespace(mode=submission.PlacementMode.MACHINES, machines=(MachineName("gpu-remote"),))
            ),
        ),
    )
    actor = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=MachineName("laptop"))
    with pytest.raises(OperationalError) as exc:
        submission.submit_tasks(
            req,  # type: ignore[arg-type]
            shared_root=shared_root,
            actor=actor,
            dry_run=True,
        )
    assert exc.value.code == "unregistered_target_machine"
    first_cmd = exc.value.remediation[0].command
    assert first_cmd == f"qexp machine list -p {shlex.quote(str(proj_root))}"
    assert any(
        "gpu-remote" in step.label and "--adopt-existing" in (step.command or "") for step in exc.value.remediation
    )


# ---------------------------------------------------------------------------
# S3-1: Supersede confirmation + duplicate_execution_warning
# ---------------------------------------------------------------------------


def test_s3_1_retry_supersede_requires_confirmation_and_warns(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    proj = _make_proj(tmp_path)
    frozen = (_make_frozen(aid="0123456789ab-attempt-1"),)
    monkeypatch.setattr(handlers_everyday, "resolve_project_ctx", lambda *_a, **_k: proj)
    monkeypatch.setattr(handlers_everyday, "make_query_facade", lambda *_a, **_k: MagicMock())
    monkeypatch.setattr(handlers_everyday, "collect_frozen_targets", lambda *_a, **_k: frozen)
    monkeypatch.setattr(handlers_everyday, "_filter_frozen_by_group", lambda f, *_a, **_k: f)

    ctx_no_yes = _make_ctx(tmp_path, yes=False, no_input=True)
    args = argparse.Namespace(
        targets=["0123456789ab"],
        group=None,
        supersede_attempt="0123456789ab-attempt-1",
    )
    with pytest.raises(UsageError) as exc:
        handlers_everyday._porcelain_retry(args, ctx_no_yes)
    assert exc.value.code == "confirmation_required"
    assert "duplicate execution" in ctx_no_yes.stderr.getvalue().lower()

    fake_res = BatchMutationResult(
        operation="retry",
        items=(
            BatchMutationItem(
                TaskId("0123456789ab"),
                "applied",
                "ok",
                details={"mode": "supersede_attempt", "duplicate_execution_warning": True},
            ),
        ),
        requested_count=1,
        applied_count=1,
        skipped_count=0,
        failed_count=0,
    )
    monkeypatch.setattr(handlers_everyday, "retry_tasks", lambda *_a, **_k: fake_res)
    ctx_yes = _make_ctx(tmp_path, yes=True, output_format="json")
    out = handlers_everyday._porcelain_retry(args, ctx_yes)
    assert isinstance(out.payload, dict)
    assert out.payload["warnings"][0]["code"] == "duplicate_execution_warning"
    assert "duplicate execution" in ctx_yes.stderr.getvalue().lower()


# ---------------------------------------------------------------------------
# S3-2: Local binding check raises name_mismatch on frozen mismatch
# ---------------------------------------------------------------------------


def test_s3_2_verify_local_binding_raises_name_mismatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    proj = _make_proj(tmp_path, machine="host-a")
    canon = str(proj.shared_root)
    rt = tmp_path / "rt"
    cfg = SimpleNamespace(machine_name=MachineName("host-b"))
    mismatched_binding = SimpleNamespace(
        project_id=proj.project_id,
        shared_root=canon,
        machine_name=MachineName("host-a"),
        runtime_id=RuntimeId("a" * 64),
        binding_generation=Incarnation("gen-1"),
        enabled=True,
    )
    snap = SimpleNamespace(bindings=(mismatched_binding,))
    monkeypatch.setattr(context.MachineConfigStore, "load_readonly", lambda _self: cfg)
    monkeypatch.setattr(context, "_load_registry_snapshot", lambda *_a, **_k: snap)
    monkeypatch.setattr(context, "validate_canonical_shared_root", lambda p: str(p))
    with pytest.raises(OperationalError) as exc:
        context._verify_local_binding(proj, runtime_root=rt, env={"HOME": str(tmp_path)}, allow_volatile_for_test=True)
    assert exc.value.code == "name_mismatch"


# ---------------------------------------------------------------------------
# C3-1: Interrupted rebind confirmation never skips shared successor check
# ---------------------------------------------------------------------------


def test_s3_2_admin_repair_enforces_local_binding(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, object] = {}
    proj = _make_proj(tmp_path, machine="host-a")

    def _fake_resolve(_ctx, **kwargs):
        seen.update(kwargs)
        return proj

    monkeypatch.setattr(handlers_mgmt_admin, "resolve_project_ctx", _fake_resolve)
    monkeypatch.setattr(
        handlers_mgmt_admin,
        "audit_repair_project",
        lambda *_a, **_k: {"outcome": "completed", "complete": True, "healthy": True},
    )
    ctx = _make_ctx(tmp_path, runtime_root=tmp_path / "rt", project_arg=str(proj.project_root))
    handlers_mgmt_admin._admin_repair(
        argparse.Namespace(max_work_items=8, retry_intervention=False, strict=False),
        ctx,
    )
    assert seen["require_local_binding"] is True


def test_c3_1_rebind_confirm_reconciles_awaiting_fence_before_shortcut(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from qqtools.plugins.qexp.machine import MachineError

    pid = ProjectId("p12345678901")
    op_id = OperationId("op-rebind-1")
    gen = Incarnation("gen-new")
    prev_gen = Incarnation("gen-old")
    rt_root = tmp_path / "rt"
    rt_root.mkdir()
    op = SimpleNamespace(
        operation_id=op_id,
        project_id=pid,
        machine_name=MachineName("host-a"),
        phase="awaiting_precheck",
        precheck_outcome=SimpleNamespace(passed=True),
        successor_generation=gen,
        previous_generation=prev_gen,
        shared_proof=SimpleNamespace(shared_root=str(tmp_path / "proj" / ".qexp")),
    )
    snap_awaiting = SimpleNamespace(
        confirmed_recoveries=frozenset(),
        active_recoveries={pid: ActiveRecoveryFence(op_id, "awaiting_confirmation")},
        bindings=(),
    )
    confirm_called = False

    def _forbid_confirm(*_a, **_k):
        nonlocal confirm_called
        confirm_called = True
        raise AssertionError("confirm_enablement must not bypass shared publication")

    monkeypatch.setattr(admin_ops.MachinePaths, "resolve", lambda *_a, **_k: SimpleNamespace(root=rt_root))
    fake_reg = MagicMock()
    fake_reg.load_uncached.return_value = snap_awaiting
    monkeypatch.setattr(admin_ops, "ProjectRegistry", lambda _paths: fake_reg)
    fake_rec = MagicMock()
    fake_rec.read_operation.return_value = op
    fake_rec.confirm_enablement.side_effect = _forbid_confirm
    monkeypatch.setattr(admin_ops, "RecoveryStore", lambda *_a, **_k: fake_rec)
    monkeypatch.setattr(admin_ops, "CapacityLedger", lambda *_a, **_k: MagicMock())
    from qqtools.plugins.qexp.machine import MachineConfigStore, MachineIdentity

    monkeypatch.setattr(
        MachineConfigStore,
        "load_readonly",
        lambda _self: SimpleNamespace(machine_name=MachineName("host-a")),
    )
    monkeypatch.setattr(
        MachineIdentity,
        "load_readonly",
        lambda _self: SimpleNamespace(runtime_id=RuntimeId("d" * 64), host_id="host-1"),
    )

    with pytest.raises(OperationalError) as exc:
        admin_ops.rebind_project(
            rt_root,
            pid,
            action="confirm",
            operation_id=op_id.value,
            confirm_generation=gen.value,
            env={"HOME": str(tmp_path)},
        )
    assert exc.value.code == "project_not_registered"
    assert not confirm_called

    fake_reg.load_uncached.return_value = SimpleNamespace(
        confirmed_recoveries=frozenset(),
        active_recoveries={},
        bindings=(),
    )
    with pytest.raises(MachineError) as m_exc:
        admin_ops.rebind_project(
            rt_root,
            pid,
            action="confirm",
            operation_id=op_id.value,
            confirm_generation=gen.value,
            env={"HOME": str(tmp_path)},
        )
    assert m_exc.value.code == "recovery_phase_mismatch"
    assert not confirm_called


# ---------------------------------------------------------------------------
# C3-2: register_project_detailed rejects active recovery before shared write
# ---------------------------------------------------------------------------


def test_c3_2_register_project_rejects_active_recovery(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj"
    init_res = setup_lifecycle.init_project(proj_dir, machine_name="host-a")
    pid = init_res.project_id
    rt_root = tmp_path / "rt"
    rt_root.mkdir()
    snap = SimpleNamespace(
        bindings=(),
        active_recoveries={pid: ActiveRecoveryFence(OperationId("op-1"), "awaiting_precheck")},
    )
    fake_reg = MagicMock()
    fake_reg.load_uncached.return_value = snap
    monkeypatch.setattr(setup_lifecycle, "ProjectRegistry", lambda _paths: fake_reg)
    monkeypatch.setattr(
        setup_lifecycle, "MachinePaths", MagicMock(resolve=lambda *_a, **_k: SimpleNamespace(root=rt_root))
    )
    monkeypatch.setattr(
        setup_lifecycle.MachineConfigStore,
        "load_readonly",
        lambda _self: SimpleNamespace(machine_name=MachineName("host-a")),
    )
    monkeypatch.setattr(
        setup_lifecycle.MachineIdentity,
        "load_readonly",
        lambda _self: SimpleNamespace(runtime_id=RuntimeId("b" * 64), host_id="host-id-1"),
    )
    pstore_mock = MagicMock()
    monkeypatch.setattr(setup_lifecycle, "ProjectStore", pstore_mock)

    with pytest.raises(OperationalError) as exc:
        setup_lifecycle.register_project_detailed(rt_root, proj_dir, allow_supersede=True, env={"HOME": str(tmp_path)})
    assert exc.value.code == "recovery_active"
    pstore_mock.assert_not_called()


def test_c3_2_register_project_mutation_fence_aborts_on_concurrent_recovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    proj_dir = tmp_path / "proj"
    init_res = setup_lifecycle.init_project(proj_dir, machine_name="host-a")
    pid = init_res.project_id
    rt_root = tmp_path / "rt"
    rt_root.mkdir()
    clean_snap = SimpleNamespace(bindings=(), active_recoveries={})
    fenced_snap = SimpleNamespace(
        bindings=(),
        active_recoveries={pid: ActiveRecoveryFence(OperationId("op-race-1"), "prepared")},
    )
    fake_reg = MagicMock()
    # Clean on initial pre-check, fenced when MutationFence.before_write fires right before shared write.
    fake_reg.load_uncached.side_effect = [clean_snap, fenced_snap]
    fake_reg.reconcile_inventory_from_registry.return_value = None
    fake_reg.load_inventory.return_value = {"entries": [], "revision": 0}
    fake_reg._validate_inventory_membership.return_value = None
    monkeypatch.setattr(setup_lifecycle, "ProjectRegistry", lambda _paths: fake_reg)
    monkeypatch.setattr(
        setup_lifecycle, "MachinePaths", MagicMock(resolve=lambda *_a, **_k: SimpleNamespace(root=rt_root))
    )
    monkeypatch.setattr(
        setup_lifecycle.MachineConfigStore,
        "load_readonly",
        lambda _self: SimpleNamespace(machine_name=MachineName("host-a")),
    )
    from qqtools.plugins.qexp.kernel import HostId

    monkeypatch.setattr(
        setup_lifecycle.MachineIdentity,
        "load_readonly",
        lambda _self: SimpleNamespace(runtime_id=RuntimeId("b" * 64), host_id=HostId("host-id-1")),
    )

    def _fake_register_machine(_req, *, actor, fence=None):
        assert fence is not None
        fence.before_write(Path(init_res.shared_root))
        raise AssertionError("register_machine must not commit past active recovery fence")

    fake_pstore = SimpleNamespace(
        reader=SimpleNamespace(
            read_machine_registration=lambda *_a, **_k: None,
            read_lease_policy=lambda: SimpleNamespace(ttl_seconds=60.0),
            list_eligible_machine_names=lambda **_k: [],
        ),
        register_machine=_fake_register_machine,
    )
    monkeypatch.setattr(setup_lifecycle, "ProjectStore", lambda *_a, **_k: fake_pstore)

    with pytest.raises(OperationalError) as exc:
        setup_lifecycle.register_project_detailed(rt_root, proj_dir, allow_supersede=True, env={"HOME": str(tmp_path)})
    assert exc.value.code == "recovery_active"


# ---------------------------------------------------------------------------
# A3-6 & A3-7: KeyboardInterrupt -> commit_unknown (exit 130) + --project
# ---------------------------------------------------------------------------


def test_a3_6_a3_7_commit_unknown_includes_project_and_exit_130(tmp_path: Path) -> None:
    proj = _make_proj(tmp_path)
    prepared = SimpleNamespace(
        operation_id=OperationId("op-sub-1"),
        idempotency_key="idem-123",
        prepared_rev=Revision(1),
        manifest=SimpleNamespace(state="PREPARED"),
    )
    with pytest.raises(OperationalError) as exc:
        submission._raise_commit_unknown(
            prepared,  # type: ignore[arg-type]
            message="interrupted",
            project=proj,
            cause=KeyboardInterrupt(),
        )
    assert exc.value.code == "commit_unknown"
    assert dispatch._effective_error_exit_code(exc.value) == 130
    assert f"--project {shlex.quote(str(proj.project_root))}" in (exc.value.remediation[0].command or "")


def test_a3_6_post_commit_keyboard_interrupt_preserves_receipt_and_exit_130(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    proj = _make_proj(tmp_path)
    prepared = SimpleNamespace(
        operation_id=OperationId("op-sub-2"),
        idempotency_key="idem-post-1",
        prepared_rev=Revision(1),
        reused_existing=False,
        manifest=SimpleNamespace(state="PREPARED"),
    )
    sub_result = SimpleNamespace(
        operation_id=OperationId("op-sub-2"),
        task_ids=(TaskId("0123456789ab"),),
        group_name=None,
        replayed=False,
    )
    fake_store = SimpleNamespace(
        layout=SimpleNamespace(shared_root=proj.shared_root),
        reader=SimpleNamespace(
            read_machine_registration=lambda *_a, **_k: SimpleNamespace(status="eligible"),
        ),
        lookup_existing_submission=lambda *_a, **_k: None,
        validate_submission_prerequisites=lambda *_a, **_k: None,
        prepare_submission=lambda *_a, **_k: prepared,
        continue_submission=lambda *_a, **_k: sub_result,
    )
    monkeypatch.setattr(submission, "_build_wired_project_store", lambda *_a, **_k: fake_store)
    monkeypatch.setattr(submission, "_disclose_prepared", lambda *_a, **_k: None)
    monkeypatch.setattr(
        submission,
        "save_last_pointer",
        lambda *_a, **_k: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    monkeypatch.setattr(submission, "_load_frozen_plan_items", lambda *_a, **_k: ())
    req = SimpleNamespace(
        target_group=None,
        create_group=False,
        idempotency_key="idem-post-1",
        env_capture=None,
        items=(),
    )
    actor = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=MachineName("host-a"))
    res = submission.submit_tasks(
        req,  # type: ignore[arg-type]
        shared_root=proj.shared_root,
        actor=actor,
        runtime_root=tmp_path / "rt",
        project=proj,
        activate=False,
        disclosure_stream=io.StringIO(),
    )
    assert res.outcome == "committed"
    assert res.task_ids == ("0123456789ab",)
    assert res.error is not None and res.error["code"] == "interrupted"

    # Also verify project=None interrupt during _resolve_project_id AND CLI exit code 130 via _porcelain_run
    monkeypatch.setattr(
        submission,
        "_resolve_project_id",
        lambda *_a, **_k: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    res_no_proj = submission.submit_tasks(
        req,  # type: ignore[arg-type]
        shared_root=proj.shared_root,
        actor=actor,
        runtime_root=tmp_path / "rt",
        project=None,
        activate=False,
        disclosure_stream=io.StringIO(),
    )
    assert res_no_proj.outcome == "committed"
    assert res_no_proj.task_ids == ("0123456789ab",)
    assert res_no_proj.error is not None and res_no_proj.error["code"] == "interrupted"

    monkeypatch.setattr(handlers_everyday, "resolve_project_ctx", lambda *_a, **_k: proj)
    monkeypatch.setattr(handlers_everyday, "_validate_submission_cli_options", lambda *_a, **_k: None)
    monkeypatch.setattr(handlers_everyday, "_local_runtime_id", lambda _ctx: RuntimeId("c" * 64))
    monkeypatch.setattr(handlers_everyday, "_emit_implicit_project_stderr", lambda *_a, **_k: None)
    monkeypatch.setattr(handlers_everyday, "submit_tasks", lambda *_a, **_k: res_no_proj)
    cli_out = handlers_everyday._porcelain_run(
        argparse.Namespace(
            manifest_file=None,
            group=None,
            gpus=None,
            cpus=None,
            cpu=False,
            cwd=None,
            name=None,
            depends_on=None,
            live_progress_override=None,
            env_assignments=None,
            inherit_env="auto",
            idempotency_key="idem-post-1",
            front=False,
            only=None,
            deps="fail",
            placement_workers=None,
            workers=None,
            dry_run=False,
            no_activate=True,
            argv=["echo", "hi"],
        ),
        _make_ctx(tmp_path, runtime_root=tmp_path / "rt", output_format="json"),
    )
    assert cli_out.exit_code == 130
    assert cli_out.payload.outcome == "committed"
    assert cli_out.payload.task_ids == ("0123456789ab",)


# ---------------------------------------------------------------------------
# A3-8: --external-vram-threshold-mib > 0 & atomic combined agent config set
# ---------------------------------------------------------------------------


def test_a3_8_threshold_rejects_zero_and_combined_update_is_single_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["agent", "config", "set", "--external-vram-threshold-mib", "0"])
    assert exc.value.code == 2

    rename_called = False
    config_calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        handlers_mgmt_admin,
        "set_agent_name",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should not call set_agent_name separately")),
    )

    def _fake_set_cfg(_rt, **kwargs):
        config_calls.append(kwargs)
        return SimpleNamespace(to_dict=lambda: {"ok": True})

    monkeypatch.setattr(handlers_mgmt_admin, "set_agent_config", _fake_set_cfg)
    ctx = _make_ctx(tmp_path, runtime_root=tmp_path / "rt")
    args = argparse.Namespace(
        name="new-host",
        agent_mode="on_demand",
        external_vram_policy=None,
        external_vram_threshold_mib=512,
        log_max_size=None,
    )
    handlers_mgmt_admin._agent_config_set(args, ctx)
    assert not rename_called
    assert len(config_calls) == 1
    assert config_calls[0]["machine_name"] == "new-host"
    assert config_calls[0]["external_vram_threshold_mib"] == 512


# ---------------------------------------------------------------------------
# A3-9: Manifest group.workers vs CLI --workers reconciliation
# ---------------------------------------------------------------------------


def test_a3_9_manifest_and_cli_workers_reconciliation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    proj = _make_proj(tmp_path)
    monkeypatch.setattr(handlers_everyday, "resolve_project_ctx", lambda *_a, **_k: proj)
    monkeypatch.setattr(handlers_everyday, "_validate_submission_cli_options", lambda *_a, **_k: None)
    monkeypatch.setattr(handlers_everyday, "_local_runtime_id", lambda _ctx: RuntimeId("c" * 64))
    monkeypatch.setattr(handlers_everyday, "_emit_implicit_project_stderr", lambda *_a, **_k: None)

    from qqtools.plugins.qexp.kernel import GroupName

    fake_req = SimpleNamespace(
        target_group=GroupName("grp1"),
        worker_delta={"g2": {"scheduling_role": "borrow", "gpu_limit_gpus": 2}},
        expected_active_workers=None,
        items=(),
        raw_placement_intents=(),
    )
    monkeypatch.setattr(
        handlers_everyday,
        "parse_manifest_file",
        lambda *_a, **_k: SimpleNamespace(request=fake_req),
    )

    def _base_args(workers: str) -> argparse.Namespace:
        return argparse.Namespace(
            manifest_file="m.yaml",
            group="grp1",
            gpus=None,
            cpus=None,
            cpu=False,
            cwd=None,
            live_progress_override=None,
            env_assignments=None,
            inherit_env="auto",
            idempotency_key=None,
            front=False,
            only=None,
            deps="fail",
            placement_workers=None,
            workers=workers,
            dry_run=True,
            activate=False,
            activation_timeout=None,
            argv=[],
        )

    ctx = _make_ctx(tmp_path, runtime_root=tmp_path / "rt")
    with pytest.raises(UsageError) as exc:
        handlers_everyday._porcelain_run(_base_args("g1"), ctx)
    assert exc.value.code == "worker_set_mismatch"


# ---------------------------------------------------------------------------
# A3-10: Finite logs fail on task_unreadable / unverified coverage
# ---------------------------------------------------------------------------


def test_a3_10_read_task_log_tail_lines_fails_on_unverified_coverage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    unverified_meta = SimpleNamespace(
        attempt_id="0123456789ab-attempt-1",
        coverage=CoverageEnvelope(
            state=CoverageState.UNVERIFIED,
            verdict=wait_logs.kernel.ProofVerdict.UNVERIFIED,
            reason=ReasonRef("observation", "coverage_unverified"),
        ),
        reason=ReasonRef("observation", "coverage_unverified"),
    )
    monkeypatch.setattr(wait_logs, "read_task_log_range", lambda *_a, **_k: unverified_meta)
    with pytest.raises(OperationalError) as exc:
        wait_logs.read_task_log_tail_lines(
            "0123456789ab",
            10,
            shared_root=tmp_path / ".qexp",
            attempt_id="0123456789ab-attempt-1",
            facade=MagicMock(),
        )
    assert exc.value.code == "coverage_unverified"


# ---------------------------------------------------------------------------
# A3-11: Multi-target placement returns single flat BatchMutationResult
# ---------------------------------------------------------------------------


def test_a3_11_multi_target_placement_returns_single_batch_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    proj = _make_proj(tmp_path)
    frozen = (_make_frozen("0123456789ab"), _make_frozen("0123456789ac"))
    monkeypatch.setattr(handlers_mgmt_admin, "resolve_project_ctx", lambda *_a, **_k: proj)
    monkeypatch.setattr(handlers_mgmt_admin, "_freeze_write", lambda *_a, **_k: frozen)

    def _fake_set(_root, item, *_a, **_k):
        if item.task_id.value == "0123456789ab":
            return BatchMutationResult(
                "placement_set",
                (BatchMutationItem(item.task_id, "applied", "ok"),),
                1,
                1,
                0,
                0,
            )
        return BatchMutationResult(
            "placement_set",
            (BatchMutationItem(item.task_id, "failed", "obs", ReasonRef("observation", "coverage_unverified")),),
            1,
            0,
            0,
            1,
        )

    monkeypatch.setattr(handlers_mgmt_admin, "set_task_placement", _fake_set)
    ctx = _make_ctx(tmp_path, runtime_root=tmp_path / "rt")
    args = argparse.Namespace(
        targets=["0123456789ab", "0123456789ac"],
        group_pool=True,
        placement_workers=None,
        dry_run=False,
    )
    out = handlers_mgmt_admin._task_placement_set(args, ctx)
    assert isinstance(out.payload, BatchMutationResult)
    assert out.payload.requested_count == 2
    assert out.payload.applied_count == 1
    assert out.payload.failed_count == 1
    assert out.exit_code == 6


# ---------------------------------------------------------------------------
# A3-12: Initial cancel observation failure emits exit 6 + items: []
# ---------------------------------------------------------------------------


def test_a3_12_cancel_initial_observation_failure_emits_empty_items(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    proj = _make_proj(tmp_path)
    monkeypatch.setattr(handlers_everyday, "resolve_project_ctx", lambda *_a, **_k: proj)
    monkeypatch.setattr(handlers_everyday, "make_query_facade", lambda *_a, **_k: MagicMock())
    from qqtools.plugins.qexp.storage import StorageError

    for err in (OperationalError("unverified", code="coverage_unverified"), StorageError("io_error", "io")):
        monkeypatch.setattr(
            handlers_everyday,
            "collect_frozen_targets",
            lambda *_a, _e=err, **_k: (_ for _ in ()).throw(_e),
        )
        ctx = _make_ctx(tmp_path, output_format="json", yes=True)
        args = argparse.Namespace(targets=["@queued"], group=None, all=False, supersede_attempt=None)
        with pytest.raises(OperationalError) as exc:
            handlers_everyday._porcelain_cancel(args, ctx)
        code = dispatch._emit_error(exc.value, ctx)
        assert code == 6
        parsed = json.loads(ctx.stdout.getvalue())
        assert parsed["items"] == []
        assert parsed["error"]["exit_code"] == 6


# ---------------------------------------------------------------------------
# A3-13: group cancel exposes completion_state and obligation_id
# ---------------------------------------------------------------------------


def test_a3_13_group_cancel_exposes_completion_state_and_obligation_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    proj = _make_proj(tmp_path)
    monkeypatch.setattr(handlers_mgmt_admin, "resolve_project_ctx", lambda *_a, **_k: proj)
    monkeypatch.setattr(
        handlers_mgmt_admin,
        "cancel_group_with_outcome",
        lambda *_a, **_k: (
            BatchMutationResult("group_cancel", (), 3, 1, 0, 0, summary="partial"),
            "progressed",
            "obl-gc-1",
        ),
    )
    ctx = _make_ctx(tmp_path, runtime_root=tmp_path / "rt", output_format="json")
    out = handlers_mgmt_admin._group_cancel(argparse.Namespace(name="grp", all=False), ctx)
    assert out.exit_code == 2
    assert out.payload["completion_state"] == "progressed"
    assert out.payload["obligation_id"] == "obl-gc-1"


# ---------------------------------------------------------------------------
# S3-11: reset_progress_policy removes override file
# ---------------------------------------------------------------------------


def test_s3_11_reset_progress_policy_agrees_with_show(tmp_path: Path) -> None:
    layout = ProjectLayout(tmp_path / ".qexp")
    layout.locks_dir.mkdir(parents=True, exist_ok=True)
    layout.schema_lock_file.touch()
    store = DurableStore(codec=StrictJsonCodec())
    set_progress_policy(layout, store=store, sample_interval_seconds=12.0)
    assert show_progress_policy(layout, store=store).source == "configured"
    reset_view = reset_progress_policy(layout, store=store)
    assert reset_view.source == "default"
    assert show_progress_policy(layout, store=store).source == "default"
    assert layout.progress_policy_file.exists()


# ---------------------------------------------------------------------------
# S3-15: admin repair --retry-intervention help wording
# ---------------------------------------------------------------------------


def test_s3_15_admin_repair_retry_intervention_help() -> None:
    parser = build_parser()
    buf = io.StringIO()
    with pytest.raises(SystemExit):
        old_stdout = __import__("sys").stdout
        __import__("sys").stdout = buf
        try:
            parser.parse_args(["admin", "repair", "--help"])
        finally:
            __import__("sys").stdout = old_stdout
    normalized_help = " ".join(buf.getvalue().split())
    assert "Retry eligible intervention obligations using their saved progress, excluding worker removal." in (
        normalized_help
    )


# ---------------------------------------------------------------------------
# A3-15 wiring: _porcelain_why passes failure_log_tail_lines
# ---------------------------------------------------------------------------


def test_a3_15_porcelain_why_forwards_tail_lines(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    proj = _make_proj(tmp_path)
    captured: dict[str, object] = {}
    monkeypatch.setattr(handlers_everyday, "resolve_project_ctx", lambda *_a, **_k: proj)
    monkeypatch.setattr(handlers_everyday, "make_query_facade", lambda *_a, **_k: MagicMock())
    monkeypatch.setattr(handlers_everyday, "_resolve_read_target", lambda *_a, **_k: TaskId("0123456789ab"))

    def _fake_why(*_a, **kwargs):
        captured.update(kwargs)
        return {"task_id": "0123456789ab"}

    monkeypatch.setattr(handlers_everyday, "build_task_why", _fake_why)
    ctx = _make_ctx(tmp_path)
    handlers_everyday._porcelain_why(argparse.Namespace(target="0123456789ab", tail=3), ctx)
    assert captured["failure_log_tail_lines"] == 3
