"""Focused unit tests for Round-2 audit Track R2-C5 (CLI parsing, dispatch, handlers, commands)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from qqtools.plugins.qexp.app.cli import dispatch, handlers_everyday, handlers_mgmt_admin
from qqtools.plugins.qexp.app.cli.parser import build_parser
from qqtools.plugins.qexp.app.commands import admin_ops, setup_lifecycle, submission
from qqtools.plugins.qexp.app.commands.models import (
    OperationalError,
    ProjectResolution,
    SubmissionCommandResult,
    UsageError,
)
from qqtools.plugins.qexp.entry import cli as entry_cli
from qqtools.plugins.qexp.kernel import (
    ConflictError,
    Digest,
    HostId,
    Incarnation,
    MachineName,
    OperationId,
    ProjectId,
    Revision,
    RuntimeId,
    TaskId,
)
from qqtools.plugins.qexp.machine import ActiveRecoveryFence, BusyLockYield, ProjectBinding, RegistrySnapshot


def _make_ctx(
    tmp_path: Path,
    *,
    project_arg: str | None = None,
    output_format: str = "human",
    runtime_root: Path | None = None,
    submission_mode: str | None = None,
) -> dispatch.CliRuntimeContext:
    return dispatch.CliRuntimeContext(
        runtime_root=runtime_root or (tmp_path / "rt"),
        expected_machine=None,
        project_arg=project_arg,
        output_format=output_format,  # type: ignore[arg-type]
        details=False,
        quiet=False,
        yes=True,
        no_input=True,
        color=False,
        unicode=False,
        terminal_width=120,
        is_tty=False,
        stdin=io.StringIO(),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        cwd=tmp_path,
        env={},
        submission_mode=submission_mode,  # type: ignore[arg-type]
    )


_PID = "0123456789abcdef0123456789abcdef"
_TID = "0123456789ab"
_RID_1 = "1" * 64
_RID_2 = "2" * 64


def _sample_binding(
    tmp_path: Path,
    *,
    machine_name: str = "m1",
    enabled: bool = True,
    runtime_id: str = _RID_1,
    gen: str = "gen-1",
) -> ProjectBinding:
    return ProjectBinding(
        project_id=ProjectId(_PID),
        shared_root=str(tmp_path / "proj" / ".qexp"),
        machine_name=MachineName(machine_name),
        enabled=enabled,
        binding_generation=Incarnation(gen),
        runtime_id=RuntimeId(runtime_id),
        runtime_root=str(tmp_path / "rt"),
    )


# ---------------------------------------------------------------------------
# A2-1: Empty or conflicting Project selectors
# ---------------------------------------------------------------------------


def test_a2_1_notify_scope_rejects_blank_project(tmp_path: Path) -> None:
    args = SimpleNamespace(scope=None)
    ctx = _make_ctx(tmp_path, project_arg="   ")
    with pytest.raises(UsageError) as exc_info:
        handlers_everyday._notify_scope(args, ctx)
    assert exc_info.value.code == "invalid_project_arg"


def test_a2_1_notify_scope_empty_string_never_falls_back_to_global(tmp_path: Path) -> None:
    args = SimpleNamespace(scope=None)
    ctx = _make_ctx(tmp_path, project_arg="")
    with pytest.raises(UsageError) as exc_info:
        handlers_everyday._notify_scope(args, ctx)
    assert exc_info.value.code == "invalid_project_arg"


@pytest.mark.parametrize(
    ("fn", "extra_ns"),
    [
        (handlers_mgmt_admin._project_disable, {}),
        (handlers_mgmt_admin._project_enable, {}),
    ],
)
def test_a2_1_project_enable_disable_reject_blank_and_conflict(
    tmp_path: Path, fn: Any, extra_ns: dict[str, Any]
) -> None:
    with pytest.raises(UsageError) as exc_blank:
        fn(SimpleNamespace(selector=None, **extra_ns), _make_ctx(tmp_path, project_arg=""))
    assert exc_blank.value.code == "invalid_project_arg"

    with pytest.raises(UsageError) as exc_conflict:
        fn(
            SimpleNamespace(selector=str(tmp_path / "b"), **extra_ns),
            _make_ctx(tmp_path, project_arg=str(tmp_path / "a")),
        )
    assert exc_conflict.value.code == "conflicting_project_selector"


def test_a2_1_up_down_rebind_reject_conflict(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path, project_arg=str(tmp_path / "a"))
    with pytest.raises(UsageError) as exc_up:
        handlers_everyday._porcelain_up(
            SimpleNamespace(adopt_existing=False, path=str(tmp_path / "b"), up_machine=None, init=False),
            ctx,
        )
    assert exc_up.value.code == "conflicting_project_selector"

    with pytest.raises(UsageError) as exc_down:
        handlers_everyday._porcelain_down(
            SimpleNamespace(path=str(tmp_path / "b"), wait=False, stop_agent=False),
            ctx,
        )
    assert exc_down.value.code == "conflicting_project_selector"

    with pytest.raises(UsageError) as exc_rebind:
        handlers_mgmt_admin._admin_rebind(
            SimpleNamespace(selector=str(tmp_path / "b")),
            ctx,
        )
    assert exc_rebind.value.code == "conflicting_project_selector"


# ---------------------------------------------------------------------------
# A2-2: Runtime-root abbreviation guard & empty root rejection
# ---------------------------------------------------------------------------


def test_a2_2_runtime_abbreviation_rejected() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--runtime-root", "/tmp/rtA", "agent", "stop", "--runtime", "/tmp/rtB"])
    assert exc.value.code == 2


def test_a2_2_empty_runtime_root_rejected_before_fallback(tmp_path: Path) -> None:
    stdout, stderr = io.StringIO(), io.StringIO()
    rc = dispatch.dispatch_cli(
        ["--runtime-root", "", "agent", "stop"],
        stdout=stdout,
        stderr=stderr,
        cwd=tmp_path,
        env={"QEXP_MACHINE_RUNTIME_ROOT": str(tmp_path / "env-rt")},
    )
    assert rc == 2
    assert "empty" in stderr.getvalue().lower()


# ---------------------------------------------------------------------------
# A2-4: admin clean --task-id + --older-than & cutoff forwarding
# ---------------------------------------------------------------------------


def test_a2_4_clean_rejects_task_id_with_older_than(tmp_path: Path) -> None:
    args = SimpleNamespace(limit=100, task_id="task-1", older_than="30d", dry_run=True, group=None)
    proj = SimpleNamespace(shared_root=tmp_path / ".qexp")
    with pytest.raises(UsageError) as exc:
        handlers_mgmt_admin._collect_clean_candidates(proj, args, _make_ctx(tmp_path))
    assert exc.value.code == "invalid_argument"


def test_a2_4_clean_project_passes_cutoff_into_prepare_request(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: list[Any] = []

    class _FakePstore:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.layout = SimpleNamespace(shared_root=tmp_path / ".qexp")
            self.reader = SimpleNamespace(read_obligation_item=lambda *_a, **_kw: None)

        def prepare_task_cleanup(self, req: Any, **_kw: Any) -> Any:
            captured.append(req)
            return SimpleNamespace(obligation_id=OperationId("ob-1"))

    monkeypatch.setattr(admin_ops, "ProjectStore", _FakePstore)
    monkeypatch.setattr(
        admin_ops, "ProjectTruthReader", lambda *_a, **_kw: SimpleNamespace(requires_class_a_multiwriter=lambda: False)
    )
    admin_ops.clean_project(
        tmp_path / ".qexp",
        task_ids=[TaskId(_TID)],
        prepare_only=True,
        older_than_cutoff_utc="2026-01-01T00:00:00Z",
    )
    assert len(captured) == 1
    assert captured[0].older_than_cutoff_utc == "2026-01-01T00:00:00Z"


# ---------------------------------------------------------------------------
# A2-5 / C2-11 / S2-2: O1 local self-submission allowed even with project set
# ---------------------------------------------------------------------------


def test_a2_5_submit_tasks_does_not_force_registered_actor_when_project_present(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured_flag: list[bool] = []

    def _fake_validate(
        store: Any, req: Any, *, actor: Any, existing_group: Any, require_registered_actor: bool
    ) -> None:
        captured_flag.append(require_registered_actor)
        raise OperationalError("stop_here", code="stop_here")

    monkeypatch.setattr(submission, "_validate_submission_targets_cmd", _fake_validate)
    monkeypatch.setattr(submission, "_build_wired_project_store", lambda *_a, **_kw: SimpleNamespace(reader=None))

    proj = ProjectResolution(
        project_root=tmp_path,
        shared_root=tmp_path / ".qexp",
        source="cli",
        project_id=ProjectId(_PID),
        machine_name=MachineName("m1"),
    )
    req = SimpleNamespace(target_group=None, create_group=False, idempotency_key=None, items=(), env_capture=None)
    with pytest.raises(OperationalError):
        submission.submit_tasks(
            req,  # type: ignore[arg-type]
            shared_root=tmp_path / ".qexp",
            actor=dispatch.VerifiedActor.for_principal(dispatch.PrincipalKind.CLI, machine_name=MachineName("m1")),
            project=proj,
            dry_run=True,
        )
    assert captured_flag == [False]


# ---------------------------------------------------------------------------
# C2-13: Definitive admission abort returned as rejected (not commit_unknown)
# ---------------------------------------------------------------------------


def test_c2_13_definitive_admission_abort_returns_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    op_id = OperationId("sub-1")
    prepared = SimpleNamespace(
        operation_id=op_id,
        idempotency_key="idem-1",
        prepared_rev=Revision(1),
        manifest=SimpleNamespace(state="PREPARED"),
        reused_existing=False,
    )

    class _FakeReader:
        def read_submission_manifest(self, _oid: Any, ensure_durable: bool = False) -> Any:
            return SimpleNamespace(state="ABORTED")

    class _FakeStore:
        reader = _FakeReader()

        def lookup_existing_submission(self, *_a: Any, **_kw: Any) -> None:
            return None

        def validate_submission_prerequisites(self, *_a: Any, **_kw: Any) -> None:
            return None

        def prepare_submission(self, *_a: Any, **_kw: Any) -> Any:
            return prepared

        def continue_submission(self, *_a: Any, **_kw: Any) -> Any:
            raise ConflictError("unregistered_target_machine", "target retired")

    monkeypatch.setattr(submission, "_build_wired_project_store", lambda *_a, **_kw: _FakeStore())
    monkeypatch.setattr(submission, "_validate_submission_targets_cmd", lambda *_a, **_kw: None)
    monkeypatch.setattr(submission, "_disclose_prepared", lambda *_a, **_kw: None)

    req = SimpleNamespace(target_group=None, create_group=False, idempotency_key="idem-1", items=(), env_capture=None)
    res = submission.submit_tasks(
        req,  # type: ignore[arg-type]
        shared_root=tmp_path / ".qexp",
        actor=dispatch.VerifiedActor.for_principal(dispatch.PrincipalKind.CLI, machine_name=MachineName("m1")),
        activate=False,
    )
    assert res.outcome == "rejected"
    assert res.operation_state == "ABORTED"
    assert res.error is not None
    assert res.error["code"] == "unregistered_target_machine"


# ---------------------------------------------------------------------------
# A2-6 / S2-8: Machine-name mismatch check on project enable and admin rebind
# ---------------------------------------------------------------------------


def test_a2_6_project_enable_fails_on_name_mismatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    binding = _sample_binding(tmp_path, machine_name="old-name", enabled=False)
    snap = RegistrySnapshot(revision=Revision(2), bindings=(binding,), active_recoveries={})

    class _FakeRegistry:
        def __init__(self, _paths: Any) -> None:
            pass

        def load_uncached(self) -> RegistrySnapshot:
            return snap

        def resolve_selector(self, _s: Any, _sel: Any) -> ProjectBinding:
            return binding

    monkeypatch.setattr(setup_lifecycle, "ProjectRegistry", _FakeRegistry)
    monkeypatch.setattr(
        setup_lifecycle,
        "MachineConfigStore",
        lambda _p: SimpleNamespace(load_readonly=lambda: SimpleNamespace(machine_name=MachineName("new-name"))),
    )
    with pytest.raises(OperationalError) as exc:
        setup_lifecycle.set_project_enabled_outcome(tmp_path / "rt", _PID, True, allow_volatile_for_test=True)
    assert exc.value.code == "name_mismatch"


def test_a2_6_admin_rebind_fails_on_name_mismatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    binding = _sample_binding(tmp_path, machine_name="old-name", enabled=False)
    snap = RegistrySnapshot(revision=Revision(2), bindings=(binding,), active_recoveries={})

    class _FakeRegistry:
        def __init__(self, _paths: Any) -> None:
            pass

        def load_snapshot(self) -> RegistrySnapshot:
            return snap

        def resolve_selector(self, _s: Any, _sel: Any) -> ProjectBinding:
            return binding

    monkeypatch.setattr(handlers_mgmt_admin, "resolve_machine_paths", lambda _c: SimpleNamespace(root=tmp_path / "rt"))
    monkeypatch.setattr(handlers_mgmt_admin, "ProjectRegistry", _FakeRegistry)
    monkeypatch.setattr(
        handlers_mgmt_admin,
        "MachineConfigStore",
        lambda _p: SimpleNamespace(load_readonly=lambda: SimpleNamespace(machine_name=MachineName("new-name"))),
    )
    with pytest.raises(OperationalError) as exc:
        handlers_mgmt_admin._admin_rebind(
            SimpleNamespace(selector=_PID, confirm_generation=None, authorize_rebind=False, operation_id=None),
            _make_ctx(tmp_path),
        )
    assert exc.value.code == "name_mismatch"


# ---------------------------------------------------------------------------
# A2-7: Rebind replays persisted passing precheck_outcome
# ---------------------------------------------------------------------------


def test_a2_7_admin_rebind_replays_passing_precheck_outcome(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    binding = _sample_binding(tmp_path, machine_name="m1", enabled=False)
    snap = RegistrySnapshot(revision=Revision(2), bindings=(binding,), active_recoveries={})
    passing_outcome = SimpleNamespace(
        operation_id=OperationId("op-1"),
        project_id=ProjectId(_PID),
        successor_generation=Incarnation("gen-2"),
        passed=True,
        precheck_digest=Digest("a" * 64),
        checked_at="2026-01-01T00:00:00Z",
        failure_reasons=(),
    )
    op = SimpleNamespace(
        operation_id=OperationId("op-1"),
        project_id=ProjectId(_PID),
        machine_name=MachineName("m1"),
        previous_generation=Incarnation("gen-1"),
        successor_generation=Incarnation("gen-2"),
        phase="awaiting_precheck",
        precheck_outcome=passing_outcome,
    )

    class _FakeRegistry:
        def __init__(self, _paths: Any) -> None:
            pass

        def load_snapshot(self) -> RegistrySnapshot:
            return snap

        def resolve_selector(self, _s: Any, _sel: Any) -> ProjectBinding:
            return binding

    precheck_called = False

    class _FakePstore:
        def __init__(self, _root: Any) -> None:
            self.reader = SimpleNamespace(read_lease_policy=lambda: None)

        def inspect_retirement_evidence(self, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(record=None)

        def precheck_successor_registration(self, *_a: Any, **_kw: Any) -> Any:
            nonlocal precheck_called
            precheck_called = True
            raise AssertionError("should not run fresh precheck when passing outcome is persisted")

    captured: dict[str, Any] = {}

    def _fake_rebind(*_a: Any, **kw: Any) -> dict[str, Any]:
        captured.update(kw)
        return {
            "action": "record_precheck",
            "operation_id": "op-1",
            "phase": "awaiting_confirmation",
            "status": "completed",
        }

    monkeypatch.setattr(handlers_mgmt_admin, "resolve_machine_paths", lambda _c: SimpleNamespace(root=tmp_path / "rt"))
    monkeypatch.setattr(handlers_mgmt_admin, "ProjectRegistry", _FakeRegistry)
    monkeypatch.setattr(
        handlers_mgmt_admin,
        "MachineConfigStore",
        lambda _p: SimpleNamespace(load_readonly=lambda: SimpleNamespace(machine_name=MachineName("m1"))),
    )
    monkeypatch.setattr(handlers_mgmt_admin, "ProjectStore", _FakePstore)
    monkeypatch.setattr(handlers_mgmt_admin, "observe_local_clock", lambda **_kw: object())
    monkeypatch.setattr(
        handlers_mgmt_admin, "RecoveryStore", lambda *_a: SimpleNamespace(read_operation=lambda _oid: op)
    )
    monkeypatch.setattr(handlers_mgmt_admin, "CapacityLedger", lambda _p: object())
    monkeypatch.setattr(handlers_mgmt_admin, "rebind_project", _fake_rebind)

    out = handlers_mgmt_admin._admin_rebind(
        SimpleNamespace(
            selector=_PID,
            confirm_generation=None,
            authorize_rebind=False,
            operation_id="op-1",
            expected=None,
        ),
        _make_ctx(tmp_path),
    )
    assert not precheck_called
    assert captured["precheck_outcome"] is passing_outcome
    assert out.exit_code == 0
    assert out.payload["project"] == binding.shared_root
    assert out.payload["runtime_root"] == str(tmp_path / "rt")
    assert out.payload["successor_generation"] == "gen-2"
    assert out.payload["rebind_step"] == "record_precheck"


# ---------------------------------------------------------------------------
# A2-8: Rebind returns busy status and nonzero exit code on BusyLockYield
# ---------------------------------------------------------------------------


def test_a2_8_rebind_record_precheck_busy_yield(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class _BusyRecovery:
        def __init__(self, *_a: Any) -> None:
            pass

        def record_precheck_result(self, *_a: Any) -> BusyLockYield:
            return BusyLockYield(lock_name="local_admission")

    monkeypatch.setattr(admin_ops, "RecoveryStore", _BusyRecovery)
    monkeypatch.setattr(admin_ops, "ProjectRegistry", lambda _p: object())
    monkeypatch.setattr(admin_ops, "CapacityLedger", lambda _p: object())

    precheck_outcome = SimpleNamespace(passed=True, failure_reasons=())
    res = admin_ops.rebind_project(
        tmp_path / "rt",
        ProjectId(_PID),
        action="record_precheck",
        operation_id=OperationId("op-1"),
        precheck_outcome=precheck_outcome,  # type: ignore[arg-type]
        allow_volatile_for_test=True,
    )
    assert res["phase"] == "busy"
    assert res["status"] == "busy"
    assert res["precheck_passed"] is True


# ---------------------------------------------------------------------------
# S2-4: Rebind confirm publishes & verifies shared successor registration
# ---------------------------------------------------------------------------


def test_s2_4_rebind_confirm_publishes_shared_successor_before_confirm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binding = ProjectBinding(
        project_id=ProjectId(_PID),
        shared_root=str(tmp_path / "proj" / ".qexp"),
        machine_name=MachineName("m1"),
        enabled=False,
        binding_generation=Incarnation("gen-2"),
        runtime_id=RuntimeId(_RID_2),
        runtime_root=str(tmp_path / "rt"),
        recovery_operation_id=OperationId("op-1"),
        recovery_previous_generation=Incarnation("gen-1"),
    )
    op = SimpleNamespace(
        operation_id=OperationId("op-1"),
        project_id=ProjectId(_PID),
        machine_name=MachineName("m1"),
        previous_generation=Incarnation("gen-1"),
        successor_generation=Incarnation("gen-2"),
        phase="awaiting_confirmation",
        precheck_outcome=SimpleNamespace(passed=True),
        shared_proof=SimpleNamespace(shared_root=binding.shared_root),
    )
    order: list[str] = []
    shared_state: dict[str, Any] = {
        "reg": SimpleNamespace(
            status="retired",
            runtime_id=RuntimeId(_RID_1),
            registration_generation=Incarnation("gen-1"),
        )
    }

    class _FakeRecovery:
        def __init__(self, *_a: Any) -> None:
            pass

        def read_operation(self, _oid: Any) -> Any:
            return op

        def confirm_enablement(self, *_a: Any, **_kw: Any) -> Any:
            order.append("confirm_enablement")
            assert shared_state["reg"].status == "eligible"
            return SimpleNamespace(receipt_digest=Digest("b" * 64))

    class _FakePstore:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.reader = SimpleNamespace(
                read_machine_registration=lambda *_a, **_kw: shared_state["reg"],
                read_lease_policy=lambda: SimpleNamespace(ttl_seconds=60.0),
            )

        def register_machine(self, req: Any, **_kw: Any) -> Any:
            order.append("register_machine")
            assert req.expected_retired_generation == Incarnation("gen-1")
            shared_state["reg"] = SimpleNamespace(
                status="eligible",
                runtime_id=req.runtime_id,
                registration_generation=req.registration_generation,
            )
            return shared_state["reg"]

    class _FakeRegistry:
        def __init__(self, _p: Any) -> None:
            pass

        def load_uncached(self) -> RegistrySnapshot:
            return RegistrySnapshot(
                revision=Revision(2),
                bindings=(binding,),
                active_recoveries={ProjectId(_PID): ActiveRecoveryFence(OperationId("op-1"), "awaiting_confirmation")},
            )

    monkeypatch.setattr(admin_ops, "RecoveryStore", _FakeRecovery)
    monkeypatch.setattr(admin_ops, "ProjectRegistry", _FakeRegistry)
    monkeypatch.setattr(admin_ops, "CapacityLedger", lambda _p: object())
    monkeypatch.setattr(admin_ops, "ProjectStore", _FakePstore)
    monkeypatch.setattr(
        admin_ops,
        "MachineIdentity",
        lambda _p: SimpleNamespace(
            load_readonly=lambda: SimpleNamespace(host_id=HostId("host-1"), runtime_id=RuntimeId(_RID_2))
        ),
    )
    import qqtools.plugins.qexp.machine as machine_pkg

    monkeypatch.setattr(
        machine_pkg,
        "MachineConfigStore",
        lambda _p: SimpleNamespace(load_readonly=lambda: SimpleNamespace(machine_name=MachineName("m1"))),
    )

    res = admin_ops.rebind_project(
        tmp_path / "rt",
        ProjectId(_PID),
        action="confirm",
        operation_id=OperationId("op-1"),
        confirm_generation=Incarnation("gen-2"),
        allow_volatile_for_test=True,
    )
    assert res["status"] == "confirmed"
    assert order == ["register_machine", "confirm_enablement"]


def test_s2_4_rebind_confirm_rejects_mismatched_predecessor_generation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binding = ProjectBinding(
        project_id=ProjectId(_PID),
        shared_root=str(tmp_path / "proj" / ".qexp"),
        machine_name=MachineName("m1"),
        enabled=False,
        binding_generation=Incarnation("gen-2"),
        runtime_id=RuntimeId(_RID_2),
        runtime_root=str(tmp_path / "rt"),
        recovery_operation_id=OperationId("op-1"),
        recovery_previous_generation=Incarnation("gen-1"),
    )
    op = SimpleNamespace(
        operation_id=OperationId("op-1"),
        project_id=ProjectId(_PID),
        machine_name=MachineName("m1"),
        previous_generation=Incarnation("gen-1"),
        successor_generation=Incarnation("gen-2"),
        phase="awaiting_confirmation",
        precheck_outcome=SimpleNamespace(passed=True),
        shared_proof=SimpleNamespace(shared_root=binding.shared_root),
    )
    register_called = False

    class _FakeRecovery:
        def __init__(self, *_a: Any) -> None:
            pass

        def read_operation(self, _oid: Any) -> Any:
            return op

        def confirm_enablement(self, *_a: Any, **_kw: Any) -> Any:
            raise AssertionError("should not confirm when predecessor generation mismatches")

    class _FakePstore:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.reader = SimpleNamespace(
                read_machine_registration=lambda *_a, **_kw: SimpleNamespace(
                    status="retired",
                    runtime_id=RuntimeId(_RID_1),
                    registration_generation=Incarnation("gen-99"),
                ),
            )

        def register_machine(self, *_a: Any, **_kw: Any) -> Any:
            nonlocal register_called
            register_called = True
            raise AssertionError("should not register over mismatched retired generation")

    class _FakeRegistry:
        def __init__(self, _p: Any) -> None:
            pass

        def load_uncached(self) -> RegistrySnapshot:
            return RegistrySnapshot(
                revision=Revision(2),
                bindings=(binding,),
                active_recoveries={ProjectId(_PID): ActiveRecoveryFence(OperationId("op-1"), "awaiting_confirmation")},
            )

    monkeypatch.setattr(admin_ops, "RecoveryStore", _FakeRecovery)
    monkeypatch.setattr(admin_ops, "ProjectRegistry", _FakeRegistry)
    monkeypatch.setattr(admin_ops, "CapacityLedger", lambda _p: object())
    monkeypatch.setattr(admin_ops, "ProjectStore", _FakePstore)
    monkeypatch.setattr(
        admin_ops,
        "MachineIdentity",
        lambda _p: SimpleNamespace(
            load_readonly=lambda: SimpleNamespace(host_id=HostId("host-1"), runtime_id=RuntimeId(_RID_2))
        ),
    )
    import qqtools.plugins.qexp.machine as machine_pkg

    monkeypatch.setattr(
        machine_pkg,
        "MachineConfigStore",
        lambda _p: SimpleNamespace(load_readonly=lambda: SimpleNamespace(machine_name=MachineName("m1"))),
    )

    with pytest.raises(OperationalError) as exc:
        admin_ops.rebind_project(
            tmp_path / "rt",
            ProjectId(_PID),
            action="confirm",
            operation_id=OperationId("op-1"),
            confirm_generation=Incarnation("gen-2"),
            allow_volatile_for_test=True,
        )
    assert exc.value.code == "shared_predecessor_mismatch"
    assert not register_called


def test_s2_4_rebind_confirm_replays_confirmed_without_republishing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binding = _sample_binding(tmp_path, machine_name="m1", enabled=True, runtime_id=_RID_2, gen="gen-2")
    op = SimpleNamespace(
        operation_id=OperationId("op-1"),
        project_id=ProjectId(_PID),
        machine_name=MachineName("m1"),
        previous_generation=Incarnation("gen-1"),
        successor_generation=Incarnation("gen-2"),
        phase="confirmed",
        precheck_outcome=SimpleNamespace(passed=True),
    )
    confirm_called = False

    class _FakeRecovery:
        def __init__(self, *_a: Any) -> None:
            pass

        def read_operation(self, _oid: Any) -> Any:
            return op

        def confirm_enablement(self, *_a: Any, **_kw: Any) -> Any:
            nonlocal confirm_called
            confirm_called = True
            return SimpleNamespace(receipt_digest=Digest("c" * 64))

    class _FakeRegistry:
        def __init__(self, _p: Any) -> None:
            pass

        def load_uncached(self) -> RegistrySnapshot:
            return RegistrySnapshot(revision=Revision(3), bindings=(binding,), active_recoveries={})

    monkeypatch.setattr(admin_ops, "RecoveryStore", _FakeRecovery)
    monkeypatch.setattr(admin_ops, "ProjectRegistry", _FakeRegistry)
    monkeypatch.setattr(admin_ops, "CapacityLedger", lambda _p: object())
    monkeypatch.setattr(
        admin_ops, "ProjectStore", lambda *_a, **_kw: pytest.fail("must not touch shared store on confirmed replay")
    )

    res = admin_ops.rebind_project(
        tmp_path / "rt",
        ProjectId(_PID),
        action="confirm",
        operation_id=OperationId("op-1"),
        confirm_generation=Incarnation("gen-2"),
        allow_volatile_for_test=True,
    )
    assert res["status"] == "confirmed"
    assert confirm_called


def test_a2_2_fast_use_rejects_blank_runtime_root(tmp_path: Path) -> None:
    out, err = io.StringIO(), io.StringIO()
    rc = entry_cli.main(
        ["--runtime-root", "", "use", "--clear"],
        stdout=out,
        stderr=err,
        cwd=tmp_path,
        env={"QEXP_MACHINE_RUNTIME_ROOT": str(tmp_path / "env-rt")},
    )
    assert rc == 2
    assert "empty" in err.getvalue().lower()


def test_a2_1_doctor_rejects_conflicting_selectors(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path, project_arg=str(tmp_path / "a"))
    with pytest.raises(UsageError) as exc:
        handlers_everyday._porcelain_doctor(
            SimpleNamespace(path=str(tmp_path / "b"), fix=False),
            ctx,
        )
    assert exc.value.code == "conflicting_project_selector"


def test_a2_11_unstick_reads_decision_summary_terminal_phase(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from qqtools.plugins.qexp.kernel import AttemptId, FencingToken

    tid = TaskId(_TID)
    aid = AttemptId(tid, 1)
    tok = FencingToken(7)
    pid = ProjectId(_PID)
    pstore = SimpleNamespace(
        reader=SimpleNamespace(read_lease_policy=lambda: None),
    )
    monkeypatch.setattr(admin_ops, "_resolve_paths", lambda *_a, **_kw: SimpleNamespace(root=tmp_path))
    monkeypatch.setattr(admin_ops, "read_project_identity", lambda *_a, **_kw: SimpleNamespace(project_id=pid))
    monkeypatch.setattr(admin_ops, "MachineIdentity", lambda *_a: SimpleNamespace(load_readonly=lambda: None))
    monkeypatch.setattr(
        admin_ops,
        "ProjectRegistry",
        lambda *_a: SimpleNamespace(load_uncached=lambda: SimpleNamespace(bindings=())),
    )
    monkeypatch.setattr(admin_ops, "_make_delivery_fence", lambda *_a, **_kw: lambda: None)
    monkeypatch.setattr(admin_ops, "_build_notifying_store", lambda *_a, **_kw: pstore)
    monkeypatch.setattr(admin_ops, "_read_bundle", lambda *_a, **_kw: SimpleNamespace())
    monkeypatch.setattr(admin_ops, "_validate_reservation_target", lambda *_a, **_kw: None)
    monkeypatch.setattr(admin_ops, "observe_local_clock", lambda policy=None: object())
    monkeypatch.setattr(admin_ops, "_find_local_record", lambda *_a, **_kw: None)

    for terminal_phase, expected_requeued in (("queued", True), ("cancelled", False)):
        pstore.expire_prelaunch_claim = lambda *_a, _tp=terminal_phase, **_kw: SimpleNamespace(
            status="expired",
            decision=SimpleNamespace(summary={"terminal_phase": _tp}),
        )
        res = admin_ops.unstick_attempt(
            tmp_path / "proj",
            tmp_path / "rt",
            tid.value,
            f"reservation:{aid.value}:{tok.value}",
            machine_name="m1",
        )
        assert res["committed_phase"] == terminal_phase
        assert res["shared_requeued"] is expected_requeued


def test_c2_2_remove_project_uses_binding_blocker_probe_on_locked_binding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stale_disabled = _sample_binding(tmp_path, enabled=False)
    locked_enabled = _sample_binding(tmp_path, enabled=True)
    snap = RegistrySnapshot(revision=Revision(2), bindings=(stale_disabled,), active_recoveries={})
    probed_blockers: list[Any] = []

    class _FakeRegistry:
        def __init__(self, _p: Any) -> None:
            pass

        def load_uncached(self) -> RegistrySnapshot:
            return snap

        def resolve_selector(self, _s: Any, _sel: Any) -> ProjectBinding:
            return stale_disabled

        def remove_binding(self, _pid: Any, **kw: Any) -> Any:
            assert "binding_blocker_probe" in kw
            assert "blocker_probe" not in kw
            probed_blockers.extend(kw["binding_blocker_probe"](locked_enabled))
            return snap, locked_enabled

    monkeypatch.setattr(setup_lifecycle, "ProjectRegistry", _FakeRegistry)
    monkeypatch.setattr(
        setup_lifecycle,
        "CapacityLedger",
        lambda _p: SimpleNamespace(binding_blockers=lambda *_a, **_kw: ()),
    )
    setup_lifecycle.remove_project(tmp_path / "rt", _PID, allow_volatile_for_test=True)
    assert any(r.code == "binding_still_enabled" for r in probed_blockers)


# ---------------------------------------------------------------------------
# S2-5: resolve_project_ctx supports require_local_binding
# ---------------------------------------------------------------------------


def test_s2_5_resolve_project_ctx_forwards_require_local_binding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: list[bool] = []

    def _fake_resolve(**kw: Any) -> Any:
        captured.append(kw["require_local_binding"])
        return SimpleNamespace(project_root=tmp_path, shared_root=tmp_path / ".qexp", source="cli")

    monkeypatch.setattr(dispatch, "resolve_project", _fake_resolve)
    dispatch.resolve_project_ctx(_make_ctx(tmp_path, project_arg=str(tmp_path)), require_local_binding=True)
    dispatch.resolve_project_ctx(_make_ctx(tmp_path, project_arg=str(tmp_path)))
    assert captured == [True, False]


# ---------------------------------------------------------------------------
# C2-4 / A2-10 / A2-11: unstick clock policy, shared_requeued, exit code
# ---------------------------------------------------------------------------


def test_a2_11_admin_unstick_nonzero_exit_on_lost_and_unknown(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    proj = SimpleNamespace(
        project_root=tmp_path, shared_root=tmp_path / ".qexp", source="cli", project_id=ProjectId(_PID)
    )
    monkeypatch.setattr(handlers_mgmt_admin, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(handlers_mgmt_admin, "local_machine_name", lambda *_a, **_kw: "m1")

    for outcome, expected_rc in (("lost", 1), ("unknown", 1), ("expired", 0)):
        monkeypatch.setattr(
            handlers_mgmt_admin,
            "unstick_attempt",
            lambda *_a, _o=outcome, **_kw: {"outcome": _o, "shared_requeued": False, "committed_phase": "cancelled"},
        )
        out = handlers_mgmt_admin._admin_unstick(
            SimpleNamespace(task_id="t1", expected_target="reservation:a1:tok"),
            _make_ctx(tmp_path),
        )
        assert out.exit_code == expected_rc


# ---------------------------------------------------------------------------
# A2-13: Submission preprocessing errors JSON schema v1 & implicit child --json
# ---------------------------------------------------------------------------


def test_a2_13_submission_preprocessing_json_and_child_json(tmp_path: Path) -> None:
    out1, err1 = io.StringIO(), io.StringIO()
    rc1 = entry_cli.main(
        ["run", "--json", "-p", "/A", "-p", "/B", "--", "true"],
        stdout=out1,
        stderr=err1,
        cwd=tmp_path,
        env={},
    )
    assert rc1 == 2
    payload = json.loads(out1.getvalue())
    assert payload["schema_version"] == 1
    assert payload["mode"] == "command"
    assert payload["outcome"] == "rejected"

    out2, err2 = io.StringIO(), io.StringIO()
    rc2 = entry_cli.main(
        ["run", "-p", "/A", "-p", "/B", "echo", "--json"],
        stdout=out2,
        stderr=err2,
        cwd=tmp_path,
        env={},
    )
    assert rc2 == 2
    assert out2.getvalue() == ""
    assert "Error:" in err2.getvalue()


# ---------------------------------------------------------------------------
# A2-14 & S2-23: task list --cursor --limit & include_dependencies gating
# ---------------------------------------------------------------------------


def test_a2_14_task_list_rejects_cursor_with_limit(tmp_path: Path) -> None:
    args = SimpleNamespace(
        view=None,
        fields=None,
        order="task-id",
        page_size=None,
        cursor="cur-1",
        limit=1,
        phase=None,
        group=None,
        name=None,
    )
    with pytest.raises(UsageError) as exc:
        handlers_mgmt_admin._task_list(args, _make_ctx(tmp_path))
    assert exc.value.code == "invalid_argument"


def test_s2_23_task_list_gates_include_dependencies(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: list[bool] = []
    proj = SimpleNamespace(
        project_root=tmp_path, shared_root=tmp_path / ".qexp", source="cli", project_id=ProjectId(_PID)
    )
    monkeypatch.setattr(handlers_mgmt_admin, "resolve_project_ctx", lambda *_a, **_kw: proj)

    class _FakeFacade:
        def project_layout(self, _r: Any) -> Any:
            return object()

        def project_reader(self, _r: Any) -> Any:
            return object()

        def run_read_only(self, fn: Any) -> Any:
            return fn()

    monkeypatch.setattr(handlers_mgmt_admin, "make_query_facade", lambda *_a, **_kw: _FakeFacade())
    monkeypatch.setattr(
        handlers_mgmt_admin,
        "list_tasks",
        lambda *_a, **_kw: SimpleNamespace(
            items=({"task_id": "t1"},), filters={}, to_dict=lambda: {"items": [{"task_id": "t1"}]}
        ),
    )

    def _fake_enrich(_f: Any, _l: Any, _r: Any, items: Any, *, budget: Any, include_dependencies: bool = True) -> Any:
        captured.append(include_dependencies)
        return items

    monkeypatch.setattr(handlers_mgmt_admin, "_enrich_ps_rows", _fake_enrich)

    handlers_mgmt_admin._task_list(
        SimpleNamespace(
            view="placement",
            fields=None,
            order="task-id",
            page_size=None,
            cursor=None,
            limit=10,
            phase=None,
            group=None,
            name=None,
        ),
        _make_ctx(tmp_path),
    )
    handlers_mgmt_admin._task_list(
        SimpleNamespace(
            view=None,
            fields="task,dependencies",
            order="task-id",
            page_size=None,
            cursor=None,
            limit=10,
            phase=None,
            group=None,
            name=None,
        ),
        _make_ctx(tmp_path),
    )
    assert captured == [False, True]


# ---------------------------------------------------------------------------
# S2-19: submitted_tasks non-JSON metadata on committed SubmissionCommandResult
# ---------------------------------------------------------------------------


def test_s2_19_submission_result_meta_excluded_from_json(tmp_path: Path) -> None:
    proj = ProjectResolution(
        project_root=tmp_path,
        shared_root=tmp_path / ".qexp",
        source="cli",
        project_id=ProjectId(_PID),
        machine_name=MachineName("m1"),
    )
    res = SubmissionCommandResult(
        mode="command",
        outcome="committed",
        project=proj,
        operation_id="op-1",
        idempotency_key="idem-1",
        group_name=None,
        task_ids=("t1",),
        submitted_tasks=({"key": "train", "task_id": "t1", "name": "train", "resources": "1 GPU", "placement": None},),
    )
    assert res.submitted_tasks[0]["task_id"] == "t1"
    d = res.to_dict()
    assert "submitted_tasks" not in d
    assert d["schema_version"] == 1


def test_admin_rebind_confirmed_replay_skips_shared_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    binding = _sample_binding(tmp_path, machine_name="m1", enabled=True, runtime_id=_RID_2, gen="gen-2")
    snap = RegistrySnapshot(revision=Revision(3), bindings=(binding,), active_recoveries={})
    op = SimpleNamespace(
        operation_id=OperationId("op-1"),
        project_id=ProjectId(_PID),
        phase="confirmed",
    )

    class _FakeRegistry:
        def __init__(self, _p: Any) -> None:
            pass

        def load_snapshot(self) -> RegistrySnapshot:
            return snap

        def resolve_selector(self, _s: Any, _sel: Any) -> ProjectBinding:
            return binding

    monkeypatch.setattr(handlers_mgmt_admin, "resolve_machine_paths", lambda _c: SimpleNamespace(root=tmp_path / "rt"))
    monkeypatch.setattr(handlers_mgmt_admin, "ProjectRegistry", _FakeRegistry)
    monkeypatch.setattr(
        handlers_mgmt_admin,
        "MachineConfigStore",
        lambda _p: SimpleNamespace(load_readonly=lambda: SimpleNamespace(machine_name=MachineName("m1"))),
    )
    monkeypatch.setattr(
        handlers_mgmt_admin, "RecoveryStore", lambda *_a: SimpleNamespace(read_operation=lambda _oid: op)
    )
    monkeypatch.setattr(handlers_mgmt_admin, "CapacityLedger", lambda _p: object())
    monkeypatch.setattr(
        handlers_mgmt_admin, "ProjectStore", lambda *_a, **_kw: pytest.fail("must not access shared store on replay")
    )
    monkeypatch.setattr(
        handlers_mgmt_admin,
        "rebind_project",
        lambda *_a, **_kw: {"action": "confirm", "operation_id": "op-1", "status": "confirmed"},
    )
    out = handlers_mgmt_admin._admin_rebind(
        SimpleNamespace(
            selector=_PID,
            confirm_generation="gen-2",
            authorize_rebind=False,
            operation_id="op-1",
            expected=None,
        ),
        _make_ctx(tmp_path),
    )
    assert out.exit_code == 0
    assert out.payload["status"] == "confirmed"
    assert out.payload["rebind_step"] == "confirm"
    assert out.payload["successor_generation"] == "gen-2"


def test_s2_19_load_frozen_plan_items_extracts_derived_fields(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.kernel import PlacementMode, TaskPlacement

    plan_item = SimpleNamespace(
        task_id=TaskId(_TID),
        name="derived-train",
        placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(MachineName("gpu-1"),)),
        spec_ref=SimpleNamespace(requested_gpus=2, requested_cpus=4),
    )
    fake_store = SimpleNamespace(
        reader=SimpleNamespace(read_submission_page=lambda *_a, **_kw: SimpleNamespace(items=(plan_item,)))
    )
    prepared = SimpleNamespace(
        operation_id=OperationId("sub-1"),
        manifest=SimpleNamespace(page_count=1),
    )
    loaded = submission._load_frozen_plan_items(fake_store, prepared, limit=20)  # type: ignore[arg-type]
    req = SimpleNamespace(items=(SimpleNamespace(manifest_key="train", name=None, placement=None),))
    rows = submission._build_submitted_tasks_meta(req, (_TID,), plan_items=loaded)  # type: ignore[arg-type]
    assert len(rows) == 1
    assert rows[0] == {
        "key": "train",
        "task_id": _TID,
        "name": "derived-train",
        "resources": "2 GPUs, 4 CPUs",
        "placement": {"mode": "machines", "machines": ["gpu-1"]},
    }


def test_s2_4_real_project_store_register_machine_enforces_expected_retired_generation(tmp_path: Path) -> None:
    from datetime import datetime, timezone

    from qqtools.plugins.qexp.kernel import (
        BootId,
        ClockObservation,
        ClockProviderKind,
        ExpectedRevision,
        PrincipalKind,
        VerifiedActor,
    )
    from qqtools.plugins.qexp.project import ProjectStore, RegisterMachineRequest, RetireMachineRequest
    from qqtools.plugins.qexp.storage import DurableStore

    clock_now = [datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)]
    mach = MachineName("gpu-a")
    rt_old = RuntimeId(_RID_1)
    rt_new = RuntimeId(_RID_2)
    gen_old = Incarnation("gen-old")
    gen_wrong = Incarnation("gen-wrong")
    gen_succ = Incarnation("gen-succ")
    actor = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=mach)

    pstore = ProjectStore(
        tmp_path / "shared",
        storage=DurableStore(),
        now_fn=lambda: clock_now[0],
        require_class_a_for_multiwriter=False,
    )
    pstore.initialize_project(actor=actor, project_id=ProjectId(_PID))
    reg_old = pstore.register_machine(
        RegisterMachineRequest(
            machine_name=mach,
            runtime_id=rt_old,
            shared_root=pstore.layout.shared_root,
            host_id=HostId("host-a"),
            registration_generation=gen_old,
            lease_ttl_seconds=60.0,
            now_utc=clock_now[0],
        ),
        actor=actor,
    )
    clock_now[0] = datetime(2026, 6, 1, 12, 10, 0, tzinfo=timezone.utc)
    import time

    mono = time.monotonic()
    reclaim_obs = ClockObservation(
        observation_id="obs-retire-1",
        provider=ClockProviderKind.CHRONY,
        observed_at=clock_now[0],
        monotonic_observed_at=mono,
        boot_id=BootId("11111111-1111-4111-8111-111111111111"),
        lower_error_seconds=-0.01,
        upper_error_seconds=0.01,
        max_drift_rate=0.0001,
        provider_margin_seconds=0.0,
    )
    inv_report = pstore.inspect_retirement_evidence(mach, reclaimer_clock=reclaim_obs, now_monotonic=mono)
    assert inv_report.can_retire, inv_report.blockers
    pstore.retire_machine(
        RetireMachineRequest(
            machine_name=mach,
            expected_generation=gen_old,
            expected_revision=ExpectedRevision(reg_old.rev),
            expected_inventory_digest=inv_report.inventory_digest,
            reason="retired_for_test",
            now_utc=clock_now[0],
        ),
        reclaimer_clock=reclaim_obs,
        actor=actor,
    )
    before = pstore.reader.read_machine_registration(mach, ensure_durable=True)
    assert before is not None
    assert before.status == "retired"
    assert before.registration_generation == gen_old

    with pytest.raises(ConflictError) as exc:
        pstore.register_machine(
            RegisterMachineRequest(
                machine_name=mach,
                runtime_id=rt_new,
                shared_root=pstore.layout.shared_root,
                host_id=HostId("host-a"),
                registration_generation=gen_succ,
                supersede_existing=False,
                lease_ttl_seconds=60.0,
                expected_retired_generation=gen_wrong,
            ),
            actor=actor,
        )
    assert exc.value.code == "shared_predecessor_mismatch"

    after = pstore.reader.read_machine_registration(mach, ensure_durable=True)
    assert after is not None
    assert after.status == "retired"
    assert after.registration_generation == gen_old
    assert after.rev == before.rev


@pytest.mark.parametrize(
    ("case", "expected_code"),
    [
        ("missing_fence", "recovery_fence_mismatch"),
        ("wrong_fence_phase", "recovery_fence_mismatch"),
        ("mismatched_shared_root", "recovery_binding_mismatch"),
        ("mismatched_prev_gen", "recovery_binding_mismatch"),
    ],
)
def test_s2_4_rebind_confirm_blocks_on_fence_root_and_prev_gen_mismatches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str, expected_code: str
) -> None:
    binding = ProjectBinding(
        project_id=ProjectId(_PID),
        shared_root=str(tmp_path / "proj" / ".qexp"),
        machine_name=MachineName("m1"),
        enabled=False,
        binding_generation=Incarnation("gen-2"),
        runtime_id=RuntimeId(_RID_2),
        runtime_root=str(tmp_path / "rt"),
        recovery_operation_id=OperationId("op-1"),
        recovery_previous_generation=Incarnation("gen-99" if case == "mismatched_prev_gen" else "gen-1"),
    )
    proof_root = str(tmp_path / "other" / ".qexp") if case == "mismatched_shared_root" else binding.shared_root
    op = SimpleNamespace(
        operation_id=OperationId("op-1"),
        project_id=ProjectId(_PID),
        machine_name=MachineName("m1"),
        previous_generation=Incarnation("gen-1"),
        successor_generation=Incarnation("gen-2"),
        phase="awaiting_confirmation",
        precheck_outcome=SimpleNamespace(passed=True),
        shared_proof=SimpleNamespace(shared_root=proof_root),
    )
    active_recoveries: dict[ProjectId, ActiveRecoveryFence] = {}
    if case != "missing_fence":
        phase = "awaiting_precheck" if case == "wrong_fence_phase" else "awaiting_confirmation"
        active_recoveries[ProjectId(_PID)] = ActiveRecoveryFence(OperationId("op-1"), phase)

    class _FakeRecovery:
        def __init__(self, *_a: Any) -> None:
            pass

        def read_operation(self, _oid: Any) -> Any:
            return op

        def confirm_enablement(self, *_a: Any, **_kw: Any) -> Any:
            raise AssertionError("must not confirm on mismatched fence/binding")

    class _FakeRegistry:
        def __init__(self, _p: Any) -> None:
            pass

        def load_uncached(self) -> RegistrySnapshot:
            return RegistrySnapshot(
                revision=Revision(2),
                bindings=(binding,),
                active_recoveries=active_recoveries,
            )

    monkeypatch.setattr(admin_ops, "RecoveryStore", _FakeRecovery)
    monkeypatch.setattr(admin_ops, "ProjectRegistry", _FakeRegistry)
    monkeypatch.setattr(admin_ops, "CapacityLedger", lambda _p: object())
    monkeypatch.setattr(
        admin_ops, "ProjectStore", lambda *_a, **_kw: pytest.fail("must not touch shared store when guard fails")
    )
    monkeypatch.setattr(
        admin_ops,
        "MachineIdentity",
        lambda _p: SimpleNamespace(
            load_readonly=lambda: SimpleNamespace(host_id=HostId("host-1"), runtime_id=RuntimeId(_RID_2))
        ),
    )
    import qqtools.plugins.qexp.machine as machine_pkg

    monkeypatch.setattr(
        machine_pkg,
        "MachineConfigStore",
        lambda _p: SimpleNamespace(load_readonly=lambda: SimpleNamespace(machine_name=MachineName("m1"))),
    )

    with pytest.raises(OperationalError) as exc:
        admin_ops.rebind_project(
            tmp_path / "rt",
            ProjectId(_PID),
            action="confirm",
            operation_id=OperationId("op-1"),
            confirm_generation=Incarnation("gen-2"),
            allow_volatile_for_test=True,
        )
    assert exc.value.code == expected_code
