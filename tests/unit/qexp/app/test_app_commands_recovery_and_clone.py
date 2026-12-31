"""Regression tests for Wave-4 Track R4-C5 (app commands, queries & views)."""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from qqtools.plugins.qexp.app.cli.output import views_task
from qqtools.plugins.qexp.app.cli.output.registry import RenderContext, format_project_source_suffix
from qqtools.plugins.qexp.app.commands import context as ctx_cmd
from qqtools.plugins.qexp.app.commands import manifest as manifest_cmd
from qqtools.plugins.qexp.app.commands import setup_lifecycle, submission
from qqtools.plugins.qexp.app.commands.activation import ActivationResult
from qqtools.plugins.qexp.app.commands.models import OperationalError, ProjectResolution, UsageError
from qqtools.plugins.qexp.app.queries import summary as summary_q
from qqtools.plugins.qexp.kernel import (
    Incarnation,
    MachineName,
    OperationId,
    PlacementMode,
    PrincipalCapabilities,
    PrincipalKind,
    ProjectId,
    ReasonRef,
    Revision,
    RuntimeId,
    TaskId,
    TaskPlacement,
    VerifiedActor,
)
from qqtools.plugins.qexp.machine.errors import RegistryError
from qqtools.plugins.qexp.machine.registry import ActiveRecoveryFence, ProjectBinding, RegistrySnapshot

_VALID_RID = "1" * 64
_VALID_TID = "0123456789ab"


def _make_binding(
    project_root: Path,
    *,
    runtime_root: Path | None = None,
    project_id: str = "0123456789abcdef",
    machine_name: str = "m1",
    runtime_id: str = _VALID_RID,
    enabled: bool = False,
) -> ProjectBinding:
    return ProjectBinding(
        project_id=ProjectId(project_id),
        shared_root=project_root / ".qexp",
        machine_name=MachineName(machine_name),
        runtime_id=RuntimeId(runtime_id),
        runtime_root=runtime_root if runtime_root is not None else project_root.parent / "rt",
        binding_generation=Incarnation("gen-1"),
        enabled=enabled,
    )


def _make_actor(name: str = "m1") -> VerifiedActor:
    return VerifiedActor(
        principal=PrincipalKind.CLI,
        machine_name=MachineName(name),
        capabilities=PrincipalCapabilities.SUBMIT_WORK,
        runtime_id=RuntimeId(_VALID_RID),
        registration_generation=Incarnation("gen-1"),
    )


# ---------------------------------------------------------------------------
# 1. T3-P1-2: set_project_enabled_outcome checks active_recoveries first
# ---------------------------------------------------------------------------


def test_enable_reports_recovery_active_before_shared_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt_root = tmp_path / "rt with spaces"
    proj_root = tmp_path / "proj"
    binding = _make_binding(proj_root, enabled=False)
    fence = ActiveRecoveryFence(
        operation_id=OperationId("op-rec-123"),
        phase="awaiting_confirmation",
    )
    snap = RegistrySnapshot(
        revision=Revision(5),
        bindings=(binding,),
        active_recoveries={binding.project_id: fence},
    )

    class _FakeRegistry:
        def __init__(self, paths: Any) -> None:
            self.paths = paths

        def load_uncached(self) -> RegistrySnapshot:
            return snap

        def resolve_selector(self, snapshot: RegistrySnapshot, selector: Any) -> ProjectBinding:
            return binding

        def set_enabled(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("set_enabled should not be called when recovery is active")

    shared_called = False

    def _fail_shared(b: ProjectBinding) -> None:
        nonlocal shared_called
        shared_called = True
        raise OperationalError("retired", code="retired")

    monkeypatch.setattr(setup_lifecycle, "ProjectRegistry", _FakeRegistry)
    monkeypatch.setattr(
        setup_lifecycle,
        "MachineConfigStore",
        lambda paths: SimpleNamespace(load_readonly=lambda: SimpleNamespace(machine_name=MachineName("m1"))),
    )
    monkeypatch.setattr(setup_lifecycle, "_validate_shared_registration_for_enable", _fail_shared)

    with pytest.raises(OperationalError) as exc_info:
        setup_lifecycle.set_project_enabled_outcome(
            rt_root,
            binding.project_id.value,
            True,
            allow_volatile_for_test=True,
        )

    assert not shared_called
    err = exc_info.value
    assert err.code == "recovery_active"
    assert err.details is not None
    assert err.details["operation_id"] == "op-rec-123"
    assert err.details["recovery_phase"] == "awaiting_confirmation"
    cmds = [step.command for step in err.remediation if step.command]
    assert any("admin rebind" in c and f"--runtime-root {shlex.quote(os.fspath(rt_root))}" in c for c in cmds)


def test_enable_registry_recovery_active_raises_structured_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt_root = tmp_path / "rt"
    proj_root = tmp_path / "proj"
    binding = _make_binding(proj_root, enabled=False)
    snap = RegistrySnapshot(revision=Revision(5), bindings=(binding,), active_recoveries={})

    class _FakeRegistry:
        def __init__(self, paths: Any) -> None:
            self.paths = paths

        def load_uncached(self) -> RegistrySnapshot:
            return snap

        def resolve_selector(self, snapshot: RegistrySnapshot, selector: Any) -> ProjectBinding:
            return binding

        def set_enabled(self, *args: Any, **kwargs: Any) -> Any:
            raise RegistryError(
                "recovery_active",
                "Recovery fence active",
                details={"operation_id": "op-race-1", "phase": "awaiting_precheck"},
            )

    monkeypatch.setattr(setup_lifecycle, "ProjectRegistry", _FakeRegistry)
    monkeypatch.setattr(
        setup_lifecycle,
        "MachineConfigStore",
        lambda paths: SimpleNamespace(load_readonly=lambda: SimpleNamespace(machine_name=MachineName("m1"))),
    )
    monkeypatch.setattr(setup_lifecycle, "_validate_shared_registration_for_enable", lambda b: None)

    with pytest.raises(OperationalError) as exc_info:
        setup_lifecycle.set_project_enabled_outcome(
            rt_root,
            binding.project_id.value,
            True,
            allow_volatile_for_test=True,
        )

    err = exc_info.value
    assert err.code == "recovery_active"
    assert err.details is not None
    assert err.details["operation_id"] == "op-race-1"
    assert err.details["recovery_phase"] == "awaiting_precheck"
    assert any("admin rebind" in (s.command or "") for s in err.remediation)


# ---------------------------------------------------------------------------
# 2. T3-P1-3 (clone half): clone_task forwards raw_worker_delta & raw_expected_active_workers
# ---------------------------------------------------------------------------


def test_clone_task_forwards_raw_worker_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured_req: list[Any] = []

    monkeypatch.setattr(
        submission,
        "_read_clone_source",
        lambda *args, **kwargs: {
            "command": ("echo", "hi"),
            "working_directory": str(tmp_path),
            "requested_gpus": 1,
            "requested_cpus": None,
            "name": "src",
            "group_name": None,
            "placement": TaskPlacement(mode=PlacementMode.MACHINES, machines=(MachineName("m1"),)),
            "env": None,
            "live_progress": True,
            "extra_spec": {},
        },
    )
    monkeypatch.setattr(
        submission,
        "submit_tasks",
        lambda req, **kw: captured_req.append(req) or SimpleNamespace(request=req),
    )

    raw_delta = {"current": {"scheduling_role": "primary", "gpu_limit_gpus": None}}
    raw_expected = ("current",)
    submission.clone_task(
        TaskId(_VALID_TID),
        shared_root=tmp_path / ".qexp",
        actor=_make_actor(),
        runtime_root=tmp_path / "rt",
        raw_worker_delta=raw_delta,
        raw_expected_active_workers=raw_expected,
    )

    assert len(captured_req) == 1
    req = captured_req[0]
    assert req.raw_worker_delta is not None
    assert dict(req.raw_worker_delta["current"]) == {"scheduling_role": "primary", "gpu_limit_gpus": None}
    assert req.raw_expected_active_workers == ("current",)


# ---------------------------------------------------------------------------
# 3. T3-P1-5: manifest validates whole input before --only filtering
# ---------------------------------------------------------------------------


def test_manifest_only_still_rejects_unselected_null_command(tmp_path: Path) -> None:
    mpath = tmp_path / "manifest.yaml"
    mpath.write_text(
        "tasks:\n  - key: good\n    command: echo good\n  - key: bad\n    command: null\n",
        encoding="utf-8",
    )
    with pytest.raises(UsageError) as exc_info:
        manifest_cmd.parse_manifest_file(
            mpath,
            submitting_machine="m1",
            only=("good",),
            deps_mode="fail",
        )
    assert exc_info.value.code == "invalid_command"


def test_manifest_only_valid_subset_succeeds_with_ignore_deps(tmp_path: Path) -> None:
    mpath = tmp_path / "manifest.yaml"
    mpath.write_text(
        "tasks:\n"
        "  - key: first\n"
        "    command: echo first\n"
        "  - key: second\n"
        "    command: echo second\n"
        "    depends_on_keys: [first]\n",
        encoding="utf-8",
    )
    res = manifest_cmd.parse_manifest_file(
        mpath,
        submitting_machine="m1",
        only=("second",),
        deps_mode="ignore",
    )
    assert len(res.request.items) == 1
    assert res.request.items[0].command == ("echo", "second")


# ---------------------------------------------------------------------------
# 4. T3-P1-6 (cmd half): KeyboardInterrupt on disclosure marks interrupted=True
# ---------------------------------------------------------------------------


def test_disclosure_keyboard_interrupt_marks_interrupted_detail() -> None:
    store = MagicMock()
    store.abort_submission.return_value = SimpleNamespace(status="aborted")
    prepared = SimpleNamespace(
        operation_id=OperationId("op-int-1"),
        idempotency_key="idem-1",
        prepared_rev=Revision(3),
        manifest=SimpleNamespace(state="PREPARED"),
    )
    res = submission._handle_disclosure_failure(
        store,
        prepared,
        actor=_make_actor(),
        mode="command",
        project=None,
        group_name=None,
        group_source="none",
        disclosure_exc=KeyboardInterrupt(),
        fence=None,
    )
    assert res.outcome == "rejected"
    assert res.error is not None
    assert res.error["code"] == "submission_aborted"
    assert res.error["details"]["interrupted"] is True


# ---------------------------------------------------------------------------
# 5. T3-P1-9: remediation commands shell-quote paths and preserve --runtime-root
# ---------------------------------------------------------------------------


def test_unbound_project_remediation_quotes_and_preserves_runtime_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt_root = tmp_path / "srv rt"
    proj_root = tmp_path / "shared project one"
    res = ProjectResolution(
        project_root=proj_root,
        shared_root=proj_root / ".qexp",
        source="cli",
        project_id=ProjectId("0123456789abcdef"),
    )
    monkeypatch.setattr(
        ctx_cmd,
        "MachineConfigStore",
        lambda paths: SimpleNamespace(load_readonly=lambda: SimpleNamespace(machine_name=MachineName("m1"))),
    )
    monkeypatch.setattr(ctx_cmd, "_load_registry_snapshot", lambda *a, **kw: None)
    monkeypatch.setattr(ctx_cmd, "validate_canonical_shared_root", lambda p: p)

    with pytest.raises(OperationalError) as exc_info:
        ctx_cmd._verify_local_binding(
            res,
            runtime_root=rt_root,
            env={},
            allow_volatile_for_test=True,
        )
    cmd = exc_info.value.remediation[0].command
    assert (
        cmd
        == f"qexp --runtime-root {shlex.quote(os.fspath(rt_root))} project register {shlex.quote(os.fspath(proj_root))}"
    )


def test_activation_remediation_preserves_non_default_runtime_root(tmp_path: Path) -> None:
    rt_root = tmp_path / "alt rt"
    act = ActivationResult(outcome="failed", reason=ReasonRef("activation", "failed"), detail="boom")
    payload, warnings = submission._activation_payload(act, runtime_root=rt_root)
    expected = f"qexp --runtime-root {shlex.quote(os.fspath(rt_root))} agent start"
    assert payload["remediation"] == expected
    assert expected in warnings[0]


def test_render_submission_uses_runtime_root_for_agent_start_cue(tmp_path: Path) -> None:
    rt_root = tmp_path / "alt rt"
    payload = {
        "outcome": "committed",
        "task_ids": ["0123456789abcdef"],
        "runtime_root": os.fspath(rt_root),
        "activation": {"agent_running": False},
    }
    rendered = views_task.render_submission(payload, RenderContext(format="human", color=False, unicode=False))
    expected = f"qexp --runtime-root {shlex.quote(os.fspath(rt_root))} agent start"
    assert expected in rendered


# ---------------------------------------------------------------------------
# 6. T4-P1-05: summary reads agg.live_progress & view renders "Not enabled"
# ---------------------------------------------------------------------------


def test_summary_enrichment_reads_agg_live_progress_directly(tmp_path: Path) -> None:
    row: dict[str, Any] = {
        "task_id": _VALID_TID,
        "source_task_rev": 2,
        "current_attempt_id": None,
        "phase": "queued",
    }
    agg = SimpleNamespace(
        rev=Revision(2),
        current_attempt=None,
        phase="queued",
        live_progress=False,
        group_name=None,
        placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(MachineName("m1"),)),
    )
    reader = MagicMock()
    reader.read_task.return_value = agg
    facade = SimpleNamespace(reader=reader)
    enriched = summary_q._enrich_ps_rows(
        facade,
        SimpleNamespace(root=tmp_path),
        reader,
        [row],
        budget=[5],
        include_dependencies=False,
    )
    assert len(enriched) == 1
    assert enriched[0]["progress_policy_enabled"] is False


def test_overall_progress_cell_renders_not_enabled_when_disabled() -> None:
    val = views_task._format_task_field(
        {"progress_policy_enabled": False, "progress": None},
        "overall-progress",
        views_task._style(RenderContext(format="human", color=False, unicode=False)),
    )
    assert val == "Not enabled"


# ---------------------------------------------------------------------------
# 7. T3-P2-2: format_project_source_suffix abbreviates saved context path
# ---------------------------------------------------------------------------


def test_saved_context_source_suffix_uses_home_abbreviated_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home" / "alice"
    monkeypatch.setenv("HOME", str(fake_home))
    assert format_project_source_suffix("saved") == "~/.qqtools/qexp-machine/cli/saved-context.json"
    custom = fake_home / "custom-rt" / "cli" / "saved-context.json"
    assert format_project_source_suffix("saved", saved_context_path=custom) == "~/custom-rt/cli/saved-context.json"


def test_context_project_init_and_use_clear_remediations_quote_and_preserve_runtime_root(
    tmp_path: Path,
) -> None:
    proj_root = tmp_path / "proj with spaces" / ".qexp"
    with pytest.raises(OperationalError) as exc_init:
        ctx_cmd._load_schema_and_identity(proj_root, source="cli", store=MagicMock())
    assert exc_init.value.remediation[0].command == f"qexp project init {shlex.quote(os.fspath(proj_root))}"

    rt_root = tmp_path / "custom rt"
    ctx_file = rt_root / "cli" / "saved-context.json"
    ctx_file.parent.mkdir(parents=True, exist_ok=True)
    ctx_file.write_text("{not-json", encoding="utf-8")
    with pytest.raises(OperationalError) as exc_ctx:
        ctx_cmd.load_saved_context(rt_root)
    assert exc_ctx.value.remediation[0].command == f"qexp --runtime-root {shlex.quote(os.fspath(rt_root))} use --clear"


def test_render_summary_uses_runtime_root_for_saved_context_and_agent_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home" / "bob"
    monkeypatch.setenv("HOME", str(fake_home))
    rt_root = fake_home / "alt rt"
    payload = {
        "coverage": {"state": "verified", "reason": None},
        "meta": {"runtime_root": os.fspath(rt_root)},
        "phase_counts": {},
        "total_tasks": 0,
        "shared_root": str(tmp_path / "proj" / ".qexp"),
        "project_source": "saved",
        "agent_running": False,
    }
    rendered = views_task.render_summary(
        payload, RenderContext(format="human", details=True, color=False, unicode=False)
    )
    assert "~/alt rt/cli/saved-context.json" in rendered
    assert f"qexp --runtime-root {shlex.quote(os.fspath(rt_root))} agent start" in rendered
