"""Regression tests for Auditor 2 Wave-2 fixes (#5, #12, #13, #14, #15, #19, #20, #22)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import isolation as _iso
from qqtools.plugins.qexp import kernel as _k
from qqtools.plugins.qexp import machine as _m
from qqtools.plugins.qexp import project as _p
from qqtools.plugins.qexp.app.cli.dispatch import CliRuntimeContext

from qqtools.plugins.qexp.app.cli import handlers_everyday as _h  # isort: skip
from qqtools.plugins.qexp.app.commands import context as _cmd_ctx
from qqtools.plugins.qexp.app.commands import setup_lifecycle as _setup
from qqtools.plugins.qexp.app.commands import wait_logs as _wl
from qqtools.plugins.qexp.app.commands.models import OperationalError, UsageError
from qqtools.plugins.qexp.app.queries.facade import QueryFacade
from qqtools.plugins.qexp.projections.coverage.vector import CoverageEnvelope, CoverageState

_NOW = "2026-12-24T01:00:00Z"


def _make_runtime(root: Path, *, machine_name: str = "node-a") -> _m.MachinePaths:
    _setup.init_agent_runtime(root, machine_name=machine_name, agent_mode="on_demand", allow_volatile_for_test=True)
    return _m.MachinePaths(root, allow_volatile_for_test=True)


def _init_project(proj_dir: Path, *, machine_name: str = "node-a") -> Path:
    shared_root = proj_dir / ".qexp"
    _setup.init_project(shared_root, machine_name=machine_name)
    return shared_root


def _cli_ctx(
    rt_root: Path,
    cwd: Path,
    *,
    project_arg: str | None = None,
    yes: bool = False,
    no_input: bool = False,
    is_tty: bool = True,
    stdin_text: str = "",
    env: dict[str, str] | None = None,
) -> tuple[CliRuntimeContext, io.StringIO, io.StringIO]:
    out = io.StringIO()
    err = io.StringIO()
    ctx = CliRuntimeContext(
        cwd=cwd,
        env={"QEXP_RUNTIME_ROOT": str(rt_root), "QEXP_ALLOW_VOLATILE_RUNTIME_FOR_TEST": "1", **(env or {})},
        stdin=io.StringIO(stdin_text),
        stdout=out,
        stderr=err,
        is_tty=is_tty,
        runtime_root=str(rt_root),
        project_arg=project_arg,
        expected_machine=None,
        output_format="human",
        details=False,
        quiet=False,
        yes=yes,
        no_input=no_input,
        color=False,
        unicode=True,
        terminal_width=100,
    )
    return ctx, out, err


# ---------------------------------------------------------------------------
# A2 #5: doctor --fix -y must NOT bypass machine-wide repair confirmation
# ---------------------------------------------------------------------------


def test_doctor_fix_yes_requires_confirmation_machine_wide_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tempfile

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="qexp-docfix-") as td:
        rt_root = Path(td) / "rt"
        _setup.init_agent_runtime(rt_root, machine_name="node-a", agent_mode="on_demand")
        proj_dir = tmp_path / "proj"
        shared_root = _init_project(proj_dir)
        _setup.register_project(rt_root, shared_root)

        asked: list[tuple[str, bool]] = []

        def _fake_ask(prompt: str, *, yes: bool = False, **_kw: Any) -> bool:
            asked.append((prompt, yes))
            return yes

        monkeypatch.setattr(_h, "is_interactive_tty", lambda **_kw: True)
        monkeypatch.setattr(_h, "ask_yes_no", _fake_ask)
        monkeypatch.setattr(_h, "repair_agent_diagnostics", lambda *_a, **_kw: {"repaired": True})
        monkeypatch.setattr(_h, "repair_project", lambda *_a, **_kw: {"repaired": True})
        monkeypatch.setattr(
            _h,
            "inspect_project_doctor",
            lambda *_a, **_kw: SimpleNamespace(healthy=True, checks=(), to_dict=lambda: {"healthy": True}),
        )

        ctx_machine, _, _ = _cli_ctx(rt_root, tmp_path, yes=True, is_tty=True)
        args_machine = SimpleNamespace(path=None, fix=True)
        with pytest.raises(UsageError, match="Repair aborted"):
            _h._porcelain_doctor(args_machine, ctx_machine)
        assert asked[-1][1] is False

        ctx_proj, _, _ = _cli_ctx(rt_root, tmp_path, project_arg=str(proj_dir), yes=True, is_tty=True)
        args_proj = SimpleNamespace(path=None, fix=True)
        res_proj = _h._porcelain_doctor(args_proj, ctx_proj)
        assert res_proj.exit_code == 0
        assert asked[-1][1] is True


# ---------------------------------------------------------------------------
# A2 #12: finite logs must NOT silently truncate logs > 64 KiB
# ---------------------------------------------------------------------------


def test_finite_stream_task_logs_reads_over_64kib_from_byte_zero(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj"
    shared_root = _init_project(proj_dir)
    tid = _k.TaskId("nt6prjsa14j5")
    aid = _k.AttemptId(task_id=tid, attempt_number=1)
    log_path = _p.ProjectLayout(shared_root).attempt_log_file(tid, aid)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"HEADER-0000\n" + (b"x" * 90_000) + b"\nFOOTER-9999\n"
    log_path.write_bytes(payload)

    facade = QueryFacade(None, shared_root=shared_root, process_wide_guard=False)
    orig_read_range = _wl.read_task_log_range
    try:
        _wl.read_task_log_range = lambda *_a, **_kw: SimpleNamespace(attempt_id=aid.value, reason=None)  # type: ignore[assignment]
        out = io.BytesIO()
        err = io.StringIO()
        written = _wl.stream_task_logs(
            tid,
            shared_root=shared_root,
            stdout_stream=out,
            stderr_stream=err,
            follow=False,
            facade=facade,
        )
    finally:
        _wl.read_task_log_range = orig_read_range

    assert written == len(payload)
    assert out.getvalue() == payload


# ---------------------------------------------------------------------------
# A2 #13: logs -f / --follow-retries lifecycle & missing terminal log
# ---------------------------------------------------------------------------


def test_logs_follow_waits_for_queued_first_attempt_and_fails_on_missing_terminal_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj_dir = tmp_path / "proj"
    shared_root = _init_project(proj_dir)
    tid = _k.TaskId("nt6prjsa14j5")
    aid = _k.AttemptId(task_id=tid, attempt_number=1)
    log_path = _p.ProjectLayout(shared_root).attempt_log_file(tid, aid)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_bytes(b"line1\nline2\n")

    facade = QueryFacade(None, shared_root=shared_root, process_wide_guard=False)

    # 1. Queued task (no attempt yet) under follow=True waits until attempt appears.
    range_calls = 0

    def _fake_range(*_a: Any, **_kw: Any) -> Any:
        nonlocal range_calls
        range_calls += 1
        if range_calls < 3:
            return SimpleNamespace(attempt_id=None, reason=_k.ReasonRef("task", "attempt_not_found"))
        return SimpleNamespace(attempt_id=aid.value, reason=None)

    phase_seq = iter(["running", "queued", "queued", "succeeded"])
    monkeypatch.setattr(_wl, "read_task_log_range", _fake_range)
    monkeypatch.setattr(
        _wl,
        "inspect_task",
        lambda *_a, **_kw: SimpleNamespace(
            phase=next(phase_seq, "succeeded"),
            current_attempt=None,
        ),
    )

    out = io.BytesIO()
    err = io.StringIO()
    written = _wl.stream_task_logs(
        tid,
        shared_root=shared_root,
        stdout_stream=out,
        stderr_stream=err,
        follow=True,
        poll_interval_seconds=0.0,
        facade=facade,
        sleep_fn=lambda _s: None,
    )
    assert range_calls >= 3
    assert written == len(b"line1\nline2\n")
    assert out.getvalue() == b"line1\nline2\n"

    # 2. Terminal attempt with permanently missing log under follow=True retries once then raises OperationalError.
    log_path.unlink()
    sleeps: list[float] = []
    monkeypatch.setattr(
        _wl, "read_task_log_range", lambda *_a, **_kw: SimpleNamespace(attempt_id=aid.value, reason=None)
    )
    monkeypatch.setattr(_wl, "inspect_task", lambda *_a, **_kw: SimpleNamespace(phase="failed"))

    with pytest.raises(OperationalError, match="unavailable") as exc_info:
        _wl.stream_task_logs(
            tid,
            shared_root=shared_root,
            stdout_stream=io.BytesIO(),
            stderr_stream=io.StringIO(),
            follow=True,
            poll_interval_seconds=0.01,
            facade=facade,
            sleep_fn=lambda s: sleeps.append(s),
        )
    assert exc_info.value.code == "log_not_found"
    assert len(sleeps) == 1


def test_logs_follow_retries_waits_across_terminal_and_reapplies_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt_root = tmp_path / "rt"
    _make_runtime(rt_root)
    proj_dir = tmp_path / "proj"
    shared_root = _init_project(proj_dir)
    tid = _k.TaskId("nt6prjsa14j5")
    att1 = _k.AttemptId(task_id=tid, attempt_number=1)
    att2 = _k.AttemptId(task_id=tid, attempt_number=2)

    layout = _p.ProjectLayout(shared_root)
    for aid, text in ((att1, b"a1-1\na1-2\na1-3\n"), (att2, b"a2-1\na2-2\na2-3\n")):
        lp = layout.attempt_log_file(tid, aid)
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_bytes(text)

    # First poll sees only att1 (terminal failed); second poll sees att2 (succeeded); third sees cleaned.
    list_calls = 0

    def _fake_list_attempts(*_a: Any, **_kw: Any) -> Any:
        nonlocal list_calls
        list_calls += 1
        items = [SimpleNamespace(attempt_id=att1.value, attempt_number=1, phase="failed", exit_code=1)]
        if list_calls >= 3:
            items.append(SimpleNamespace(attempt_id=att2.value, attempt_number=2, phase="succeeded", exit_code=0))
        return SimpleNamespace(
            task_id=tid.value,
            attempts=tuple(items),
            coverage=CoverageEnvelope(CoverageState.VERIFIED, _k.ProofVerdict.VERIFIED),
        )

    phase_calls = 0

    def _fake_inspect_current(*_a: Any, **_kw: Any) -> Any:
        nonlocal phase_calls
        phase_calls += 1
        if phase_calls < 4:
            return SimpleNamespace(phase="failed")
        return SimpleNamespace(phase="cleaned")

    stream_calls: list[tuple[str | None, int | None]] = []

    def _fake_stream(
        _tid: Any,
        *,
        stdout_stream: Any,
        attempt_id: Any = None,
        tail_lines: int | None = None,
        **_kw: Any,
    ) -> int:
        stream_calls.append((str(attempt_id), tail_lines))
        return 0

    monkeypatch.setattr(
        _h,
        "resolve_project_ctx",
        lambda *_a, **_kw: SimpleNamespace(shared_root=shared_root, project_id=_k.ProjectId("proj-1"), source="cli"),
    )
    monkeypatch.setattr(
        _h,
        "make_query_facade",
        lambda *_a, **_kw: QueryFacade(rt_root, shared_root=shared_root, process_wide_guard=False),
    )
    monkeypatch.setattr(_h, "_resolve_read_target", lambda *_a, **_kw: tid.value)
    monkeypatch.setattr(_h, "list_task_attempts", _fake_list_attempts)
    monkeypatch.setattr(_h, "inspect_current_task", _fake_inspect_current)
    monkeypatch.setattr(_h, "stream_task_logs", _fake_stream)
    monkeypatch.setattr(_h.time, "sleep", lambda _s: None)

    ctx, _, _ = _cli_ctx(rt_root, proj_dir, project_arg=str(proj_dir))
    args = SimpleNamespace(target=tid.value, attempt=None, interval="0.01", tail="2", follow=True, follow_retries=True)
    rc = _h._porcelain_logs(args, ctx)
    assert rc == 0
    assert stream_calls == [(att1.value, 2), (att2.value, 2)]


# ---------------------------------------------------------------------------
# A2 #14 & #15: wait attempt pinning, supersession (exit 5), & nonexistent ID
# ---------------------------------------------------------------------------


def test_wait_pins_attempt_and_returns_superseded_exit_5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj_dir = tmp_path / "proj"
    shared_root = _init_project(proj_dir)
    tid = _k.TaskId("nt6prjsa14j5")
    att1 = _k.AttemptId(task_id=tid, attempt_number=1)
    att2 = _k.AttemptId(task_id=tid, attempt_number=2)
    cov = CoverageEnvelope(CoverageState.VERIFIED, _k.ProofVerdict.VERIFIED)

    monkeypatch.setattr(
        _wl,
        "resolve_target",
        lambda *_a, **_kw: SimpleNamespace(task_ids=(tid,)),
    )
    # Poll 1: running att1; Poll 2: running att2 -> superseded!
    polls = iter(
        [
            SimpleNamespace(
                phase="running", current_attempt=SimpleNamespace(attempt_id=att1.value, exit_code=None), coverage=cov
            ),
            SimpleNamespace(
                phase="running", current_attempt=SimpleNamespace(attempt_id=att2.value, exit_code=None), coverage=cov
            ),
        ]
    )
    monkeypatch.setattr(_wl, "inspect_task", lambda *_a, **_kw: next(polls))

    res = _wl.wait_for_task(
        tid,
        shared_root=shared_root,
        use_isolation=False,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _s: None,
    )
    assert res.terminal is True
    assert res.phase == "superseded"
    assert res.attempt_id == att1.value
    assert _h._wait_item_exit_code(res) == 5


def test_wait_nonexistent_compact_task_id_fails_fast(tmp_path: Path) -> None:
    rt_root = tmp_path / "rt"
    _make_runtime(rt_root)
    proj_dir = tmp_path / "proj"
    shared_root = _init_project(proj_dir)
    ctx, _, _ = _cli_ctx(rt_root, proj_dir, project_arg=str(proj_dir))
    args = SimpleNamespace(targets=["0123456789ab"], group=None, timeout=None, interval="0.01")
    with pytest.raises(OperationalError) as exc_info:
        _h._porcelain_wait(args, ctx)
    assert exc_info.value.code == "task_not_found"

    # Isolated port returning task_missing="true" also terminates immediately.
    class _MissingPort:
        def execute(self, req: Any, *, timeout_seconds: float) -> _iso.PortEvent[Any]:
            return _iso.PortEvent(
                request_id=req.request_id,
                tx_id=req.tx_id,
                operation_kind=req.operation_kind,
                binding_key=req.binding_key,
                executor_epoch=_k.Epoch(1),
                registry_revision=req.registry_revision,
                authority_status=_k.AuthorityStatus.CURRENT,
                effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
                reason=None,
                payload=_iso.ObserveScopeStateResponsePayload(
                    scope_kind="attempt",
                    verdict=_k.ProofVerdict.VERIFIED,
                    summary_entries={"task_missing": "true"},
                ),
                worker_slot=None,
                latency_ms=1.0,
            )

    res = _wl.wait_for_task(
        "0123456789ab",
        shared_root=shared_root,
        runtime_root=rt_root,
        timeout_seconds=1.0,
        isolated_port=_MissingPort(),
    )
    assert res.terminal is True
    assert res.phase == "missing"


# ---------------------------------------------------------------------------
# A2 #19: status --check scope, Idle Job decoupling & JSON schema
# ---------------------------------------------------------------------------


def test_status_check_scope_and_json_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rt_root = tmp_path / "rt"
    paths = _make_runtime(rt_root)
    proj_dir = tmp_path / "proj"
    shared_root = _init_project(proj_dir)
    binding = _setup.register_project(
        rt_root, shared_root, enabled=False, machine_name="node-a", allow_volatile_for_test=True
    )

    healthy_view = SimpleNamespace(
        healthy=True,
        agent_running=True,
        lifecycle_state="ACTIVE",
        intake="ready",
        recovery={"state": "none", "required": False, "reasons": []},
        requires_action=False,
        roster_known=True,
        projects={
            "total": 2,
            "enabled": 1,
            "disabled": 1,
            "items": [
                {
                    "project_id": binding.project_id.value,
                    "shared_root": binding.shared_root,
                    "binding_generation": binding.binding_generation.value,
                    "enabled": False,
                },
            ],
        },
        issues=[],
        capabilities={},
        reasons=(),
        to_dict=lambda: {
            "healthy": True,
            "agent_running": True,
            "lifecycle_state": "ACTIVE",
            "machine_name": "node-a",
        },
    )
    res_view = SimpleNamespace(
        by_project_gpus={},
        by_project_cpus={},
        capacity_uncertain=False,
        backpressure_active=False,
    )
    monkeypatch.setattr(_h, "inspect_machine_status", lambda *_a, **_kw: healthy_view)
    monkeypatch.setattr(_h, "inspect_reservations", lambda *_a, **_kw: res_view)

    # Implicit cwd inside disabled project: machine scope -> check passes (exit 0)
    ctx_machine, _, _ = _cli_ctx(rt_root, proj_dir)
    out_machine = _h._porcelain_status(SimpleNamespace(check=True), ctx_machine)
    assert out_machine.exit_code == 0
    assert out_machine.payload["kind"] == "status"
    assert out_machine.payload["scope"] == "machine"
    assert out_machine.payload["check"] == {"passed": True, "reason": "ready", "scope": "machine"}

    # Explicit -p on disabled project: project scope -> check fails (exit 1)
    ctx_proj, _, _ = _cli_ctx(rt_root, proj_dir, project_arg=str(proj_dir))
    out_proj = _h._porcelain_status(SimpleNamespace(check=True), ctx_proj)
    assert out_proj.exit_code == 1
    assert out_proj.payload["kind"] == "status"
    assert out_proj.payload["scope"] == "project"
    assert out_proj.payload["check"] == {"passed": False, "reason": "project_disabled", "scope": "project"}
    assert paths.root.exists()


# ---------------------------------------------------------------------------
# A2 #20: doctor diagnostic resolver & legacy v1 reachability
# ---------------------------------------------------------------------------


def test_doctor_ignores_env_and_saved_and_reaches_legacy_v1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orig_machine_doc = _h.inspect_machine_doctor
    orig_proj_doc = _h.inspect_project_doctor
    monkeypatch.setattr(
        _h,
        "inspect_machine_doctor",
        lambda facade, **kw: orig_machine_doc(facade, allow_volatile_for_test=True, **kw),
    )
    monkeypatch.setattr(
        _h,
        "inspect_project_doctor",
        lambda facade, **kw: orig_proj_doc(facade, allow_volatile_for_test=True, **kw),
    )
    rt_root = tmp_path / "rt"
    _make_runtime(rt_root)
    valid_proj = tmp_path / "valid_proj"
    valid_shared = _init_project(valid_proj)
    legacy_proj = tmp_path / "legacy_proj"
    legacy_qexp = legacy_proj / ".qexp"
    legacy_qexp.mkdir(parents=True)
    schema_file = _p.ProjectLayout(legacy_qexp).schema_version_file
    schema_file.parent.mkdir(parents=True, exist_ok=True)
    schema_file.write_text(json.dumps({"schema": {"version": 1}}), encoding="utf-8")

    outside_cwd = tmp_path / "outside"
    outside_cwd.mkdir()

    # 1. QEXP_SHARED_ROOT and saved context must NOT be used by bare doctor.
    _cmd_ctx.save_context(rt_root, valid_shared)
    ctx_bare, _, _ = _cli_ctx(rt_root, outside_cwd, env={"QEXP_SHARED_ROOT": str(valid_shared)})
    out_bare = _h._porcelain_doctor(SimpleNamespace(path=None, fix=False), ctx_bare)
    assert "project" not in (out_bare.payload if isinstance(out_bare.payload, dict) else {})

    # 2. Explicit -p on legacy v1 project reaches unsupported_format guidance.
    ctx_legacy, _, _ = _cli_ctx(rt_root, outside_cwd, project_arg=str(legacy_proj))
    out_legacy = _h._porcelain_doctor(SimpleNamespace(path=None, fix=False), ctx_legacy)
    assert out_legacy.exit_code == 1
    assert out_legacy.payload["reason"] is not None
    assert out_legacy.payload["reason"]["code"] == "unsupported_project_format"

    # 3. Bare doctor inside legacy cwd does NOT swallow project error into machine-only success.
    ctx_cwd_legacy, _, _ = _cli_ctx(rt_root, legacy_proj)
    out_cwd_legacy = _h._porcelain_doctor(SimpleNamespace(path=None, fix=False), ctx_cwd_legacy)
    assert out_cwd_legacy.exit_code == 1
    assert out_cwd_legacy.payload["kind"] == "project_doctor"
    assert out_cwd_legacy.payload["healthy"] is False
    assert out_cwd_legacy.payload["reason"]["code"] == "unsupported_project_format"


# ---------------------------------------------------------------------------
# A2 #22: up registered selector resolution & bounded readiness timeout
# ---------------------------------------------------------------------------


def test_up_resolves_registered_id_and_basename_and_passes_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt_root = tmp_path / "rt"
    _make_runtime(rt_root)
    proj_dir = tmp_path / "my_unique_proj"
    shared_root = _init_project(proj_dir)
    binding = _setup.register_project(
        rt_root, shared_root, enabled=True, machine_name="node-a", allow_volatile_for_test=True
    )

    outside_cwd = tmp_path / "outside"
    outside_cwd.mkdir()

    # Both registered project_id and unique basename resolve to shared_root (no init_project).
    monkeypatch.chdir(outside_cwd)
    plan_by_id = _setup.plan_up(rt_root, binding.project_id.value, allow_volatile_for_test=True)
    assert plan_by_id.init_project is False
    assert plan_by_id.project.shared_root == shared_root

    plan_by_name = _setup.plan_up(rt_root, "my_unique_proj", allow_volatile_for_test=True)
    assert plan_by_name.init_project is False
    assert plan_by_name.project.shared_root == shared_root

    # _porcelain_up supplies a bounded timeout_seconds to execute_up.
    seen_timeouts: list[float | None] = []
    monkeypatch.setattr(
        _h,
        "plan_up",
        lambda *_a, **_kw: SimpleNamespace(
            init_project=False,
            register_project=False,
            steps=(),
            project=SimpleNamespace(project_id=binding.project_id, project_root=proj_dir, shared_root=shared_root),
        ),
    )

    def _fake_exec(*_a: Any, timeout_seconds: float | None = None, **_kw: Any) -> Any:
        seen_timeouts.append(timeout_seconds)
        return SimpleNamespace(outcome="ready", warnings=())

    monkeypatch.setattr(_h, "execute_up", _fake_exec)
    ctx, _, _ = _cli_ctx(rt_root, outside_cwd, yes=True)
    out = _h._porcelain_up(
        SimpleNamespace(path="my_unique_proj", up_machine=None, init=False, adopt_existing=False), ctx
    )
    assert out.exit_code == 0
    assert seen_timeouts == [5.0]


# ---------------------------------------------------------------------------
# R1 #2: stream_task_logs exits on attempt supersession/completion while task stays non-terminal
# ---------------------------------------------------------------------------


def test_logs_follow_retries_advances_immediately_across_attempt_transition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt_root = tmp_path / "rt"
    _make_runtime(rt_root)
    proj_dir = tmp_path / "proj"
    shared_root = _init_project(proj_dir)
    tid = _k.TaskId("nt6prjsa14j6")
    att1 = _k.AttemptId(task_id=tid, attempt_number=1)
    att2 = _k.AttemptId(task_id=tid, attempt_number=2)

    layout = _p.ProjectLayout(shared_root)
    lp1 = layout.attempt_log_file(tid, att1)
    lp1.parent.mkdir(parents=True, exist_ok=True)
    lp1.write_bytes(b"att1-line1\n")
    lp2 = layout.attempt_log_file(tid, att2)
    lp2.write_bytes(b"att2-line1\n")

    # Simulate att1 -> att2 transition while the task itself remains non-terminal ("running").
    inspect_calls = 0

    def _fake_inspect_task(*_a: Any, **_kw: Any) -> Any:
        nonlocal inspect_calls
        inspect_calls += 1
        if inspect_calls == 1:
            return SimpleNamespace(
                phase="running",
                current_attempt=SimpleNamespace(attempt_id=att1.value, phase="running"),
            )
        if inspect_calls == 2:
            # Attempt 1 superseded by attempt 2 while task stays non-terminal ("running").
            lp1.write_bytes(b"att1-line1\natt1-tail\n")
            return SimpleNamespace(
                phase="running",
                current_attempt=SimpleNamespace(attempt_id=att2.value, phase="running"),
            )
        return SimpleNamespace(
            phase="succeeded",
            current_attempt=SimpleNamespace(attempt_id=att2.value, phase="succeeded"),
        )

    list_calls = 0

    def _fake_list_attempts(*_a: Any, **_kw: Any) -> Any:
        nonlocal list_calls
        list_calls += 1
        items = [SimpleNamespace(attempt_id=att1.value, attempt_number=1, phase="failed", exit_code=1)]
        if list_calls >= 2:
            items.append(SimpleNamespace(attempt_id=att2.value, attempt_number=2, phase="succeeded", exit_code=0))
        return SimpleNamespace(
            task_id=tid.value,
            attempts=tuple(items),
            coverage=CoverageEnvelope(CoverageState.VERIFIED, _k.ProofVerdict.VERIFIED),
        )

    cur_calls = 0

    def _fake_inspect_current(*_a: Any, **_kw: Any) -> Any:
        nonlocal cur_calls
        cur_calls += 1
        if cur_calls < 3:
            return SimpleNamespace(phase="running")
        return SimpleNamespace(phase="cleaned")

    monkeypatch.setattr(_wl, "inspect_task", _fake_inspect_task)
    monkeypatch.setattr(_wl, "list_task_attempts", _fake_list_attempts)
    monkeypatch.setattr(
        _h,
        "resolve_project_ctx",
        lambda *_a, **_kw: SimpleNamespace(shared_root=shared_root, project_id=_k.ProjectId("proj-1"), source="cli"),
    )
    monkeypatch.setattr(
        _h,
        "make_query_facade",
        lambda *_a, **_kw: QueryFacade(rt_root, shared_root=shared_root, process_wide_guard=False),
    )
    monkeypatch.setattr(_h, "_resolve_read_target", lambda *_a, **_kw: tid.value)
    monkeypatch.setattr(_h, "list_task_attempts", _fake_list_attempts)
    monkeypatch.setattr(_h, "inspect_current_task", _fake_inspect_current)
    monkeypatch.setattr(_h.time, "sleep", lambda _s: None)

    ctx, out, _ = _cli_ctx(rt_root, proj_dir, project_arg=str(proj_dir))
    args = SimpleNamespace(target=tid.value, attempt=None, interval="0.01", tail=None, follow=True, follow_retries=True)
    rc = _h._porcelain_logs(args, ctx)
    assert rc == 0
    assert out.getvalue() == "att1-line1\natt1-tail\natt2-line1\n"
