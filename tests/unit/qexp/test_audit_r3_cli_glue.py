"""Regression tests for Round-3 CLI management/admin glue fixes."""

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
from qqtools.plugins.qexp.app.cli.output.views_health import render_agent_readiness
from qqtools.plugins.qexp.app.commands.models import OperationalError
from qqtools.plugins.qexp.kernel import ProjectId, ReasonRef


def _make_ctx(tmp_path: Path, *, project_arg: str | None = None) -> CliRuntimeContext:
    return CliRuntimeContext(
        runtime_root=tmp_path / "rt",
        expected_machine=None,
        project_arg=project_arg,
        output_format="human",
        details=False,
        quiet=False,
        yes=True,
        no_input=True,
        color=False,
        unicode=True,
        terminal_width=120,
        is_tty=False,
        stdin=SimpleNamespace(read=lambda: ""),  # type: ignore[arg-type]
        stdout=SimpleNamespace(write=lambda _s: 0),  # type: ignore[arg-type]
        stderr=SimpleNamespace(write=lambda _s: 0),  # type: ignore[arg-type]
        cwd=tmp_path,
        env={"X": "1"},
    )


def _make_proj(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        project_root=tmp_path / "proj",
        shared_root=tmp_path / "proj" / ".qexp",
        project_id=ProjectId("proj-r3-001"),
        source="explicit",
    )


# ---------------------------------------------------------------------------
# B-7: _project_drain
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("outcome", "expected_exit"),
    [
        ("drained", 0),
        ("partial", 2),
        ("timed_out", 2),
        ("failed", 1),
    ],
)
def test_project_drain_requires_disabled_and_maps_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str, expected_exit: int
) -> None:
    captured: dict[str, object] = {}

    def fake_drain(rt_root: object, path: object, **kwargs: object) -> SimpleNamespace:
        captured["rt_root"] = rt_root
        captured["path"] = path
        captured.update(kwargs)
        return SimpleNamespace(outcome=outcome, warnings=(), to_dict=lambda: {"outcome": outcome})

    monkeypatch.setattr(h, "drain_project", fake_drain)
    args = argparse.Namespace(path=str(tmp_path / "proj"), wait=True, timeout=15.0)
    out = h._project_drain(args, _make_ctx(tmp_path))

    assert captured["require_disabled"] is True
    assert captured["wait"] is True
    assert captured["timeout_seconds"] == 15.0
    assert out.exit_code == expected_exit
    assert out.payload == {"action": "drain", "result": {"outcome": outcome}}


def test_project_drain_propagates_binding_still_enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_drain(*_a: object, **_kw: object) -> None:
        raise OperationalError("still enabled", code="binding_still_enabled")

    monkeypatch.setattr(h, "drain_project", fake_drain)
    with pytest.raises(OperationalError) as exc_info:
        h._project_drain(argparse.Namespace(path=str(tmp_path / "proj"), wait=False, timeout=None), _make_ctx(tmp_path))
    assert exc_info.value.code == "binding_still_enabled"


# ---------------------------------------------------------------------------
# B-6: _project_enable / _project_disable
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn", "expected_enabled", "status", "expected_exit"),
    [
        (h._project_enable, True, "committed", 0),
        (h._project_enable, True, "partially_committed", 1),
        (h._project_enable, True, "not_committed", 1),
        (h._project_disable, False, "committed", 0),
        (h._project_disable, False, "partially_committed", 1),
        (h._project_disable, False, "not_committed", 1),
    ],
)
def test_project_enable_disable_uses_4state_outcome_and_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fn: object,
    expected_enabled: bool,
    status: str,
    expected_exit: int,
) -> None:
    calls: list[tuple[object, object, bool, object]] = []
    outcome = {
        "action": "project_enabled" if expected_enabled else "project_disabled",
        "status": status,
        "requested_enabled": expected_enabled,
        "effective_enabled": expected_enabled,
    }

    def fake_set(rt_root: object, selector: object, enabled: bool, *, env: object = None) -> dict[str, object]:
        calls.append((rt_root, selector, enabled, env))
        return outcome

    monkeypatch.setattr(h, "set_project_enabled_outcome", fake_set)
    ctx = _make_ctx(tmp_path)
    out = fn(argparse.Namespace(selector="proj-r3-001"), ctx)  # type: ignore[operator]

    assert len(calls) == 1
    assert calls[0][1] == "proj-r3-001"
    assert calls[0][2] is expected_enabled
    assert calls[0][3] == ctx.env
    assert out.payload == outcome
    assert out.exit_code == expected_exit


# ---------------------------------------------------------------------------
# A-8: _group_worker_remove
# ---------------------------------------------------------------------------


def test_group_worker_remove_passes_runtime_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = _make_proj(tmp_path)
    rt_root = tmp_path / "rt"
    captured: dict[str, object] = {}

    def fake_remove(*args: object, **kwargs: object) -> dict[str, object]:
        captured["args"] = args
        captured.update(kwargs)
        return {"group": "g1"}

    monkeypatch.setattr(h, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(h, "resolve_runtime_root", lambda _ctx: rt_root)
    monkeypatch.setattr(h, "remove_group_worker", fake_remove)

    args = argparse.Namespace(group_name="g1", worker_machine="gpu-1", all=True)
    out = h._group_worker_remove(args, _make_ctx(tmp_path))

    assert out.exit_code == 0
    assert captured["runtime_root"] == rt_root
    assert captured["terminate_running"] is True


# ---------------------------------------------------------------------------
# B-3: _agent_start readiness via TelemetryReader
# ---------------------------------------------------------------------------


def _binding(pid: str, enabled: bool, shared_root: str = "/shared") -> SimpleNamespace:
    return SimpleNamespace(project_id=ProjectId(pid), shared_root=shared_root, enabled=enabled)


def _status(
    *,
    instance_id: str | None = "inst-1",
    telemetry_coverage: str = "complete",
    sample_seq: int | None = 5,
    overflow_count: int = 0,
    reasons: tuple[ReasonRef, ...] = (),
) -> SimpleNamespace:
    return SimpleNamespace(
        instance_id=instance_id,
        telemetry_coverage=telemetry_coverage,
        sample_seq=sample_seq,
        overflow_count=overflow_count,
        reasons=reasons,
    )


def _diag(
    items: tuple[dict[str, object], ...] = (),
    *,
    telemetry_coverage: str = "complete",
    next_cursor: str | None = None,
    overflow_count: int = 0,
    full_rescan_required: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        items=items,
        telemetry_coverage=telemetry_coverage,
        next_cursor=next_cursor,
        overflow_count=overflow_count,
        full_rescan_required=full_rescan_required,
    )


def test_agent_start_readiness_states(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = _make_ctx(tmp_path)
    monkeypatch.setattr(h, "resolve_runtime_root", lambda _ctx: tmp_path / "rt")
    monkeypatch.setattr(h, "resolve_machine_paths", lambda _ctx: SimpleNamespace(root=tmp_path / "rt"))
    monkeypatch.setattr(h, "make_query_facade", lambda *_a, **_kw: MagicMock())

    bindings = [
        _binding("proj-disabled", False, "/d"),
        _binding("proj-healthy", True, "/h"),
        _binding("proj-direct-fault", True, "/f1"),
        _binding("proj-detail-fault", True, "/f2"),
        _binding("proj-subject-fault", True, "/f3"),
    ]

    class FakeRegistry:
        def __init__(self, _paths: object) -> None:
            pass

        def load_snapshot(self) -> SimpleNamespace:
            return SimpleNamespace(bindings=bindings)

    monkeypatch.setattr(h, "ProjectRegistry", FakeRegistry)
    monkeypatch.setattr(
        h,
        "start_local_agent",
        lambda *_a, **_kw: SimpleNamespace(outcome="started", instance_id="inst-1", pid=123, detail="ok"),
    )

    # 1. Telemetry matched & complete with project-specific active faults and conflicting project_id vs subject_key.
    monkeypatch.setattr(h, "inspect_agent_status", lambda *_a, **_kw: _status())
    monkeypatch.setattr(
        h,
        "inspect_diagnostics",
        lambda *_a, **_kw: _diag(
            (
                {"project_id": "proj-direct-fault", "subject_key": "proj-healthy:worker-9", "code": "fault_direct"},
                {"details": {"project_id": "proj-detail-fault"}, "code": "fault_detail"},
                {"subject_key": "proj-subject-fault:worker-1", "code": "fault_subject"},
            )
        ),
    )
    out = h._agent_start(argparse.Namespace(timeout=10.0), ctx)
    by_pid = {p["project_id"]: p for p in out.payload["projects"]}
    assert by_pid["proj-disabled"] == {
        "project_id": "proj-disabled",
        "shared_root": "/d",
        "state": "disabled",
        "write_eligible": False,
        "reason": None,
    }
    # Conflicting subject_key on fault_direct must NOT taint proj-healthy.
    assert by_pid["proj-healthy"]["write_eligible"] is True
    assert by_pid["proj-healthy"]["reason"] is None
    assert by_pid["proj-direct-fault"]["write_eligible"] is False
    assert by_pid["proj-direct-fault"]["reason"] == "fault_direct"
    assert by_pid["proj-detail-fault"]["write_eligible"] is False
    assert by_pid["proj-detail-fault"]["reason"] == "fault_detail"
    assert by_pid["proj-subject-fault"]["write_eligible"] is False
    assert by_pid["proj-subject-fault"]["reason"] == "fault_subject"

    # 2. Telemetry unobserved (sample_seq is None).
    monkeypatch.setattr(
        h, "inspect_agent_status", lambda *_a, **_kw: _status(telemetry_coverage="unavailable", sample_seq=None)
    )
    out_unobs = h._agent_start(argparse.Namespace(timeout=10.0), ctx)
    by_pid_unobs = {p["project_id"]: p for p in out_unobs.payload["projects"]}
    assert by_pid_unobs["proj-healthy"]["write_eligible"] is None
    assert by_pid_unobs["proj-healthy"]["reason"] == "telemetry_unobserved"
    rendered = render_agent_readiness(
        out_unobs.payload, RenderContext(color=False, unicode=False, terminal_width=120, details=False)
    )
    assert "proj-healthy" in rendered

    # 3. Partial telemetry coverage: observed fault still False, clean project None/telemetry_partial.
    monkeypatch.setattr(h, "inspect_agent_status", lambda *_a, **_kw: _status(telemetry_coverage="partial"))
    monkeypatch.setattr(
        h, "inspect_diagnostics", lambda *_a, **_kw: _diag(({"project_id": "proj-direct-fault", "code": "fault_p"},))
    )
    out_partial = h._agent_start(argparse.Namespace(timeout=10.0), ctx)
    by_pid_partial = {p["project_id"]: p for p in out_partial.payload["projects"]}
    assert by_pid_partial["proj-direct-fault"]["write_eligible"] is False
    assert by_pid_partial["proj-direct-fault"]["reason"] == "fault_p"
    assert by_pid_partial["proj-healthy"]["write_eligible"] is None
    assert by_pid_partial["proj-healthy"]["reason"] == "telemetry_partial"

    # 4. Truncated (next_cursor) and overflowed diagnostics -> None/diagnostics_incomplete.
    monkeypatch.setattr(h, "inspect_agent_status", lambda *_a, **_kw: _status())
    monkeypatch.setattr(h, "inspect_diagnostics", lambda *_a, **_kw: _diag(next_cursor="128"))
    out_trunc = h._agent_start(argparse.Namespace(timeout=10.0), ctx)
    assert {p["project_id"]: p for p in out_trunc.payload["projects"]}["proj-healthy"]["write_eligible"] is None
    assert {p["project_id"]: p for p in out_trunc.payload["projects"]}["proj-healthy"][
        "reason"
    ] == "diagnostics_incomplete"

    monkeypatch.setattr(h, "inspect_diagnostics", lambda *_a, **_kw: _diag(overflow_count=1))
    out_ovf = h._agent_start(argparse.Namespace(timeout=10.0), ctx)
    assert {p["project_id"]: p for p in out_ovf.payload["projects"]}["proj-healthy"]["write_eligible"] is None
    assert {p["project_id"]: p for p in out_ovf.payload["projects"]}["proj-healthy"][
        "reason"
    ] == "diagnostics_incomplete"

    # 5. res.instance_id is None -> conservatively unobserved.
    monkeypatch.setattr(
        h,
        "start_local_agent",
        lambda *_a, **_kw: SimpleNamespace(outcome="started", instance_id=None, pid=123, detail="ok"),
    )
    monkeypatch.setattr(h, "inspect_diagnostics", lambda *_a, **_kw: _diag())
    out_noid = h._agent_start(argparse.Namespace(timeout=10.0), ctx)
    assert {p["project_id"]: p for p in out_noid.payload["projects"]}["proj-healthy"]["write_eligible"] is None
    assert {p["project_id"]: p for p in out_noid.payload["projects"]}["proj-healthy"][
        "reason"
    ] == "telemetry_unobserved"

    # 6. Differing status.instance_id without explicit reason (and preserved even if inspect_diagnostics raises).
    def boom(*_a: object, **_kw: object) -> None:
        raise OperationalError("cannot read", code="io_error")

    monkeypatch.setattr(
        h,
        "start_local_agent",
        lambda *_a, **_kw: SimpleNamespace(outcome="started", instance_id="inst-1", pid=123, detail="ok"),
    )
    monkeypatch.setattr(h, "inspect_agent_status", lambda *_a, **_kw: _status(instance_id="inst-old"))
    monkeypatch.setattr(h, "inspect_diagnostics", boom)
    out_mismatch = h._agent_start(argparse.Namespace(timeout=10.0), ctx)
    by_pid_mismatch = {p["project_id"]: p for p in out_mismatch.payload["projects"]}
    assert by_pid_mismatch["proj-healthy"]["write_eligible"] is None
    assert by_pid_mismatch["proj-healthy"]["reason"] == "telemetry_instance_mismatch"

    # 7. Diagnostics read raises on matched instance -> conservatively diagnostics_incomplete.
    monkeypatch.setattr(h, "inspect_agent_status", lambda *_a, **_kw: _status())
    out_err = h._agent_start(argparse.Namespace(timeout=10.0), ctx)
    by_pid_err = {p["project_id"]: p for p in out_err.payload["projects"]}
    assert by_pid_err["proj-healthy"]["write_eligible"] is None
    assert by_pid_err["proj-healthy"]["reason"] == "diagnostics_incomplete"

    # 8. Agent start failed -> enabled bindings marked not eligible with outcome.
    monkeypatch.setattr(
        h,
        "start_local_agent",
        lambda *_a, **_kw: SimpleNamespace(outcome="failed", instance_id=None, pid=None, detail="boom"),
    )
    out_fail = h._agent_start(argparse.Namespace(timeout=10.0), ctx)
    assert out_fail.exit_code == 1
    by_pid_fail = {p["project_id"]: p for p in out_fail.payload["projects"]}
    assert by_pid_fail["proj-disabled"]["write_eligible"] is False
    assert by_pid_fail["proj-disabled"]["reason"] is None
    assert by_pid_fail["proj-healthy"]["write_eligible"] is False
    assert by_pid_fail["proj-healthy"]["reason"] == "failed"


# ---------------------------------------------------------------------------
# B-10: _agent_diag_active / _agent_diag_history filter pass-through
# ---------------------------------------------------------------------------


def test_agent_diag_forwards_filters_and_removes_dead_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert not hasattr(h, "_filter_diag_items")
    captured: list[dict[str, object]] = []
    expected_payload = {"mode": "active", "items": [{"code": "boom"}], "next_cursor": None}

    def fake_inspect(_facade: object, **kwargs: object) -> SimpleNamespace:
        captured.append(dict(kwargs))
        return SimpleNamespace(to_dict=lambda: expected_payload)

    monkeypatch.setattr(h, "make_query_facade", lambda *_a, **_kw: MagicMock())
    monkeypatch.setattr(h, "inspect_diagnostics", fake_inspect)

    active_args = argparse.Namespace(limit=10, project_id="p1", reason="r1", producer="prod1", scope="s1")
    out_active = h._agent_diag_active(active_args, _make_ctx(tmp_path))
    assert out_active.payload == expected_payload
    assert captured[0]["mode"] == "active"
    assert captured[0]["limit"] == 10
    assert captured[0]["project_id"] == "p1"
    assert captured[0]["reason"] == "r1"
    assert captured[0]["producer"] == "prod1"
    assert captured[0]["scope"] == "s1"

    hist_args = argparse.Namespace(limit=5, cursor="2", project_id="p2", reason="r2", producer="prod2", scope="s2")
    out_hist = h._agent_diag_history(hist_args, _make_ctx(tmp_path))
    assert out_hist.payload == expected_payload
    assert captured[1]["mode"] == "history"
    assert captured[1]["limit"] == 5
    assert captured[1]["cursor"] == "2"
    assert captured[1]["project_id"] == "p2"
    assert captured[1]["reason"] == "r2"
    assert captured[1]["producer"] == "prod2"
    assert captured[1]["scope"] == "s2"
