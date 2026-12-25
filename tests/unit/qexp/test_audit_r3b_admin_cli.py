"""Regression tests for Round-3b admin CLI fixes (D02, D06, D01-light, D12)."""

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
from qqtools.plugins.qexp.app.cli.output.views_admin import render_clean
from qqtools.plugins.qexp.app.commands import admin_ops
from qqtools.plugins.qexp.app.commands.models import MountQualificationCommandResult, OperationalError, UsageError
from qqtools.plugins.qexp.kernel import MachineName, ProjectId
from qqtools.plugins.qexp.storage import LockKey

_PLAIN_120 = RenderContext(format="human", details=False, color=False, unicode=True, terminal_width=120, is_tty=False)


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
        project_id=ProjectId("proj-r3b-001"),
        source="explicit",
        machine_name=None,
    )


def _config_set_args(section: str, **overrides: object) -> argparse.Namespace:
    base: dict[str, object] = {
        "section": section,
        "interval_seconds": None,
        "timeout_seconds": None,
        "ttl_seconds": None,
        "renew_interval_seconds": None,
        "max_clock_skew_seconds": None,
        "clock_observation_max_age_seconds": None,
        "clock_provider_margin_seconds": None,
        "renewal_commit_margin_seconds": None,
        "clock_provider_priority": None,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


# ---------------------------------------------------------------------------
# D02: qualify_mount --force protects verified Class A certificates
# ---------------------------------------------------------------------------


def test_qualify_mount_refuses_unforced_simulation_over_class_a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_store = MagicMock()
    fake_store.reader.read_mount_qualification.return_value = SimpleNamespace(qualified=True)
    sim_mock = MagicMock()

    monkeypatch.setattr(admin_ops, "_control_root", lambda p: Path(p))
    monkeypatch.setattr(admin_ops, "ProjectStore", lambda *_a, **_kw: fake_store)
    monkeypatch.setattr(admin_ops, "run_single_host_qualification_sim", sim_mock)

    with pytest.raises(OperationalError) as exc_info:
        admin_ops.qualify_mount(tmp_path / "shared", machine_name=MachineName("node-a"))

    assert exc_info.value.code == "mount_qualification_protected"
    sim_mock.assert_not_called()
    fake_store.write_mount_qualification.assert_not_called()


def test_qualify_mount_refuses_concurrent_class_a_before_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_store = MagicMock()
    fake_store.locks.schema_key.return_value = LockKey("shared", 10, tmp_path / "shared" / "locks" / "schema.lock")
    fake_store.locks.project_config_key.return_value = LockKey(
        "shared", 69, tmp_path / "shared" / "locks" / "project-config.lock"
    )
    # First (pre-probe) check sees no cert; second (under Rank 69 lock) sees a verified Class A cert.
    fake_store.reader.read_mount_qualification.side_effect = [None, SimpleNamespace(qualified=True)]
    fake_report = SimpleNamespace(single_host_simulation=True, checks=(), failure_reasons=())
    fake_record = SimpleNamespace(
        qualified=False,
        report_digest=SimpleNamespace(value="sha256:" + "0" * 64),
        qualified_at="2026-12-24T00:00:00Z",
    )
    sim_mock = MagicMock(return_value=fake_report)

    monkeypatch.setattr(admin_ops, "_control_root", lambda p: Path(p))
    monkeypatch.setattr(admin_ops, "ProjectStore", lambda *_a, **_kw: fake_store)
    monkeypatch.setattr(admin_ops, "run_single_host_qualification_sim", sim_mock)
    monkeypatch.setattr(
        admin_ops.MountQualificationRecord,
        "from_report",
        classmethod(lambda cls, *_a, **_kw: fake_record),
    )

    with pytest.raises(OperationalError) as exc_info:
        admin_ops.qualify_mount(tmp_path / "shared", machine_name=MachineName("node-a"))

    assert exc_info.value.code == "mount_qualification_protected"
    fake_store.locks.acquire_specs.assert_called_once()
    fake_store.write_mount_qualification.assert_not_called()


def test_qualify_mount_allows_forced_simulation_over_class_a(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_store = MagicMock()
    fake_store.reader.read_mount_qualification.return_value = SimpleNamespace(qualified=True)
    fake_store.layout.mount_qualification_file = tmp_path / "shared" / "project" / "mount-qualification.json"
    fake_report = SimpleNamespace(single_host_simulation=True, checks=(), failure_reasons=())
    fake_record = SimpleNamespace(
        qualified=False,
        report_digest=SimpleNamespace(value="sha256:" + "0" * 64),
        qualified_at="2026-12-24T00:00:00Z",
    )
    sim_mock = MagicMock(return_value=fake_report)

    monkeypatch.setattr(admin_ops, "_control_root", lambda p: Path(p))
    monkeypatch.setattr(admin_ops, "ProjectStore", lambda *_a, **_kw: fake_store)
    monkeypatch.setattr(admin_ops, "run_single_host_qualification_sim", sim_mock)
    monkeypatch.setattr(
        admin_ops.MountQualificationRecord,
        "from_report",
        classmethod(lambda cls, *_a, **_kw: fake_record),
    )

    res = admin_ops.qualify_mount(tmp_path / "shared", machine_name=MachineName("node-a"), force=True)

    assert res.qualified is False
    assert res.qualification_class == "single_host_simulation"
    sim_mock.assert_called_once()
    fake_store.write_mount_qualification.assert_called_once()


@pytest.mark.parametrize("force", [False, True])
def test_admin_qualify_mount_handler_forwards_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force: bool
) -> None:
    captured: dict[str, object] = {}

    def fake_qualify(*_args: object, **kwargs: object) -> MountQualificationCommandResult:
        captured.update(kwargs)
        return MountQualificationCommandResult(
            shared_root=str(tmp_path / "proj" / ".qexp"),
            qualification_class="single_host_simulation",
            qualified=False,
            report_path=str(tmp_path / "proj" / ".qexp" / "project" / "mount-qualification.json"),
            checks=(),
            warnings=(),
            summary="recorded",
        )

    monkeypatch.setattr(h, "resolve_project_ctx", lambda *_a, **_kw: _make_proj(tmp_path))
    monkeypatch.setattr(h, "qualify_mount", fake_qualify)

    args = argparse.Namespace(
        mode="single_host_simulation",
        role=None,
        probe_run_id=None,
        rounds=4,
        barrier_timeout=5.0,
        force=force,
    )
    out = h._admin_qualify_mount(args, _make_ctx(tmp_path, project_arg=str(tmp_path / "proj")))

    assert captured["force"] is force
    if force:
        assert isinstance(out.payload, dict) and out.payload["forced"] is True
    else:
        assert isinstance(out.payload, MountQualificationCommandResult)


# ---------------------------------------------------------------------------
# D06: _config_set rejects cross-section flags and empty updates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("section", "overrides"),
    [
        ("progress", {"ttl_seconds": 120}),
        ("progress", {"timeout_seconds": 10.0}),
        ("launch-handoff", {"interval_seconds": 2.0}),
        ("launch_handoff", {"clock_provider_priority": "chrony"}),
        ("lease", {"interval_seconds": 1.0}),
        ("lease", {"timeout_seconds": 30.0}),
    ],
)
def test_config_set_rejects_cross_section_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, section: str, overrides: dict[str, object]
) -> None:
    set_mock = MagicMock()
    monkeypatch.setattr(h, "resolve_project_ctx", lambda *_a, **_kw: _make_proj(tmp_path))
    monkeypatch.setattr(h, "set_project_config", set_mock)

    with pytest.raises(UsageError) as exc_info:
        h._config_set(_config_set_args(section, **overrides), _make_ctx(tmp_path))

    assert exc_info.value.code == "invalid_config_option"
    set_mock.assert_not_called()


@pytest.mark.parametrize(
    ("section", "overrides", "expected_code"),
    [
        ("progress", {}, "empty_config_update"),
        ("launch-handoff", {}, "empty_config_update"),
        ("lease", {}, "empty_config_update"),
        ("lease", {"clock_provider_priority": " , "}, "invalid_clock_provider_priority"),
    ],
)
def test_config_set_rejects_empty_update(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    section: str,
    overrides: dict[str, object],
    expected_code: str,
) -> None:
    set_mock = MagicMock()
    monkeypatch.setattr(h, "resolve_project_ctx", lambda *_a, **_kw: _make_proj(tmp_path))
    monkeypatch.setattr(h, "set_project_config", set_mock)

    with pytest.raises(UsageError) as exc_info:
        h._config_set(_config_set_args(section, **overrides), _make_ctx(tmp_path))

    assert exc_info.value.code == expected_code
    set_mock.assert_not_called()


def test_config_set_accepts_valid_section_option(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    set_mock = MagicMock(return_value={"section": "progress"})
    monkeypatch.setattr(h, "resolve_project_ctx", lambda *_a, **_kw: _make_proj(tmp_path))
    monkeypatch.setattr(h, "set_project_config", set_mock)

    out = h._config_set(_config_set_args("progress", interval_seconds=2.5), _make_ctx(tmp_path))

    assert out.exit_code == 0
    set_mock.assert_called_once()
    assert set_mock.call_args.args[2] == {"sample_interval_seconds": 2.5}


# ---------------------------------------------------------------------------
# D01 light: audit_repair_project surfaces blocked when healthy=False
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("healthy", "incomplete", "expect_blocked", "expected_msg"),
    [
        (False, False, True, "Repair blocked."),
        (False, True, False, "Repair incomplete; rerun to continue."),
        (True, False, False, "Repair complete."),
    ],
)
def test_audit_repair_project_handles_truncated_blocking_findings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    healthy: bool,
    incomplete: bool,
    expect_blocked: bool,
    expected_msg: str,
) -> None:
    fake_store = MagicMock()
    fake_store.layout.shared_root = tmp_path / "shared"
    fake_store.layout.obligations_dir = tmp_path / "shared" / "obligations"
    fake_store.reader.read_project_identity.return_value = SimpleNamespace(project_id=ProjectId("proj-r3b-001"))

    fake_report = SimpleNamespace(
        incomplete=incomplete,
        healthy=healthy,
        next_cursor="cur-1" if incomplete else None,
        phases_completed=("tasks",),
        findings=(),
    )
    fake_coord = MagicMock()
    fake_coord.advance.return_value = fake_report

    monkeypatch.setattr(admin_ops, "_control_root", lambda p: Path(p))
    monkeypatch.setattr(admin_ops, "ProjectStore", lambda *_a, **_kw: fake_store)
    monkeypatch.setattr(admin_ops, "FullAuditCoordinator", lambda **_kw: fake_coord)
    monkeypatch.setattr(admin_ops, "RunnerContext", lambda **kw: SimpleNamespace(**kw))

    res = admin_ops.audit_repair_project(tmp_path / "shared", machine_name=MachineName("node-a"))

    assert res["healthy"] is healthy
    assert res["message"] == expected_msg
    if expect_blocked:
        assert res["blocked_count"] >= 1
        assert len(res["blocked"]) >= 1
    else:
        assert res["blocked_count"] == 0
        assert res["blocked"] == []


# ---------------------------------------------------------------------------
# D12: render_clean dry-run suppresses eligible tasks when coverage unverified
# ---------------------------------------------------------------------------


def test_render_clean_dry_run_unverified_suppresses_eligible_tasks() -> None:
    rendered = render_clean(
        {
            "dry_run": True,
            "shared_root": "/tmp/shared",
            "coverage_state": "unverified",
            "candidates": ["t1", "t2"],
            "eligible_task_ids": ["t1"],
            "blocked_task_ids": [],
            "skipped": {},
        },
        _PLAIN_120,
    )

    assert "0 eligible, 0 blocked" in rendered
    assert "eligible  t1" not in rendered
    assert "eligible  t2" not in rendered
    assert "unverified" in rendered


def test_render_clean_dry_run_verified_prefers_explicit_eligible_task_ids() -> None:
    rendered = render_clean(
        {
            "dry_run": True,
            "shared_root": "/tmp/shared",
            "coverage_state": "verified",
            "candidates": ["t1", "t2", "t3"],
            "eligible_task_ids": ["t2"],
            "blocked_task_ids": ["t1"],
            "skipped": {},
        },
        _PLAIN_120,
    )

    assert "1 eligible, 1 blocked" in rendered
    assert "eligible  t2" in rendered
    assert "eligible  t3" not in rendered
