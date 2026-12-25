"""Regression tests for Round-8 T3 audit fixes (fast use, agent readiness view, notify_set)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from qqtools.plugins.qexp.app.cli.output.registry import RenderContext
from qqtools.plugins.qexp.app.cli.output.views_health import render_agent_readiness
from qqtools.plugins.qexp.app.commands.machine_ctl import notify_set
from qqtools.plugins.qexp.app.commands.models import UsageError
from qqtools.plugins.qexp.entry import cli as entry_cli


def _render_ctx(*, details: bool = False) -> RenderContext:
    return RenderContext(color=False, unicode=False, terminal_width=120, details=details)


def _run_fast(argv: list[str], *, cwd: Path, runtime_root: Path) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = entry_cli.main(
        argv,
        runtime_root=runtime_root,
        stdout=out,
        stderr=err,
        cwd=cwd,
        env={"HOME": str(cwd)},
    )
    return rc, out.getvalue(), err.getvalue()


# ---------------------------------------------------------------------------
# T3-P1-1: qexp use --clear rejects project path without modifying context
# ---------------------------------------------------------------------------


def test_t3_p1_1_fast_use_clear_with_positional_path_rejected(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    ctx_file = rt / "cli" / "saved-context.json"
    ctx_file.parent.mkdir(parents=True)
    original = json.dumps(
        {
            "schema_version": 1,
            "shared_root": str(tmp_path / "existing" / ".qexp"),
            "project_id": None,
            "updated_at": "2026-12-25T00:00:00Z",
        }
    )
    ctx_file.write_text(original, encoding="utf-8")

    rc, out, _ = _run_fast(["use", "--clear", str(tmp_path / "proj"), "--json"], cwd=tmp_path, runtime_root=rt)

    assert rc == 2
    envelope = json.loads(out)
    assert envelope["ok"] is False
    assert envelope["error"]["code"] == "conflicting_flags"
    assert "--clear cannot be combined with a project path." in envelope["error"]["message"]
    assert ctx_file.exists()
    assert ctx_file.read_text(encoding="utf-8") == original


def test_t3_p1_1_fast_use_clear_with_project_flag_rejected(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    ctx_file = rt / "cli" / "saved-context.json"
    ctx_file.parent.mkdir(parents=True)
    ctx_file.write_text('{"schema_version":1}', encoding="utf-8")

    rc, out, _ = _run_fast(
        ["use", "--clear", "--project", str(tmp_path / "proj"), "--json"], cwd=tmp_path, runtime_root=rt
    )

    assert rc == 2
    envelope = json.loads(out)
    assert envelope["ok"] is False
    assert envelope["error"]["code"] == "conflicting_flags"
    assert ctx_file.exists()


# ---------------------------------------------------------------------------
# T3-P1-2: fast use symlink/traversal rejection & non-regular saved-context
# ---------------------------------------------------------------------------


def test_t3_p1_2_fast_use_rejects_symlink_before_dotdot_normalization(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    real_dir = tmp_path / "real_dir"
    real_proj = tmp_path / "real_proj"
    real_dir.mkdir()
    real_proj.mkdir()
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)

    rc, out, _ = _run_fast(["use", f"{sym_dir}/../real_proj", "--json"], cwd=tmp_path, runtime_root=rt)

    assert rc == 1
    envelope = json.loads(out)
    assert envelope["ok"] is False
    assert envelope["error"]["code"] == "invalid_project_path"
    assert "symlink" in envelope["error"]["message"].lower()


def test_t3_p1_2_fast_use_rejects_parent_traversal(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    real_dir = tmp_path / "real_dir"
    real_proj = tmp_path / "real_proj"
    real_dir.mkdir()
    real_proj.mkdir()

    rc, out, _ = _run_fast(["use", f"{real_dir}/../real_proj", "--json"], cwd=tmp_path, runtime_root=rt)

    assert rc == 1
    envelope = json.loads(out)
    assert envelope["ok"] is False
    assert envelope["error"]["code"] == "invalid_project_path"
    assert ".." in envelope["error"]["message"]


def test_t3_p1_2_fast_use_clear_rejects_non_regular_saved_context(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    ctx_file = rt / "cli" / "saved-context.json"
    ctx_file.parent.mkdir(parents=True)
    target = tmp_path / "target.json"
    target.write_text("{}", encoding="utf-8")
    ctx_file.symlink_to(target)

    rc, out, _ = _run_fast(["use", "--clear", "--json"], cwd=tmp_path, runtime_root=rt)

    assert rc == 1
    envelope = json.loads(out)
    assert envelope["ok"] is False
    assert envelope["error"]["code"] == "corrupt_saved_context"
    assert ctx_file.is_symlink()


# ---------------------------------------------------------------------------
# T3-P1-4: render_agent_readiness renders outcome, pid, detail, instance_id
# ---------------------------------------------------------------------------


def test_t3_p1_4_render_agent_readiness_shows_failure_fields() -> None:
    payload = {
        "ready": False,
        "outcome": "failed",
        "instance_id": "inst-abc123",
        "pid": 4242,
        "detail": "lock busy on runtime root",
        "runtime_root": "/tmp/rt",
        "projects": [],
    }
    compact = render_agent_readiness(payload, _render_ctx(details=False))
    assert "blocked" in compact
    assert "failed" in compact
    assert "4242" in compact
    assert "lock busy on runtime root" in compact
    assert "inst-abc123" not in compact

    verbose = render_agent_readiness(payload, _render_ctx(details=True))
    assert "inst-abc123" in verbose
    assert "/tmp/rt" in verbose


# ---------------------------------------------------------------------------
# T3-P1-3 item 2: notify_set wraps invalid webhook URL ValueError as UsageError
# ---------------------------------------------------------------------------


def test_t3_p1_3_notify_set_invalid_webhook_raises_usage_error(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    with pytest.raises(UsageError) as exc_info:
        notify_set(rt, webhook="http://not-https.example.com/hook", allow_volatile_for_test=True)
    assert exc_info.value.code == "invalid_webhook_url"
