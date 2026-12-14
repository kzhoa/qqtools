"""Integration tests for the `qexp queue` CLI surface and `--watch` loop."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from qqtools.plugins.qexp.agent.config import initialize_agent_config
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_admin import register_project
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import initialize_shared_root
from qqtools.plugins.qexp.machine_state import _write_machine_snapshots_locked
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.submission import submit_specs


def _init_project_with_machine(
    project_root: Path,
    runtime_root: Path,
    machine_name: str = "g1",
) -> RootConfig:
    project_root.mkdir(parents=True, exist_ok=True)
    runtime_root.mkdir(parents=True, exist_ok=True)
    shared_root = project_root / ".qexp"
    initialize_shared_root(RootConfig.from_canonical_paths(shared_root, project_root, machine_name, runtime_root))
    runtime = MachineRuntime(runtime_root)
    initialize_agent_config(runtime, machine_name)
    register_project(runtime, shared_root, machine_name)
    cfg = RootConfig.from_canonical_paths(shared_root, project_root, machine_name, runtime_root)
    _write_machine_snapshots_locked(
        cfg,
        instance_id="inst-g1",
        pid=4321,
        agent_mode="daemon",
        observed_state="running",
        active_attempt_ids=[],
        visible_gpu_ids=[0, 1, 2, 3],
        reserved_gpu_ids=[0, 1],
        heartbeat_interval_seconds=10.0,
        started_at=utc_now(),
        idle_since_at=None,
        reservation_summaries=[],
        gpu_policy={},
        observed_at=utc_now(),
    )
    return cfg


@pytest.mark.parametrize(
    "argv",
    [
        ["queue", "--watch", "--json"],
        ["queue", "--watch", "--format", "json"],
        ["queue", "--watch", "--interval", "0"],
        ["queue", "--interval", "2"],
    ],
)
def test_queue_invalid_cli_combinations_exit_two_before_domain_work(argv: list[str], capsys) -> None:
    code = main(argv)
    assert code == 2
    captured = capsys.readouterr()
    if "--json" in argv or "json" in argv:
        err_payload = json.loads(captured.out)
        assert err_payload["error"]["code"] == "invalid_argument"
    else:
        assert captured.out == ""
        assert captured.err


def test_queue_cli_empty_project_human_and_json(tmp_path: Path, capsys) -> None:
    proj = tmp_path / "empty proj"
    proj.mkdir()
    shared = proj / ".qexp"
    initialize_shared_root(RootConfig.from_canonical_paths(shared, proj, "init", tmp_path / "rt"))

    code = main(["queue", "-p", str(proj)])
    assert code == 0
    out = capsys.readouterr().out
    assert "No registered machines in this Project." in out
    assert "Next:" in out
    assert "'empty proj'" in out or "empty proj" in out

    code_json = main(["queue", "-p", str(proj), "--json"])
    assert code_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == 1
    assert payload["scheduling_model"] == "ranked_queue_v1"
    assert payload["completeness"] == "complete"
    assert payload["summary"]["machine_count"] == 0


def test_queue_cli_details_json_invariance_and_unknown_filters(tmp_path: Path, capsys) -> None:
    proj = tmp_path / "my project"
    rt = tmp_path / "rt"
    cfg = _init_project_with_machine(proj, rt, "g1")
    submit_specs(
        cfg,
        [{"name": "compile", "command": ["python", "train.py"], "requested_gpus": 4, "home_machine": "g1"}],
    )

    fixed_now = "2026-12-13T01:45:00Z"
    with mock.patch("qqtools.plugins.qexp.commands.queue_view.utc_now", return_value=fixed_now):
        with mock.patch(
            "qqtools.plugins.qexp.commands.queue_view.QueueObservationBudget.elapsed_ms",
            new_callable=mock.PropertyMock,
            return_value=5,
        ):
            assert main(["queue", "-p", str(proj), "--json"]) == 0
            raw_default = capsys.readouterr().out
            assert main(["queue", "-p", str(proj), "--details", "--json"]) == 0
            raw_details = capsys.readouterr().out
    assert raw_default == raw_details
    data = json.loads(raw_default)
    assert data["summary"]["queued_tasks"] == 1
    # Path with spaces is shlex-quoted in next_actions
    assert f"'{proj}'" in data["next_actions"][0]

    # Unknown --worker exits 1 and lists registered workers
    assert main(["queue", "-p", str(proj), "--worker", "g99"]) == 1
    err_w = capsys.readouterr().err
    assert "g1" in err_w

    # Unknown --group exits 1
    assert main(["queue", "-p", str(proj), "--group", "nonexistent"]) == 1
    assert capsys.readouterr().err


def test_queue_cli_unsupported_scheduling_model_exits_one(tmp_path: Path, capsys) -> None:
    proj = tmp_path / "future-proj"
    rt = tmp_path / "rt"
    cfg = _init_project_with_machine(proj, rt, "g1")
    schema_path = cfg.shared_root / "schema" / "version.json"
    schema_doc = json.loads(schema_path.read_text(encoding="utf-8"))
    schema_doc["schema"]["required_capabilities"] = ["fork_z_v9"]
    atomic_replace(schema_path, schema_doc)

    code_json = main(["queue", "-p", str(proj), "--json"])
    assert code_json == 2
    payload = json.loads(capsys.readouterr().out)
    assert "error" in payload
    assert "fork_z_v9" in payload["error"]["message"]

    code_human = main(["queue", "-p", str(proj)])
    assert code_human == 2
    captured = capsys.readouterr()
    assert "fork_z_v9" in captured.err


def test_queue_watch_non_tty_frames_stale_on_error_and_keyboard_interrupt(tmp_path: Path, capsys) -> None:
    proj = tmp_path / "watch-proj"
    rt = tmp_path / "rt"
    _init_project_with_machine(proj, rt, "g1")

    from qqtools.plugins.qexp.commands import queue_view as qv_mod

    real_build = qv_mod.build_queue_view
    calls = {"count": 0}

    def _flaky_build(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("simulated NFS timeout")
        return real_build(*args, **kwargs)

    sleep_calls = {"count": 0}

    def _fake_sleep(_interval: float) -> None:
        sleep_calls["count"] += 1
        if sleep_calls["count"] >= 2:
            raise KeyboardInterrupt

    with (
        mock.patch("qqtools.plugins.qexp.cli.porcelain_handlers.build_queue_view", side_effect=_flaky_build),
        mock.patch("qqtools.plugins.qexp.cli.porcelain_handlers._watch_sleep", side_effect=_fake_sleep),
    ):
        code = main(["queue", "-p", str(proj), "--watch", "--interval", "0.5"])

    assert code == 130
    out = capsys.readouterr().out
    assert "\n---\n" in out
    assert "Stale view: refresh failed" in out
    assert "g1" in out


def test_queue_cli_unbound_project_with_same_worker_name_does_not_attach_local_cpu(tmp_path: Path, capsys) -> None:
    """Regression (#10 Finding 4): inspecting an unbound Project with same worker name must keep is_local=False."""
    proj = tmp_path / "other-proj"
    remote_rt = tmp_path / "remote-rt"
    local_rt = tmp_path / "local-rt"
    _init_project_with_machine(proj, remote_rt, "g1")

    # Initialize local_rt with the SAME machine name "g1", but do NOT bind it to `proj`.
    local_rt.mkdir(parents=True, exist_ok=True)
    local_runtime = MachineRuntime(local_rt)
    initialize_agent_config(local_runtime, "g1")

    code = main(["--machine-runtime-root", str(local_rt), "queue", "-p", str(proj), "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["machines"][0]["machine_name"] == "g1"
    assert payload["machines"][0]["is_local"] is False
    assert payload["machines"][0]["cpu_lane"]["observable"] is False
    assert payload["machines"][0]["idle_job"]["observable"] is False


def test_queue_cli_renders_unicode_and_json_without_rich(tmp_path: Path, capsys) -> None:
    proj = tmp_path / "unicode-proj"
    rt = tmp_path / "rt"
    cfg = _init_project_with_machine(proj, rt, "g1")
    task = submit_specs(
        cfg,
        [
            {
                "name": "cafe\u0301-中文训练长任务名称",
                "command": ["python", "train.py"],
                "requested_gpus": 4,
                "home_machine": "g1",
            }
        ],
    )[0]

    assert main(["queue", "-p", str(proj)]) == 0
    human_out = capsys.readouterr().out
    assert task.task_id in human_out
    assert "cafe\u0301-中文训练" in human_out
    assert "…\u0301" not in human_out

    assert main(["queue", "-p", str(proj), "--json"]) == 0
    json_payload = json.loads(capsys.readouterr().out)
    assert json_payload["summary"]["queued_tasks"] == 1
    assert json_payload["machines"][0]["waiting_candidates"][0]["name"] == "cafe\u0301-中文训练长任务名称"

    script = """
import importlib.abc
import sys

class _BlockRichFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "rich" or fullname.startswith("rich."):
            raise ModuleNotFoundError("No module named 'rich'", name="rich")
        return None

sys.meta_path.insert(0, _BlockRichFinder())

from qqtools.plugins.qexp.cli.entrypoint import main

proj = sys.argv[1]
assert main(["queue", "-p", proj]) == 0
assert main(["queue", "-p", proj, "--json"]) == 0
assert "rich" not in sys.modules
"""
    src_root = str(Path(__file__).resolve().parents[3] / "src")
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else src_root
    result = subprocess.run(
        [sys.executable, "-c", script, str(proj)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert task.task_id in result.stdout
