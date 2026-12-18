"""Isolated two-build integration tests for CLI/Agent version reporting across restart."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.lifecycle import stop_machine_agent

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]

_REPO_SRC = Path(__file__).resolve().parents[3] / "src"


def _copy_package_build(dest: Path, *, version: str, omit_agent_version: bool = False) -> Path:
    """Create an isolated qqtools package tree with a distinct version string."""
    pkg_dir = dest / "qqtools"
    shutil.copytree(
        _REPO_SRC / "qqtools",
        pkg_dir,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (pkg_dir / "version.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    if omit_agent_version:
        helpers_path = pkg_dir / "plugins" / "qexp" / "agent" / "helpers.py"
        text = helpers_path.read_text(encoding="utf-8")
        replaced = text.replace('"agent_version": validated_agent_version,', '"agent_version": None,')
        assert replaced != text
        helpers_path.write_text(replaced, encoding="utf-8")
    return dest


def _run_cli(site_dir: Path, runtime_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(site_dir) if not existing else f"{site_dir}{os.pathsep}{existing}"
    env["NO_COLOR"] = "1"
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "qqtools.plugins.qexp.cli",
            "--machine-runtime-root",
            str(runtime_root),
            *args,
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_two_build_install_mismatch_restart_converges_to_new_version(tmp_path: Path) -> None:
    site_dir = _copy_package_build(tmp_path / "site", version="1.4.6-buildA")
    runtime_root = tmp_path / "machine"
    runtime = MachineRuntime(runtime_root)

    try:
        init_res = _run_cli(site_dir, runtime_root, "agent", "init", "--machine", "gpu-1")
        assert init_res.returncode == 0, init_res.stderr

        # Start Agent from build A (1.4.6-buildA).
        start_res = _run_cli(site_dir, runtime_root, "agent", "start", "--timeout", "15", "--json")
        assert start_res.returncode == 0, start_res.stdout + start_res.stderr
        started_pid = json.loads(start_res.stdout)["pid"]

        # Status from build A shows A/A.
        status_a = _run_cli(site_dir, runtime_root, "agent", "status", "--json")
        assert status_a.returncode == 0, status_a.stderr
        doc_a = json.loads(status_a.stdout)
        assert doc_a["pid"] == started_pid
        assert doc_a["cli_version"] == "1.4.6-buildA"
        assert doc_a["agent_version"] == "1.4.6-buildA"
        assert doc_a["version_mismatch"] is False

        # Simulate upgrading installed package files in place to build B while Agent A stays running.
        (site_dir / "qqtools" / "version.py").write_text('__version__ = "1.4.7-buildB"\n', encoding="utf-8")

        # Build B CLI observes B/A mismatch (Agent did not re-read version.py from disk).
        status_ba_json = _run_cli(site_dir, runtime_root, "agent", "status", "--json")
        assert status_ba_json.returncode == 0, status_ba_json.stderr
        doc_ba = json.loads(status_ba_json.stdout)
        assert doc_ba["pid"] == started_pid
        assert doc_ba["cli_version"] == "1.4.7-buildB"
        assert doc_ba["agent_version"] == "1.4.6-buildA"
        assert doc_ba["version_mismatch"] is True

        status_ba_human = _run_cli(site_dir, runtime_root, "agent", "status")
        assert status_ba_human.returncode == 0, status_ba_human.stderr
        assert "qexp agent v1.4.6-buildA · running" in status_ba_human.stdout
        assert "CLI is v1.4.7-buildB" in status_ba_human.stdout
        assert "agent restart" in status_ba_human.stdout

        # Restart from build B replaces the Agent and does not leak version fields into restart JSON.
        restart_res = _run_cli(site_dir, runtime_root, "agent", "restart", "--json")
        assert restart_res.returncode == 0, restart_res.stdout + restart_res.stderr
        restart_doc = json.loads(restart_res.stdout)
        assert restart_doc["previous_pid"] == started_pid
        assert restart_doc["pid"] != started_pid
        for key in ("cli_version", "agent_version", "version_mismatch"):
            assert key not in restart_doc

        # Status from build B now observes B/B on the replacement process.
        status_bb_json = _run_cli(site_dir, runtime_root, "agent", "status", "--json")
        assert status_bb_json.returncode == 0, status_bb_json.stderr
        doc_bb = json.loads(status_bb_json.stdout)
        assert doc_bb["pid"] == restart_doc["pid"]
        assert doc_bb["cli_version"] == "1.4.7-buildB"
        assert doc_bb["agent_version"] == "1.4.7-buildB"
        assert doc_bb["version_mismatch"] is False

        status_bb_human = _run_cli(site_dir, runtime_root, "agent", "status")
        assert status_bb_human.returncode == 0, status_bb_human.stderr
        assert "qexp agent v1.4.7-buildB · running" in status_bb_human.stdout
        assert "agent restart" not in status_bb_human.stdout

        # Stop preserves payload isolation and stopped status shows null agent_version + CLI version.
        stop_res = _run_cli(site_dir, runtime_root, "agent", "stop", "--json")
        assert stop_res.returncode == 0, stop_res.stderr
        stop_doc = json.loads(stop_res.stdout)
        for key in ("cli_version", "agent_version", "version_mismatch"):
            assert key not in stop_doc

        stopped_json = _run_cli(site_dir, runtime_root, "agent", "status", "--json")
        assert stopped_json.returncode == 0, stopped_json.stderr
        doc_stopped = json.loads(stopped_json.stdout)
        assert doc_stopped["agent_state"] == "stopped"
        assert doc_stopped["cli_version"] == "1.4.7-buildB"
        assert doc_stopped["agent_version"] is None
        assert doc_stopped["version_mismatch"] is None

        stopped_human = _run_cli(site_dir, runtime_root, "agent", "status")
        assert stopped_human.returncode == 0, stopped_human.stderr
        assert "qexp agent · stopped" in stopped_human.stdout
        assert "CLI v1.4.7-buildB" in stopped_human.stdout
        assert "agent restart" not in stopped_human.stdout
    finally:
        if runtime.paths["identity"].exists():
            stop_machine_agent(runtime)


def test_upgrade_from_pre_feature_agent_shows_unknown_until_restart(tmp_path: Path) -> None:
    legacy_site = _copy_package_build(tmp_path / "legacy_site", version="1.4.6-legacy", omit_agent_version=True)
    new_site = _copy_package_build(tmp_path / "new_site", version="1.4.7-new")
    runtime_root = tmp_path / "machine"
    runtime = MachineRuntime(runtime_root)

    try:
        assert _run_cli(legacy_site, runtime_root, "agent", "init", "--machine", "gpu-1").returncode == 0
        start_res = _run_cli(legacy_site, runtime_root, "agent", "start", "--timeout", "15", "--json")
        assert start_res.returncode == 0, start_res.stdout + start_res.stderr
        legacy_pid = json.loads(start_res.stdout)["pid"]

        # New CLI observing a pre-feature Agent reports unknown (null/null), not a mismatch.
        status_json = _run_cli(new_site, runtime_root, "agent", "status", "--json")
        assert status_json.returncode == 0, status_json.stderr
        doc = json.loads(status_json.stdout)
        assert doc["pid"] == legacy_pid
        assert doc["cli_version"] == "1.4.7-new"
        assert doc["agent_version"] is None
        assert doc["version_mismatch"] is None

        status_human = _run_cli(new_site, runtime_root, "agent", "status")
        assert status_human.returncode == 0, status_human.stderr
        assert "(version unknown)" in status_human.stdout
        assert "CLI v1.4.7-new" in status_human.stdout
        assert "agent restart" not in status_human.stdout

        # After restart from the new CLI, replacement reports new/new.
        restart_res = _run_cli(new_site, runtime_root, "agent", "restart", "--json")
        assert restart_res.returncode == 0, restart_res.stdout + restart_res.stderr
        new_pid = json.loads(restart_res.stdout)["pid"]
        assert new_pid != legacy_pid

        after_json = _run_cli(new_site, runtime_root, "agent", "status", "--json")
        assert after_json.returncode == 0, after_json.stderr
        after_doc = json.loads(after_json.stdout)
        assert after_doc["pid"] == new_pid
        assert after_doc["cli_version"] == "1.4.7-new"
        assert after_doc["agent_version"] == "1.4.7-new"
        assert after_doc["version_mismatch"] is False
    finally:
        if runtime.paths["identity"].exists():
            stop_machine_agent(runtime)
