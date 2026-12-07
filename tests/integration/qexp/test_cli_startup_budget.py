"""Regression tests for lazy qexp CLI/agent startup and module-import budgets."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SRC_ROOT = _REPO_ROOT / "src"


def _probe_cli_modules(argv: list[str], *, env_extra: dict[str, str] | None = None) -> list[str]:
    env = dict(os.environ)
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{_SRC_ROOT}{os.pathsep}{pythonpath}" if pythonpath else str(_SRC_ROOT)
    if env_extra:
        env.update(env_extra)
    script = (
        "import io, json, sys\n"
        "from contextlib import redirect_stdout, redirect_stderr\n"
        "from qqtools.plugins.qexp.cli.entrypoint import main\n"
        "out, err = io.StringIO(), io.StringIO()\n"
        "try:\n"
        "    with redirect_stdout(out), redirect_stderr(err):\n"
        f"        main({argv!r})\n"
        "except SystemExit:\n"
        "    pass\n"
        "mods = sorted(m for m in sys.modules if m.startswith('qqtools.plugins.qexp'))\n"
        "print(json.dumps(mods))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return json.loads(completed.stdout)


def test_help_stays_within_lazy_import_budget() -> None:
    mods = _probe_cli_modules(["--help"])
    assert len(mods) <= 20, f"qexp --help imported {len(mods)} qexp modules: {mods}"
    forbidden_prefixes = (
        "qqtools.plugins.qexp.agent",
        "qqtools.plugins.qexp.runtime",
        "qqtools.plugins.qexp.cli.local_handlers",
        "qqtools.plugins.qexp.cli.project_handlers",
        "qqtools.plugins.qexp.cli.porcelain_handlers",
        "qqtools.plugins.qexp.cli.submission",
    )
    leaked = [m for m in mods if m.startswith(forbidden_prefixes)]
    assert not leaked, f"qexp --help eagerly imported heavy modules: {leaked}"


def test_use_show_avoids_agent_and_upgrade_imports(tmp_path: Path) -> None:
    mods = _probe_cli_modules(["use", "--show"], env_extra={"HOME": str(tmp_path)})
    assert len(mods) <= 20, f"qexp use --show imported {len(mods)} qexp modules: {mods}"
    forbidden_prefixes = (
        "qqtools.plugins.qexp.agent",
        "qqtools.plugins.qexp.layout",
        "qqtools.plugins.qexp.runtime",
        "qqtools.plugins.qexp.cli.local_handlers",
        "qqtools.plugins.qexp.cli.project_handlers",
        "qqtools.plugins.qexp.cli.porcelain_handlers",
    )
    leaked = [m for m in mods if m.startswith(forbidden_prefixes)]
    assert not leaked, f"qexp use --show eagerly imported heavy modules: {leaked}"


def test_warm_cli_wall_time(tmp_path: Path) -> None:
    """Time fresh console processes after warming the interpreter and file cache."""
    executable = Path(sys.executable).with_name("qexp")
    if executable.exists():
        command_prefix = [str(executable)]
    else:
        command_prefix = [
            sys.executable,
            "-c",
            "from qqtools.plugins.qexp.cli.entrypoint import main; raise SystemExit(main())",
        ]
    env = {**os.environ, "PYTHONPATH": str(_SRC_ROOT), "HOME": str(tmp_path)}
    for args, code in ((["--help"], 0), (["use", "--show"], 0), (["--unknown-option"], 2)):
        samples = []
        for _ in range(8):
            start = time.perf_counter()
            result = subprocess.run([*command_prefix, *args], capture_output=True, env=env)
            samples.append(time.perf_counter() - start)
            assert result.returncode == code
        assert statistics.median(samples[1:]) < 0.150, (args, samples)


def test_agent_bootstrap_defers_scheduling_services() -> None:
    script = """
import sys
from qqtools.plugins.qexp.agent.process import main
for name in ("dispatch_loop", "control_plane", "idle_job", "project_io.controller"):
    assert "qqtools.plugins.qexp.agent." + name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-c", script], check=True)
