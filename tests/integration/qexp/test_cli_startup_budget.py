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


def _run_timed_cli(command: list[str], *, env: dict[str, str]) -> tuple[int, float, float]:
    """Run one CLI subprocess and return ``(returncode, wall_seconds, cpu_seconds)``."""
    start = time.perf_counter()
    if hasattr(os, "wait4"):
        proc = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        try:
            _, status, rusage = os.wait4(proc.pid, 0)
            wall_seconds = time.perf_counter() - start
            returncode = os.waitstatus_to_exitcode(status)
            proc.returncode = returncode
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            raise
        cpu_seconds = rusage.ru_utime + rusage.ru_stime
        return returncode, wall_seconds, cpu_seconds

    result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    wall_seconds = time.perf_counter() - start
    return result.returncode, wall_seconds, wall_seconds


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
        wall_samples: list[float] = []
        cpu_samples: list[float] = []
        for _ in range(8):
            returncode, wall_s, cpu_s = _run_timed_cli([*command_prefix, *args], env=env)
            assert returncode == code
            wall_samples.append(wall_s)
            cpu_samples.append(cpu_s)
        warm_wall = wall_samples[1:]
        warm_cpu = cpu_samples[1:]
        # CPU time catches real Python/import regressions immune to xdist runqueue starvation;
        # min(wall) catches blocking I/O or sleep stalls that spend near-zero CPU time.
        assert statistics.median(warm_cpu) < 0.150, (args, wall_samples, cpu_samples)
        assert min(warm_wall) < 0.150, (args, wall_samples, cpu_samples)


def test_agent_bootstrap_defers_scheduling_services() -> None:
    script = """
import sys
from qqtools.plugins.qexp.agent.process import main
for name in ("dispatch_loop", "control_plane", "idle_job", "project_io.controller"):
    assert "qqtools.plugins.qexp.agent." + name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-c", script], check=True)


_FORBIDDEN_HEAVY_PACKAGES = ("torch", "scipy", "numpy", "rich", "yaml", "matplotlib", "pandas")
_DEFERRED_QQTOOLS_MODULES = (
    "qqtools.qcontext",
    "qqtools.qdict",
    "qqtools.qimport",
    "qqtools.utils",
    "qqtools.utils.qattr",
)


def test_import_qqtools_qexp_stays_within_import_budget() -> None:
    env = dict(os.environ)
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{_SRC_ROOT}{os.pathsep}{pythonpath}" if pythonpath else str(_SRC_ROOT)
    for mod in ("qqtools.qexp", "qqtools.plugins.qexp", "qqtools.plugins.qexp.cli.entrypoint"):
        script = (
            "import sys\n"
            f"import {mod}\n"
            f"forbidden = {_FORBIDDEN_HEAVY_PACKAGES!r}\n"
            "leaked = sorted(m for m in sys.modules if any(m == pkg or m.startswith(pkg + '.') for pkg in forbidden))\n"
            "assert not leaked, f'unexpected heavy imports for " + mod + ": {leaked}'\n"
            f"deferred = {_DEFERRED_QQTOOLS_MODULES!r}\n"
            "eager = sorted(m for m in deferred if m in sys.modules)\n"
            "assert not eager, f'unexpected eager qqtools root imports for " + mod + ": {eager}'\n"
        )
        subprocess.run([sys.executable, "-c", script], check=True, env=env)


def test_qqtools_root_deferred_exports_remain_accessible() -> None:
    env = dict(os.environ)
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{_SRC_ROOT}{os.pathsep}{pythonpath}" if pythonpath else str(_SRC_ROOT)
    script = (
        "import qqtools as qt\n"
        "from qqtools.qcontext import ctx, use_ctx\n"
        "from qqtools.qdict import qDict\n"
        "from qqtools.qimport import LazyImport\n"
        "from qqtools.utils.qattr import getmultiattr, hasattr_safe, is_override\n"
        "assert qt.ctx is ctx\n"
        "assert qt.use_ctx is use_ctx\n"
        "assert qt.qDict is qDict\n"
        "assert qt.LazyImport is LazyImport\n"
        "assert qt.hasattr_safe is hasattr_safe\n"
        "assert qt.getmultiattr is getmultiattr\n"
        "assert qt.is_override is is_override\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, env=env)


def test_hot_cli_json_paths_do_not_load_heavy_or_yaml_packages(tmp_path: Path) -> None:
    from qqtools.plugins.qexp import init_shared_root, submit
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects

    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    cfg = init_shared_root(proj_dir / ".qexp", "gpu-1", runtime_root=tmp_path / "init-rt")
    runtime = MachineRuntime(tmp_path / "machine-rt")
    initialize_machine(runtime, "gpu-1")
    register_projects(runtime, [cfg.shared_root])
    task = submit(cfg, ["echo", "ok"], name="budget-task")

    env = dict(os.environ)
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{_SRC_ROOT}{os.pathsep}{pythonpath}" if pythonpath else str(_SRC_ROOT)
    env["HOME"] = str(tmp_path)

    for subcommand in (
        ["-p", str(proj_dir), "--machine-runtime-root", str(runtime.root), "ps", "--json"],
        ["-p", str(proj_dir), "--machine-runtime-root", str(runtime.root), "project", "status", "--json"],
        ["-p", str(proj_dir), "--machine-runtime-root", str(runtime.root), "show", task.task_id, "--json"],
    ):
        script = (
            "import io, json, sys\n"
            "from contextlib import redirect_stdout, redirect_stderr\n"
            "from qqtools.plugins.qexp.cli.entrypoint import main\n"
            "out, err = io.StringIO(), io.StringIO()\n"
            "with redirect_stdout(out), redirect_stderr(err):\n"
            f"    rc = main({subcommand!r})\n"
            "assert rc == 0, f'exit={rc} err={err.getvalue()}'\n"
            "json.loads(out.getvalue())\n"
            f"forbidden = {_FORBIDDEN_HEAVY_PACKAGES!r}\n"
            "leaked = sorted(m for m in sys.modules if any(m == pkg or m.startswith(pkg + '.') for pkg in forbidden))\n"
            "assert not leaked, f'command {" + repr(subcommand) + "} loaded forbidden modules: {leaked}'\n"
        )
        subprocess.run([sys.executable, "-c", script], check=True, env=env)
