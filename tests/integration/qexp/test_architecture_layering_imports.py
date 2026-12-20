"""Isolated-subprocess import verification for every qexp infrastructure/runtime module."""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

PROJECT_ROOT = Path(__file__).parents[3]
QEXP_ROOT = PROJECT_ROOT / "src/qqtools/plugins/qexp"
QEXP_PACKAGE = "qqtools.plugins.qexp"


def _import_pool_workers() -> int:
    cpu_count = max(1, os.cpu_count() or 2)
    if os.environ.get("PYTEST_XDIST_WORKER"):
        return min(2, max(1, cpu_count // 2))
    return min(4, cpu_count)


def _module_names(layer_name: str) -> list[str]:
    layer_dir = QEXP_ROOT / layer_name
    modules: list[str] = []
    for path in sorted(layer_dir.rglob("*.py")):
        rel = path.relative_to(QEXP_ROOT)
        parts = list(rel.with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        modules.append(".".join((QEXP_PACKAGE, *parts)))
    return modules


def _import_in_isolated_subprocess(module_name: str) -> tuple[str, int, str]:
    completed = subprocess.run(
        [sys.executable, "-c", f"import importlib; importlib.import_module({module_name!r})"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return module_name, completed.returncode, completed.stderr.strip()


def test_isolated_subprocess_import_of_every_infrastructure_and_runtime_module() -> None:
    modules = [*_module_names("infrastructure"), *_module_names("runtime")]
    assert modules

    with ThreadPoolExecutor(max_workers=_import_pool_workers()) as pool:
        results = list(pool.map(_import_in_isolated_subprocess, modules))

    failures = [(name, code, err) for name, code, err in results if code != 0]
    assert failures == []
