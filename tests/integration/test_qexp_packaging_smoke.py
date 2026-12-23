"""Packaging and wheel-smoke checks for ``qqtools.plugins.qexp`` and ``qqtools.qexp``.

Lives outside ``tests/integration/qexp/`` so the minimal ``qexp-integration``
environment (which intentionally omits ``setuptools``) does not collect it,
while ``./scripts/dev preflight`` executes it in the build-capable integration lane.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

from setuptools.discovery import PackageFinder

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"


def test_wheel_packages_qexp_plugin_sdk_and_entrypoint_without_v2_residue(tmp_path: Path) -> None:
    pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject_data["project"]["scripts"]["qexp"] == "qqtools.plugins.qexp.entry.cli:main"

    find_cfg = pyproject_data["tool"]["setuptools"]["packages"]["find"]
    assert "tests*" in find_cfg["exclude"]
    assert not any("qexp_v2" in entry for entry in find_cfg["exclude"])

    discovered = PackageFinder.find(
        where=str(SRC_ROOT),
        include=tuple(find_cfg["include"]),
        exclude=tuple(find_cfg["exclude"]),
    )
    assert "qqtools.plugins.qexp" in discovered
    assert "qqtools.plugins.qexp.entry" in discovered
    assert "qqtools.qexp" in discovered
    assert not any("qexp_v2" in pkg for pkg in discovered)

    staging = tmp_path / "pkg-staging"
    staging.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "pyproject.toml", staging / "pyproject.toml")
    if (REPO_ROOT / "README.md").is_file():
        shutil.copy2(REPO_ROOT / "README.md", staging / "README.md")
    for license_file in REPO_ROOT.glob("LICENSE*"):
        if license_file.is_file():
            shutil.copy2(license_file, staging / license_file.name)
    shutil.copytree(
        SRC_ROOT,
        staging / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "*.pyc"),
    )

    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    build_script = "import sys; from setuptools import build_meta; print(build_meta.build_wheel(sys.argv[1]))"
    completed = subprocess.run(
        [sys.executable, "-I", "-c", build_script, str(wheel_dir)],
        cwd=staging,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    wheel_name = completed.stdout.strip().splitlines()[-1]
    wheel_path = wheel_dir / wheel_name
    assert wheel_path.is_file()

    with zipfile.ZipFile(wheel_path) as zf:
        entries = [name.replace("\\", "/") for name in zf.namelist()]
        entry_points_candidates = [name for name in entries if name.endswith(".dist-info/entry_points.txt")]
        assert len(entry_points_candidates) == 1
        entry_points_text = zf.read(entry_points_candidates[0]).decode("utf-8")

    assert "qexp = qqtools.plugins.qexp.entry.cli:main" in entry_points_text
    assert [name for name in entries if "qexp_v2" in name] == []
    assert "qqtools/py.typed" in entries
    assert "qqtools/plugins/qexp/__init__.py" in entries
    assert "qqtools/plugins/qexp/entry/cli.py" in entries
    sdk_py_entries = sorted(name for name in entries if name.startswith("qqtools/qexp/") and name.endswith(".py"))
    assert sdk_py_entries == [
        "qqtools/qexp/__init__.py",
        "qqtools/qexp/_wire_v3.py",
        "qqtools/qexp/progress.py",
    ]
