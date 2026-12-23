"""Smoke and isolation checks for ``qqtools.plugins.qexp`` packaging config, CI, and imports."""

from __future__ import annotations

import ast
import errno
import json
import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import pytest

from scripts.ci import run_preflight
from scripts.ci.path_classifier import classify_changed_paths

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
QEXP_PACKAGE_DIR = SRC_ROOT / "qqtools" / "plugins" / "qexp"
LAZY_SUBPACKAGES = (
    "kernel",
    "storage",
    "project",
    "machine",
    "isolation",
    "projections",
    "execution",
    "agent",
    "app",
    "entry",
)
_ISOLATED_FIXTURE_PROBE_ENV = "QEXP_ISOLATED_FIXTURE_PROBE"


def _is_within(path: Path, root: Path) -> bool:
    resolved_path = path.resolve()
    resolved_root = root.resolve()
    return resolved_path == resolved_root or resolved_root in resolved_path.parents


def test_parent_process_uses_real_fsync_and_isolated_tempdir(tmp_path: Path) -> None:
    fsync_fn = os.fsync
    assert fsync_fn is os.fsync
    assert type(fsync_fn).__name__ == "builtin_function_or_method"
    assert getattr(fsync_fn, "__module__", None) in {"posix", "nt"}

    probe = tmp_path / "fsync-probe.bin"
    fd = os.open(probe, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.write(fd, b"ok")
        os.fsync(fd)
    finally:
        os.close(fd)

    # CPython validates negative fds with ValueError; a closed non-negative fd triggers syscall EBADF.
    with pytest.raises(ValueError, match="negative"):
        os.fsync(-1)
    with pytest.raises(OSError) as exc_info:
        os.fsync(fd)
    assert exc_info.value.errno == errno.EBADF

    for deleted_key in ("TMUX", "TMUX_PANE", "XDG_RUNTIME_DIR", "QEXP_CACHE_ROOT"):
        assert deleted_key not in os.environ

    for env_key in (
        "TMPDIR",
        "TMP",
        "TEMP",
        "HOME",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "QEXP_MACHINE_RUNTIME_ROOT",
    ):
        value = Path(os.environ[env_key])
        assert _is_within(value, tmp_path), f"{env_key}={value} is outside {tmp_path}"
        assert value.is_dir()

    tmpdir_path = Path(os.environ["TMPDIR"]).resolve()
    assert Path(tempfile.gettempdir()).resolve() == tmpdir_path
    with tempfile.TemporaryDirectory() as scoped_dir:
        scoped_file = Path(scoped_dir) / "probe.txt"
        scoped_file.write_text("ok", encoding="utf-8")
        assert _is_within(scoped_file, tmpdir_path)

    conftest_path = Path(__file__).resolve().parent / "conftest.py"
    conftest_tree = ast.parse(conftest_path.read_text(encoding="utf-8"), filename=str(conftest_path))
    for node in ast.walk(conftest_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "qqtools.plugins.qexp"
                assert not alias.name.startswith("qqtools.plugins.qexp.")
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module != "qqtools.plugins.qexp"
            assert not node.module.startswith("qqtools.plugins.qexp.")
    fixture_defs = [
        node
        for node in conftest_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_qexp_integration_prerequisites"
    ]
    assert len(fixture_defs) == 1
    fixture_args = {arg.arg for arg in fixture_defs[0].args.args}
    assert "qexp_resource_scope" in fixture_args
    assert fixture_args.isdisjoint({"qexp_healthy_clock", "qexp_subprocess_bounded_clock"})
    for node in ast.walk(fixture_defs[0]):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "setattr":
            assert not (
                len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "os"
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "fsync"
            )


def test_isolated_pytest_fixture_setup_loads_zero_qexp_modules() -> None:
    if os.environ.get(_ISOLATED_FIXTURE_PROBE_ENV) == "1":
        qexp_modules = sorted(
            name for name in sys.modules if name == "qqtools.plugins.qexp" or name.startswith("qqtools.plugins.qexp.")
        )
        assert qexp_modules == []
        assert Path(tempfile.gettempdir()).resolve() == Path(os.environ["TMPDIR"]).resolve()
        return

    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"TMPDIR", "TMP", "TEMP", "QEXP_MACHINE_RUNTIME_ROOT"}
    }
    env[_ISOLATED_FIXTURE_PROBE_ENV] = "1"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            f"{__file__}::test_isolated_pytest_fixture_setup_loads_zero_qexp_modules",
            "-q",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, f"{completed.stdout}\n{completed.stderr}"
    assert "1 passed" in completed.stdout


def test_fresh_python_I_entrypoint_origin_and_lazy_subpackages() -> None:
    script = """
import json
import pathlib
import sys

repo_root = pathlib.Path(sys.argv[1]).resolve()
subpackages = tuple(json.loads(sys.argv[2]))
src_root = repo_root / "src"
sys.path.insert(0, str(src_root))

import qqtools.plugins.qexp as qexp
import qqtools.plugins.qexp._pkg as pkg

v2_modules = sorted(name for name in sys.modules if "qexp_v2" in name)
loaded_subpackages = sorted(
    sub for sub in subpackages if f"qqtools.plugins.qexp.{sub}" in sys.modules
)
print(
    json.dumps(
        {
            "package_root": pkg.PACKAGE_ROOT,
            "module_path": pkg.module_path("entry.worker"),
            "init_file": str(pathlib.Path(qexp.__file__).resolve()),
            "pkg_file": str(pathlib.Path(pkg.__file__).resolve()),
            "v2_modules": v2_modules,
            "loaded_subpackages": loaded_subpackages,
        }
    )
)
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script, str(REPO_ROOT), json.dumps(LAZY_SUBPACKAGES)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    payload = json.loads(completed.stdout)

    assert payload["package_root"] == "qqtools.plugins.qexp"
    assert payload["module_path"] == "qqtools.plugins.qexp.entry.worker"
    assert _is_within(Path(payload["init_file"]), QEXP_PACKAGE_DIR)
    assert _is_within(Path(payload["pkg_file"]), QEXP_PACKAGE_DIR)
    assert payload["v2_modules"] == []
    assert payload["loaded_subpackages"] == []


def test_pyproject_declares_cutover_entrypoint_without_qexp_v2_exclusions() -> None:
    pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject_data["project"]["scripts"]["qexp"] == "qqtools.plugins.qexp.entry.cli:main"

    find_cfg = pyproject_data["tool"]["setuptools"]["packages"]["find"]
    assert "tests*" in find_cfg["exclude"]
    assert not any("qexp_v2" in entry for entry in find_cfg["exclude"])
    assert "exclude-package-data" not in pyproject_data["tool"]["setuptools"]


def test_path_classifier_and_preflight_include_qexp_entrypoint_isolation() -> None:
    src_result = classify_changed_paths(["src/qqtools/plugins/qexp/kernel/ids.py"])
    assert src_result.run_qexp_shards is True

    test_result = classify_changed_paths(["tests/integration/qexp/test_entrypoint_isolation.py"])
    assert test_result.run_qexp_shards is True

    feature_commands = run_preflight._commands("feature", None, None, None)
    assert any("tests/integration/qexp/test_entrypoint_isolation.py" in cmd for cmd in feature_commands)
