"""Zero-allowlist AST layering gates for qexp infrastructure/runtime/domain."""

from __future__ import annotations

import ast
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[3]
QEXP_ROOT = PROJECT_ROOT / "src/qqtools/plugins/qexp"
QEXP_PACKAGE = "qqtools.plugins.qexp"

PERMITTED_FOR_INFRASTRUCTURE = frozenset({"infrastructure"})
PERMITTED_FOR_RUNTIME = frozenset(
    {
        "infrastructure",
        "runtime",
        "config_types",
        "manifest",
        "models",
        "offline_records",
        "task_list_observation",
        "task_live_progress",
        "task_observation",
        "upgrade_progress",
    }
)
PERMITTED_FOR_DOMAIN = frozenset({"domain", "runtime", "infrastructure", "config_types", "models"})


def _upward_imports_in_file(
    path: Path,
    permitted_roots: frozenset[str],
    qexp_root: Path,
) -> list[str]:
    violations: list[str] = []
    rel = path.relative_to(qexp_root)
    pkg_parts = rel.parts[:-1]
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name == QEXP_PACKAGE:
                    violations.append(f"{rel}:{node.lineno}: import {name}")
                elif name.startswith(f"{QEXP_PACKAGE}."):
                    target = name.removeprefix(f"{QEXP_PACKAGE}.").split(".", 1)[0]
                    if target not in permitted_roots:
                        violations.append(f"{rel}:{node.lineno}: import {name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level > 0:
                up = node.level - 1
                if up > len(pkg_parts):
                    violations.append(f"{rel}:{node.lineno}: relative import escapes qexp root")
                    continue
                base_pkg = pkg_parts[: len(pkg_parts) - up]
                if not base_pkg:
                    if module:
                        target = module.split(".", 1)[0]
                        if target not in permitted_roots:
                            violations.append(f"{rel}:{node.lineno}: from {'.' * node.level}{module}")
                    else:
                        for alias in node.names:
                            if alias.name not in permitted_roots:
                                violations.append(f"{rel}:{node.lineno}: from {'.' * node.level} import {alias.name}")
                elif base_pkg[0] not in permitted_roots:
                    violations.append(f"{rel}:{node.lineno}: from {'.' * node.level}{module}")
            elif module == QEXP_PACKAGE:
                for alias in node.names:
                    if alias.name not in permitted_roots:
                        violations.append(f"{rel}:{node.lineno}: from {module} import {alias.name}")
            elif module.startswith(f"{QEXP_PACKAGE}."):
                target = module.removeprefix(f"{QEXP_PACKAGE}.").split(".", 1)[0]
                if target not in permitted_roots:
                    violations.append(f"{rel}:{node.lineno}: from {module}")
    return violations


def _find_upward_imports(
    layer_dir: Path,
    permitted_roots: frozenset[str],
    *,
    qexp_root: Path = QEXP_ROOT,
    paths: Sequence[Path] | None = None,
) -> list[str]:
    """Return every AST import inside ``layer_dir`` targeting a module outside ``permitted_roots``."""
    target_paths = sorted(layer_dir.rglob("*.py")) if paths is None else paths
    if len(target_paths) <= 1:
        violations: list[str] = []
        for path in target_paths:
            violations.extend(_upward_imports_in_file(path, permitted_roots, qexp_root))
        return violations
    max_workers = min(max(1, os.cpu_count() or 1), 8)
    violations = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for file_violations in executor.map(
            lambda path: _upward_imports_in_file(path, permitted_roots, qexp_root),
            target_paths,
        ):
            violations.extend(file_violations)
    return violations


def test_infrastructure_has_zero_upward_imports() -> None:
    paths = sorted((QEXP_ROOT / "infrastructure").rglob("*.py"))
    assert paths
    assert _find_upward_imports(QEXP_ROOT / "infrastructure", PERMITTED_FOR_INFRASTRUCTURE, paths=paths) == []


def test_runtime_has_zero_upward_imports() -> None:
    paths = sorted((QEXP_ROOT / "runtime").rglob("*.py"))
    assert paths
    assert _find_upward_imports(QEXP_ROOT / "runtime", PERMITTED_FOR_RUNTIME, paths=paths) == []


def test_domain_has_zero_upward_imports() -> None:
    paths = sorted((QEXP_ROOT / "domain").rglob("*.py"))
    assert paths
    assert _find_upward_imports(QEXP_ROOT / "domain", PERMITTED_FOR_DOMAIN, paths=paths) == []


def test_synthetic_upward_import_in_runtime_fails_ast_check(tmp_path: Path) -> None:
    fake_qexp = tmp_path / "qexp"
    fake_runtime = fake_qexp / "runtime"
    fake_runtime.mkdir(parents=True)
    (fake_runtime / "__init__.py").write_text("", encoding="utf-8")
    (fake_runtime / "bad_top_level.py").write_text("from ..agent import context\n", encoding="utf-8")
    (fake_runtime / "bad_package_import.py").write_text("from qqtools.plugins.qexp import agent\n", encoding="utf-8")
    (fake_runtime / "bad_local.py").write_text(
        "def helper():\n    from ..scheduler import claim_task\n", encoding="utf-8"
    )
    (fake_runtime / "bad_type_checking.py").write_text(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from ..domain import policies\n",
        encoding="utf-8",
    )

    violations = _find_upward_imports(fake_runtime, PERMITTED_FOR_RUNTIME, qexp_root=fake_qexp)

    assert violations == [
        "runtime/bad_local.py:2: from ..scheduler",
        "runtime/bad_package_import.py:1: from qqtools.plugins.qexp import agent",
        "runtime/bad_top_level.py:1: from ..agent",
        "runtime/bad_type_checking.py:3: from ..domain",
    ]
