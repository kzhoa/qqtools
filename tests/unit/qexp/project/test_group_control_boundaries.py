"""Static AST boundary and internal-DAG gate for Tier 3D group_control modules."""

from __future__ import annotations

import ast
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[4] / "src" / "qqtools" / "plugins" / "qexp" / "project"

TIER_3D_MODULES: dict[str, int] = {
    "_group_control_types": 0,
    "_group_control_tx": 1,
    "_group_control_scan": 1,
    "_group_control_cancel": 2,
    "_group_control_worker_removal": 2,
    "group_control": 3,
}

TIER_3D_ALLOWED_INTERNAL_IMPORTS: dict[str, frozenset[str]] = {
    "_group_control_types": frozenset(),
    "_group_control_tx": frozenset({"_group_control_types"}),
    "_group_control_scan": frozenset({"_group_control_types"}),
    "_group_control_cancel": frozenset({"_group_control_types", "_group_control_tx", "_group_control_scan"}),
    "_group_control_worker_removal": frozenset({"_group_control_types", "_group_control_tx", "_group_control_scan"}),
    "group_control": frozenset(
        {
            "_group_control_types",
            "_group_control_tx",
            "_group_control_scan",
            "_group_control_cancel",
            "_group_control_worker_removal",
        }
    ),
}

TIER_4_PROJECT_MODULES: frozenset[str] = frozenset({"__init__", "store"})

TYPES_FORBIDDEN_SIBLING_IMPORTS: frozenset[str] = frozenset(
    {
        "tx",
        "locks",
        "scope_fence",
        "submission",
        "execution_lifecycle",
        "task_cell",
    }
)


def _extract_project_sibling_imports(tree: ast.AST) -> set[str]:
    """Return sibling ``project/`` module stems imported via either relative import form.

    Handles both:
    - ``from .<sibling> import ...`` (``node.level == 1``, ``node.module`` set)
    - ``from . import <sibling> [as ...]`` (``node.level == 1``, ``node.module is None``)
    """
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            if node.module:
                imported.add(node.module.split(".")[0])
            else:
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
    return imported


def _extract_imported_top_level_modules(tree: ast.AST) -> set[str]:
    """Return top-level stdlib/external/absolute module names imported in ``tree``."""
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    return imported


def test_tier_3d_modules_exist_and_obey_internal_dag() -> None:
    for stem, tier in TIER_3D_MODULES.items():
        path = PROJECT_DIR / f"{stem}.py"
        assert path.is_file(), f"Missing Tier 3D module: {path}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        sibling_imports = _extract_project_sibling_imports(tree)
        tier_3d_imports = sibling_imports & set(TIER_3D_MODULES)
        allowed = TIER_3D_ALLOWED_INTERNAL_IMPORTS[stem]
        forbidden = sorted(tier_3d_imports - allowed)
        assert forbidden == [], f"{stem}.py has forbidden Tier 3D imports: {forbidden}"
        for dep in tier_3d_imports:
            assert TIER_3D_MODULES[dep] < tier, f"Non-monotonic Tier 3D edge: {stem}({tier}) -> {dep}"


def test_tier_3d_disjoint_siblings_have_zero_cross_edges() -> None:
    disjoint_pairs = (
        ("_group_control_tx", "_group_control_scan"),
        ("_group_control_cancel", "_group_control_worker_removal"),
    )
    for left, right in disjoint_pairs:
        left_tree = ast.parse((PROJECT_DIR / f"{left}.py").read_text(encoding="utf-8"))
        right_tree = ast.parse((PROJECT_DIR / f"{right}.py").read_text(encoding="utf-8"))
        assert right not in _extract_project_sibling_imports(left_tree), f"{left} must not import {right}"
        assert left not in _extract_project_sibling_imports(right_tree), f"{right} must not import {left}"


def test_group_control_types_is_100_percent_pure() -> None:
    types_path = PROJECT_DIR / "_group_control_types.py"
    tree = ast.parse(types_path.read_text(encoding="utf-8"), filename=str(types_path))
    top_level = _extract_imported_top_level_modules(tree)
    assert "os" not in top_level, "_group_control_types.py must not import os"
    sibling_imports = _extract_project_sibling_imports(tree)
    forbidden = sorted(sibling_imports & TYPES_FORBIDDEN_SIBLING_IMPORTS)
    assert forbidden == [], f"_group_control_types.py must not import stateful project modules: {forbidden}"


def test_tier_0_to_3c_never_import_tier_3d_group_control_modules() -> None:
    tier_3d_names = set(TIER_3D_MODULES)
    for path in sorted(PROJECT_DIR.glob("*.py")):
        stem = path.stem
        if stem in tier_3d_names or stem in TIER_4_PROJECT_MODULES:
            continue
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        sibling_imports = _extract_project_sibling_imports(tree)
        leaked = sorted(sibling_imports & tier_3d_names)
        assert leaked == [], f"Tier 0-3C module {path.name} must not import Tier 3D modules: {leaked}"
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                for forbidden_stem in tier_3d_names:
                    assert forbidden_stem not in node.module.split("."), (
                        f"Tier 0-3C module {path.name} has absolute import of {forbidden_stem}"
                    )


def test_tier_3d_hygiene_and_zero_forwarding_properties() -> None:
    for stem in TIER_3D_MODULES:
        path = PROJECT_DIR / f"{stem}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases = [ast.unparse(base) for base in node.bases]
                assert "IntEnum" not in bases, f"{path.name} must not declare IntEnum {node.name}"
                if stem == "group_control" and node.name == "GroupControlService":
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef):
                            decorator_names = [ast.unparse(dec) for dec in item.decorator_list]
                            assert "property" not in decorator_names, (
                                f"GroupControlService must not expose forwarding property {item.name}"
                            )
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "qqtools.plugins.qexp" not in mod, f"{path.name} must use relative imports, got {mod!r}"
            if isinstance(node, ast.Attribute) and node.attr in {"loads", "dumps", "flock", "resolve"}:
                raise AssertionError(f"Forbidden bare attribute call .{node.attr} in {path.name}")
            if (
                stem in {"_group_control_cancel", "_group_control_worker_removal"}
                and isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in {"rt", "scanner"}
                and node.attr.startswith("_")
            ):
                raise AssertionError(
                    f"{path.name} must not access private collaborator member {node.value.id}.{node.attr}"
                )


def test_import_extractor_catches_both_relative_import_forms() -> None:
    form_a = ast.parse("from ._group_control_scan import _reserve_read\n")
    form_b = ast.parse("from . import _group_control_scan as _gc_scan\n")
    form_c = ast.parse("from . import _group_control_tx, _group_control_types\n")
    assert _extract_project_sibling_imports(form_a) == {"_group_control_scan"}
    assert _extract_project_sibling_imports(form_b) == {"_group_control_scan"}
    assert _extract_project_sibling_imports(form_c) == {"_group_control_tx", "_group_control_types"}
