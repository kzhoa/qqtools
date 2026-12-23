"""Unit tests for ``qexp_v2.projections`` public facade exports and AST hygiene (G2-PR13)."""

from __future__ import annotations

import ast
import importlib
import io
import sys
import tokenize
from collections import deque
from pathlib import Path

from qqtools.plugins.qexp import projections

PROJECT_ROOT = Path(__file__).resolve().parents[4]
QEXP_V2_ROOT = PROJECT_ROOT / "src" / "qqtools" / "plugins" / "qexp"
PROJECTIONS_ROOT = QEXP_V2_ROOT / "projections"
QEXP_V2_PACKAGE = "qqtools.plugins.qexp"
LEGACY_QEXP_PACKAGE = "qqtools.plugins.qexp_v2"

_ALLOWED_SUBMODULES = ("coverage", "dependencies", "observation", "ready", "runner", "sink")
_FORBIDDEN_SUBSYSTEMS = frozenset({"machine", "execution", "isolation", "agent", "app", "entry"})
_FORBIDDEN_ABS_PREFIXES = (
    LEGACY_QEXP_PACKAGE,
    *(f"{QEXP_V2_PACKAGE}.{sub}" for sub in sorted(_FORBIDDEN_SUBSYSTEMS)),
)
_REQUIRED_EXPORTS = (
    "CoverageVerifier",
    "CoverageProof",
    "CoverageVector",
    "CoverageEnvelope",
    "CoverageState",
    "CoverageStatus",
    "ProjectionUnavailableError",
    "ProjectionReasonCode",
    "MonotonicProjectionPublisher",
    "CowPageStore",
    "SharedProjectionLeafLockRank",
    "DependencyIndex",
    "ObservationIndex",
    "ObservationQueryStore",
    "ObservationCursor",
    "ReadyIndex",
    "QueueEngine",
    "PrimaryEmptinessWitness",
    "QueueInspectQuery",
    "QueueInspectBudget",
    "QueueSnapshot",
    "ObligationRunner",
    "OutboxTailProof",
    "LocalCleanupIntent",
    "LocalCleanupAckEvidence",
    "LocalCleanupPort",
    "LocalEligibilityStore",
    "FullAuditCoordinator",
    "ProjectAuditEngine",
    "ProjectionSinkImpl",
)
_JSON_ATTRS = frozenset({"loads", "dumps", "load", "dump"})
_PATH_TYPE_NAMES = frozenset({"Path", "PosixPath", "WindowsPath", "PurePath", "PurePosixPath", "PureWindowsPath"})
_PATH_PROPAGATING_ATTRS = frozenset(
    {"parent", "joinpath", "with_name", "with_stem", "with_suffix", "expanduser", "absolute", "resolve"}
)


def _is_package_match(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(f"{prefix}.")


def _dotted_name(expr: ast.expr, aliases: dict[str, str]) -> str | None:
    parts: list[str] = []
    cur: ast.expr = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    parts.append(aliases.get(cur.id, cur.id))
    return ".".join(reversed(parts))


def _collect_aliases(tree: ast.AST) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name.split(".", 1)[0]] = (
                    alias.name if alias.asname else alias.name.split(".", 1)[0]
                )
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for alias in node.names:
                if alias.name != "*":
                    aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return aliases


def _is_path_expr(expr: ast.expr, aliases: dict[str, str], path_vars: set[str], path_attrs: set[str]) -> bool:
    dotted = _dotted_name(expr, aliases)
    if dotted in _PATH_TYPE_NAMES or (dotted is not None and dotted.startswith("pathlib.")):
        return True
    if isinstance(expr, ast.Name):
        return expr.id in path_vars
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        return _is_path_expr(expr.left, aliases, path_vars, path_attrs)
    if isinstance(expr, ast.Attribute):
        return expr.attr in path_attrs or (
            expr.attr in _PATH_PROPAGATING_ATTRS and _is_path_expr(expr.value, aliases, path_vars, path_attrs)
        )
    if isinstance(expr, ast.Call):
        func_dotted = _dotted_name(expr.func, aliases)
        if func_dotted in _PATH_TYPE_NAMES or (func_dotted is not None and func_dotted.startswith("pathlib.")):
            return True
        if isinstance(expr.func, ast.Attribute) and expr.func.attr in _PATH_PROPAGATING_ATTRS:
            return _is_path_expr(expr.func.value, aliases, path_vars, path_attrs)
    return False


def _is_path_annotation(expr: ast.expr, aliases: dict[str, str]) -> bool:
    dotted = _dotted_name(expr, aliases)
    if dotted in _PATH_TYPE_NAMES or (dotted is not None and dotted.startswith("pathlib.")):
        return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        return _is_path_annotation(expr.left, aliases) or _is_path_annotation(expr.right, aliases)
    return False


def _collect_path_names(tree: ast.AST, aliases: dict[str, str]) -> tuple[set[str], set[str]]:
    path_vars: set[str] = set()
    path_attrs: set[str] = set()
    assigns: list[tuple[str, ast.expr]] = []
    attr_assigns: list[tuple[str, ast.expr]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                if arg.annotation is not None and _is_path_annotation(arg.annotation, aliases):
                    path_vars.add(arg.arg)
        elif isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and _is_path_annotation(stmt.annotation, aliases)
                ):
                    path_attrs.add(stmt.target.id)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                if _is_path_annotation(node.annotation, aliases):
                    path_vars.add(node.target.id)
                elif node.value is not None:
                    assigns.append((node.target.id, node.value))
            elif isinstance(node.target, ast.Attribute):
                if _is_path_annotation(node.annotation, aliases):
                    path_attrs.add(node.target.attr)
                elif node.value is not None:
                    attr_assigns.append((node.target.attr, node.value))
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            if isinstance(node.targets[0], ast.Name):
                assigns.append((node.targets[0].id, node.value))
            elif isinstance(node.targets[0], ast.Attribute):
                attr_assigns.append((node.targets[0].attr, node.value))
    for _ in range(len(assigns) + len(attr_assigns) + 1):
        changed = False
        for name, value in assigns:
            if name not in path_vars and _is_path_expr(value, aliases, path_vars, path_attrs):
                path_vars.add(name)
                changed = True
        for attr, value in attr_assigns:
            if attr not in path_attrs and _is_path_expr(value, aliases, path_vars, path_attrs):
                path_attrs.add(attr)
                changed = True
        if not changed:
            break
    return path_vars, path_attrs


def _resolve_module_file(mod_parts: tuple[str, ...]) -> Path | None:
    candidate = QEXP_V2_ROOT.joinpath(*mod_parts)
    if candidate.with_suffix(".py").is_file():
        return candidate.with_suffix(".py")
    if (candidate / "__init__.py").is_file():
        return candidate / "__init__.py"
    return None


def _relative_import_targets(rel_path: Path, node: ast.ImportFrom) -> list[tuple[str, ...]]:
    pkg_parts = rel_path.parts[:-1]
    up = node.level - 1
    assert up <= len(pkg_parts), f"{rel_path}:{node.lineno}: relative import escapes package root"
    base_pkg = pkg_parts[: len(pkg_parts) - up]
    if node.module:
        target = (*base_pkg, *node.module.split("."))
        return [target]
    return [(*base_pkg, alias.name) for alias in node.names if alias.name != "*"]


def test_projections_all_completeness_and_identity() -> None:
    facade_all = projections.__all__
    assert isinstance(facade_all, tuple)
    assert len(facade_all) > 0
    assert facade_all == tuple(sorted(facade_all))
    assert len(facade_all) == len(set(facade_all))
    assert all(isinstance(name, str) and not name.startswith("_") for name in facade_all)

    defining_map: dict[str, tuple[str, object]] = {}
    raw_count = 0
    for sub_name in _ALLOWED_SUBMODULES:
        sub_mod = importlib.import_module(f"{QEXP_V2_PACKAGE}.projections.{sub_name}")
        sub_all = getattr(sub_mod, "__all__")
        assert sub_all, f"Submodule {sub_name!r} has empty __all__"
        raw_count += len(sub_all)
        for name in sub_all:
            assert not name.startswith("_"), f"Private export {name!r} in {sub_name}"
            assert name not in defining_map, f"Duplicate export {name!r} in {defining_map[name][0]} and {sub_name}"
            defining_map[name] = (sub_name, getattr(sub_mod, name))

    assert raw_count == len(facade_all)
    assert set(facade_all) == set(defining_map)

    for name in facade_all:
        assert hasattr(projections, name), f"Missing attribute {name!r} on projections facade"
        owner, expected_obj = defining_map[name]
        assert getattr(projections, name) is expected_obj, f"Re-export mismatch for {name!r} from {owner}"

    missing_required = sorted(set(_REQUIRED_EXPORTS) - set(facade_all))
    assert missing_required == [], f"Missing required facade symbols: {missing_required}"


def test_projections_init_only_imports_allowed_submodules() -> None:
    init_path = PROJECTIONS_ROOT / "__init__.py"
    source = init_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(init_path))
    allowed = set(_ALLOWED_SUBMODULES)

    for node in ast.walk(tree):
        assert not isinstance(node, ast.Import), f"Unexpected non-relative import at line {node.lineno}"
        if isinstance(node, ast.ImportFrom):
            if node.level == 0:
                assert node.module == "__future__" and [a.name for a in node.names] == ["annotations"]
                continue
            assert node.level == 1, f"Relative import must stay within projections/ (line {node.lineno})"
            assert all(a.name != "*" and not a.name.startswith("_") for a in node.names)
            if node.module is None:
                assert {a.name for a in node.names} <= allowed
            else:
                assert node.module in allowed, f"Unexpected submodule import {node.module!r} at line {node.lineno}"

    # Verify top-level imports only (no lazy in-function imports)
    top_ids = {id(stmt) for stmt in tree.body}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert id(node) in top_ids, f"Non-top-level import at line {node.lineno}"


def test_projections_ast_zero_forbidden_imports_and_hygiene() -> None:
    py_files = sorted(PROJECTIONS_ROOT.rglob("*.py"))
    assert len(py_files) == 25, f"Expected 25 projections files, found {len(py_files)}"
    violations: list[str] = []

    for path in py_files:
        rel_path = path.relative_to(QEXP_V2_ROOT)
        rel = rel_path.as_posix()
        source = path.read_text(encoding="utf-8")

        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT and "fmt: skip" in tok.string:
                violations.append(f"{rel}:{tok.start[0]}: forbidden '# fmt: skip' comment")

        tree = ast.parse(source, filename=str(path))
        aliases = _collect_aliases(tree)
        path_vars, path_attrs = _collect_path_names(tree, aliases)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for prefix in _FORBIDDEN_ABS_PREFIXES:
                        if _is_package_match(alias.name, prefix):
                            violations.append(f"{rel}:{node.lineno}: forbidden import {alias.name}")
                    if _is_package_match(alias.name, "json"):
                        violations.append(f"{rel}:{node.lineno}: forbidden bare json import")
                    if _is_package_match(alias.name, "importlib"):
                        violations.append(f"{rel}:{node.lineno}: forbidden importlib import")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    module = node.module or ""
                    for prefix in _FORBIDDEN_ABS_PREFIXES:
                        if _is_package_match(module, prefix):
                            violations.append(f"{rel}:{node.lineno}: forbidden import from {module}")
                    if _is_package_match(module, "json"):
                        violations.append(f"{rel}:{node.lineno}: forbidden bare json import from {module}")
                    if _is_package_match(module, "fcntl") and any(a.name in {"flock", "*"} for a in node.names):
                        violations.append(f"{rel}:{node.lineno}: forbidden fcntl.flock import")
                    if _is_package_match(module, "importlib"):
                        violations.append(f"{rel}:{node.lineno}: forbidden importlib import")
                else:
                    for target in _relative_import_targets(rel_path, node):
                        if target and target[0] in _FORBIDDEN_SUBSYSTEMS:
                            violations.append(f"{rel}:{node.lineno}: forbidden cross-package import -> {target[0]}")
            elif isinstance(node, ast.Attribute):
                dotted = _dotted_name(node, aliases)
                if dotted is not None:
                    if dotted.startswith("json.") and dotted.split(".", 1)[1] in _JSON_ATTRS:
                        violations.append(f"{rel}:{node.lineno}: forbidden {dotted}")
                    if dotted == "fcntl.flock" or dotted.endswith(".fcntl.flock"):
                        violations.append(f"{rel}:{node.lineno}: forbidden {dotted}")
                if node.attr == "resolve" and _is_path_expr(node.value, aliases, path_vars, path_attrs):
                    violations.append(f"{rel}:{node.lineno}: forbidden Path.resolve()")

    assert violations == [], "Projections hygiene violations:\n" + "\n".join(violations)


def test_projections_transitive_closure_and_sys_modules_clean() -> None:
    # 1. Exact AST transitive closure starting at projections/__init__.py
    queue: deque[tuple[str, ...]] = deque([("projections",)])
    visited: set[tuple[str, ...]] = set()
    forbidden_edges: list[str] = []

    while queue:
        mod_parts = queue.popleft()
        if mod_parts in visited:
            continue
        visited.add(mod_parts)
        mod_file = _resolve_module_file(mod_parts)
        if mod_file is None:
            continue
        rel_path = mod_file.relative_to(QEXP_V2_ROOT)
        tree = ast.parse(mod_file.read_text(encoding="utf-8"), filename=str(mod_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for prefix in _FORBIDDEN_ABS_PREFIXES:
                        if _is_package_match(alias.name, prefix):
                            forbidden_edges.append(f"{rel_path.as_posix()} -> {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    module = node.module or ""
                    for prefix in _FORBIDDEN_ABS_PREFIXES:
                        if _is_package_match(module, prefix):
                            forbidden_edges.append(f"{rel_path.as_posix()} -> {module}")
                else:
                    for target in _relative_import_targets(rel_path, node):
                        if not target:
                            continue
                        if target[0] in _FORBIDDEN_SUBSYSTEMS:
                            forbidden_edges.append(f"{rel_path.as_posix()} -> {'.'.join(target)}")
                        elif target not in visited:
                            queue.append(target)

    assert forbidden_edges == [], f"Forbidden transitive imports: {forbidden_edges}"
    assert any(parts[0] == "kernel" for parts in visited)
    assert any(parts[0] == "storage" for parts in visited)
    assert any(parts[0] == "project" for parts in visited)

    # 2. In-process sys.modules delta check (zero subprocess/multiprocessing)
    saved: dict[str, object] = {}
    for key in list(sys.modules):
        if _is_package_match(key, f"{QEXP_V2_PACKAGE}.projections"):
            saved[key] = sys.modules.pop(key)
    before = set(sys.modules)
    try:
        reloaded = importlib.import_module(f"{QEXP_V2_PACKAGE}.projections")
        delta = sorted(set(sys.modules) - before)
        bad_loaded = [
            name for name in delta if any(_is_package_match(name, prefix) for prefix in _FORBIDDEN_ABS_PREFIXES)
        ]
        assert bad_loaded == [], f"Forbidden modules imported at runtime: {bad_loaded}"
        assert reloaded.__all__ == projections.__all__
    finally:
        for key in list(sys.modules):
            if _is_package_match(key, f"{QEXP_V2_PACKAGE}.projections"):
                sys.modules.pop(key, None)
        sys.modules.update(saved)
