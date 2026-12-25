"""Pure static AST architecture and layer-DAG gates for ``qexp_v2``.

The scanner is parameterized by ``(package_root, package_name, legacy_package_name)``
so it enforces identical invariants both during parallel ``qexp_v2`` development
and after the Wave 4 rename to ``qexp``.
"""

from __future__ import annotations

import ast
import functools
import sys
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pytest

from qqtools.plugins import qexp
from qqtools.plugins.qexp import _pkg
from tests.unit.qexp.gates.manifests import (
    GLOBAL_LAYER_PERMITTED_IMPORTS,
    KERNEL_FORBIDDEN_CALLS,
    KERNEL_FORBIDDEN_IMPORTS,
    KERNEL_INTERNAL_LAYERS,
    KERNEL_INTERNAL_PERMITTED_IMPORTS,
    KERNEL_REJECTED_SYMBOLS,
    KERNEL_STDLIB_WHITELIST,
    LANDED_FILES,
    LANDED_SUBSYSTEMS,
    LAZY_INITIALIZER_RELPATHS,
    PHYSICAL_PATH_RESOLVERS,
    RUNNER_NO_MACHINE_RELPATHS,
    STORAGE_FORBIDDEN_PATTERNS,
    STORAGE_INTERNAL_LAYERS,
    STORAGE_INTERNAL_PERMITTED_IMPORTS,
    SUBSYSTEM_LAYERS,
)

PROJECT_ROOT = Path(__file__).resolve().parents[4]
QEXP_ROOT = PROJECT_ROOT / "src" / "qqtools" / "plugins" / "qexp"
QEXP_PACKAGE = "qqtools.plugins.qexp"
LEGACY_QEXP_PACKAGE = "qqtools.plugins.qexp_v2"

_STDLIB_MODULES: frozenset[str] = frozenset(sys.stdlib_module_names)
_UUID_FORBIDDEN_NAMES: frozenset[str] = frozenset({f"uuid{i}" for i in range(1, 9)})
_HEAVY_SUBSYSTEMS: frozenset[str] = frozenset(
    {"project", "machine", "isolation", "projections", "execution", "agent", "app", "entry"}
)
_JSON_FORBIDDEN_ATTRS: frozenset[str] = frozenset({"loads", "dumps", "load", "dump"})
_BANNED_REEXPORT_STDLIB: frozenset[str] = frozenset({"json", "fcntl", "asyncio"})
_PATHLIB_TYPE_NAMES: frozenset[str] = frozenset(
    {"Path", "PosixPath", "WindowsPath", "PurePath", "PurePosixPath", "PureWindowsPath"}
)
_PATHLIB_QUALIFIED_TYPES: frozenset[str] = frozenset({f"pathlib.{name}" for name in _PATHLIB_TYPE_NAMES})
_PATHLIB_PROPAGATING_ATTRS: frozenset[str] = frozenset(
    {"parent", "joinpath", "with_name", "with_stem", "with_suffix", "expanduser", "absolute", "resolve"}
)
_DYNAMIC_LOADER_TARGETS: frozenset[str] = frozenset(
    {
        "__import__",
        "builtins.__import__",
        "importlib.import_module",
        "importlib.__import__",
    }
)


def _is_package_match(name: str, package: str) -> bool:
    return name == package or name.startswith(f"{package}.")


def _parent_prefixes(package: str) -> set[str]:
    parts = package.split(".")
    return {".".join(parts[:i]) for i in range(1, len(parts))}


def _relative_module_exists(package_root: Path, parts: tuple[str, ...]) -> bool:
    if not parts:
        return (package_root / "__init__.py").is_file()
    candidate = package_root.joinpath(*parts)
    return candidate.with_suffix(".py").is_file() or (candidate / "__init__.py").is_file()


def _is_runner_leaf(rel_path: Path) -> bool:
    return (
        len(rel_path.parts) == 2
        and rel_path.parts[0] == "execution"
        and (rel_path.name == "runner.py" or rel_path.name.startswith("runner_"))
    )


def _dotted_name(expr: ast.expr, aliases: dict[str, str]) -> str | None:
    parts: list[str] = []
    cur: ast.expr = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    base = aliases.get(cur.id, cur.id)
    parts.append(base)
    return ".".join(reversed(parts))


@dataclass(slots=True)
class _TreeIndex:
    ordered_imports: list[ast.Import | ast.ImportFrom]
    imports: list[ast.Import]
    import_froms: list[ast.ImportFrom]
    rel_imports: list[ast.ImportFrom]
    fn_import_ids: set[int]
    simple_assigns: list[tuple[str, ast.expr]]
    assigns: list[ast.Assign]
    ann_assigns: list[ast.AnnAssign]
    calls: list[ast.Call]
    attrs: list[ast.Attribute]
    names: list[ast.Name]
    defs: list[ast.FunctionDef | ast.AsyncFunctionDef]
    classes: list[ast.ClassDef]


def _index_tree(tree: ast.AST) -> _TreeIndex:
    ordered_imports: list[ast.Import | ast.ImportFrom] = []
    imports: list[ast.Import] = []
    import_froms: list[ast.ImportFrom] = []
    rel_imports: list[ast.ImportFrom] = []
    fn_import_ids: set[int] = set()
    simple_assigns: list[tuple[str, ast.expr]] = []
    assigns: list[ast.Assign] = []
    ann_assigns: list[ast.AnnAssign] = []
    calls: list[ast.Call] = []
    attrs: list[ast.Attribute] = []
    names: list[ast.Name] = []
    defs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    classes: list[ast.ClassDef] = []

    queue: deque[tuple[ast.AST, bool]] = deque([(tree, False)])
    while queue:
        node, in_fn = queue.popleft()
        if isinstance(node, ast.Import):
            ordered_imports.append(node)
            imports.append(node)
            if in_fn:
                fn_import_ids.add(id(node))
        elif isinstance(node, ast.ImportFrom):
            ordered_imports.append(node)
            import_froms.append(node)
            if node.level > 0:
                rel_imports.append(node)
            if in_fn:
                fn_import_ids.add(id(node))
        elif isinstance(node, ast.Assign):
            if len(node.targets) == 1:
                assigns.append(node)
                if isinstance(node.targets[0], ast.Name):
                    simple_assigns.append((node.targets[0].id, node.value))
        elif isinstance(node, ast.AnnAssign):
            ann_assigns.append(node)
            if isinstance(node.target, ast.Name) and node.value is not None:
                simple_assigns.append((node.target.id, node.value))
        elif isinstance(node, ast.Call):
            calls.append(node)
        elif isinstance(node, ast.Attribute):
            attrs.append(node)
        elif isinstance(node, ast.Name):
            names.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs.append(node)
        elif isinstance(node, ast.ClassDef):
            classes.append(node)

        child_in_fn = in_fn or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for child in ast.iter_child_nodes(node):
            queue.append((child, child_in_fn))

    return _TreeIndex(
        ordered_imports=ordered_imports,
        imports=imports,
        import_froms=import_froms,
        rel_imports=rel_imports,
        fn_import_ids=fn_import_ids,
        simple_assigns=simple_assigns,
        assigns=assigns,
        ann_assigns=ann_assigns,
        calls=calls,
        attrs=attrs,
        names=names,
        defs=defs,
        classes=classes,
    )


def _collect_import_aliases_from_index(idx: _TreeIndex) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for node in idx.ordered_imports:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    top = alias.name.split(".", 1)[0]
                    aliases[top] = top
        elif node.module:
            if node.level == 0:
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    bound = alias.asname or alias.name
                    aliases[bound] = f"{node.module}.{alias.name}"
            else:
                for alias in node.names:
                    if alias.name in _BANNED_REEXPORT_STDLIB:
                        bound = alias.asname or alias.name
                        aliases[bound] = alias.name

    simple_assigns = idx.simple_assigns
    for _ in range(len(simple_assigns) + 1):
        changed = False
        for target_name, value_expr in simple_assigns:
            if target_name in aliases:
                continue
            dotted = _dotted_name(value_expr, aliases)
            if dotted is not None and dotted != target_name:
                aliases[target_name] = dotted
                changed = True
        if not changed:
            break
    return aliases


def _is_type_checking_test(expr: ast.expr, aliases: dict[str, str]) -> bool:
    dotted = _dotted_name(expr, aliases)
    if dotted is not None and (dotted == "TYPE_CHECKING" or dotted.endswith(".TYPE_CHECKING")):
        return True
    return isinstance(expr, ast.Attribute) and expr.attr == "TYPE_CHECKING"


def _nodes_inside_type_checking(tree: ast.AST, aliases: dict[str, str]) -> set[int]:
    inside: set[int] = set()
    stack: list[tuple[ast.AST, bool]] = [(tree, False)]
    while stack:
        node, in_tc = stack.pop()
        if in_tc:
            inside.add(id(node))
        if not in_tc and isinstance(node, ast.If) and _is_type_checking_test(node.test, aliases):
            stack.append((node.test, False))
            for stmt in node.body:
                stack.append((stmt, True))
            for stmt in node.orelse:
                stack.append((stmt, False))
        else:
            for child in ast.iter_child_nodes(node):
                stack.append((child, in_tc))
    return inside


def _matches_forbidden_call(dotted: str | None) -> str | None:
    if dotted is None:
        return None
    for forbidden in KERNEL_FORBIDDEN_CALLS:
        if dotted == forbidden or dotted.endswith(f".{forbidden}"):
            return forbidden
    return None


def _check_kernel_external_import(
    rel: str,
    node: ast.Import | ast.ImportFrom,
    violations: list[str],
) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            name = alias.name
            top = name.split(".", 1)[0]
            if name == "uuid":
                violations.append(
                    f"{rel}:{node.lineno}: kernel non-whitelisted import uuid (use 'from uuid import UUID')"
                )
            elif top in KERNEL_FORBIDDEN_IMPORTS or name in KERNEL_FORBIDDEN_IMPORTS:
                violations.append(f"{rel}:{node.lineno}: kernel forbidden import {name}")
            elif name in KERNEL_STDLIB_WHITELIST:
                continue
            else:
                violations.append(f"{rel}:{node.lineno}: kernel non-whitelisted import {name}")
        return

    module = node.module or ""
    if module == "__future__":
        for alias in node.names:
            if alias.name != "annotations":
                violations.append(f"{rel}:{node.lineno}: kernel non-whitelisted __future__ import {alias.name}")
        return

    top = module.split(".", 1)[0]
    if top in KERNEL_FORBIDDEN_IMPORTS or module in KERNEL_FORBIDDEN_IMPORTS:
        violations.append(f"{rel}:{node.lineno}: kernel forbidden import from {module}")
        return
    if module == "collections":
        for alias in node.names:
            if alias.name != "abc":
                violations.append(
                    f"{rel}:{node.lineno}: kernel non-whitelisted import from collections import {alias.name}"
                )
        return
    if module == "uuid":
        for alias in node.names:
            if alias.name == "*":
                continue
            if alias.name in _UUID_FORBIDDEN_NAMES:
                violations.append(f"{rel}:{node.lineno}: kernel forbidden uuid symbol {alias.name}")
            elif alias.name != "UUID":
                violations.append(f"{rel}:{node.lineno}: kernel non-whitelisted uuid symbol {alias.name}")
        return
    if module in KERNEL_STDLIB_WHITELIST:
        return
    violations.append(f"{rel}:{node.lineno}: kernel non-whitelisted import from {module}")


def _check_kernel_file(
    rel: str,
    mod_name: str,
    tree: ast.AST,
    idx: _TreeIndex,
    aliases: dict[str, str],
    violations: list[str],
) -> None:
    if mod_name not in KERNEL_INTERNAL_LAYERS:
        violations.append(f"{rel}:1: unexpected kernel module {mod_name!r}")
        return

    permitted_siblings = KERNEL_INTERNAL_PERMITTED_IMPORTS[mod_name]
    fn_nodes = idx.fn_import_ids
    tc_nodes = _nodes_inside_type_checking(tree, aliases)
    top_level_stmt_ids = {id(stmt) for stmt in tree.body} if isinstance(tree, ast.Module) else set()

    for node in idx.imports:
        if id(node) in tc_nodes:
            violations.append(f"{rel}:{node.lineno}: kernel TYPE_CHECKING import forbidden")
        elif id(node) in fn_nodes:
            violations.append(f"{rel}:{node.lineno}: kernel lazy in-function import forbidden")
        elif id(node) not in top_level_stmt_ids:
            violations.append(f"{rel}:{node.lineno}: kernel conditional import forbidden")
        _check_kernel_external_import(rel, node, violations)

    for node in idx.import_froms:
        if id(node) in tc_nodes:
            violations.append(f"{rel}:{node.lineno}: kernel TYPE_CHECKING import forbidden")
        elif id(node) in fn_nodes:
            violations.append(f"{rel}:{node.lineno}: kernel lazy in-function import forbidden")
        elif id(node) not in top_level_stmt_ids:
            violations.append(f"{rel}:{node.lineno}: kernel conditional import forbidden")
        if node.level == 0:
            _check_kernel_external_import(rel, node, violations)
        else:
            if node.level > 1:
                violations.append(f"{rel}:{node.lineno}: kernel relative import escapes kernel package")
                continue
            if node.module:
                target = node.module.split(".", 1)[0]
                if target not in permitted_siblings:
                    violations.append(f"{rel}:{node.lineno}: kernel forbidden internal edge {mod_name} -> {target}")
                for alias in node.names:
                    if alias.name == "*":
                        violations.append(f"{rel}:{node.lineno}: kernel wildcard import forbidden")
                    elif alias.name.startswith("_"):
                        violations.append(f"{rel}:{node.lineno}: kernel cross-module underscore import {alias.name}")
            else:
                for alias in node.names:
                    target = alias.name
                    if target == "*" or target.startswith("_"):
                        violations.append(f"{rel}:{node.lineno}: kernel forbidden relative import {alias.name}")
                    elif target not in permitted_siblings:
                        violations.append(f"{rel}:{node.lineno}: kernel forbidden internal edge {mod_name} -> {target}")

    for node in idx.calls:
        dotted = _dotted_name(node.func, aliases)
        matched = _matches_forbidden_call(dotted)
        if matched is not None:
            violations.append(f"{rel}:{node.lineno}: kernel forbidden call {matched} ({dotted})")
        elif isinstance(node.func, ast.Name) and node.func.id in _UUID_FORBIDDEN_NAMES:
            violations.append(f"{rel}:{node.lineno}: kernel forbidden call uuid.{node.func.id}")

    for node in idx.attrs:
        dotted = _dotted_name(node, aliases)
        matched = _matches_forbidden_call(dotted)
        if matched is not None and matched not in {"open", "print"}:
            violations.append(f"{rel}:{node.lineno}: kernel forbidden call {matched} ({dotted})")
        elif dotted in {"builtins.open", "builtins.print"}:
            violations.append(f"{rel}:{node.lineno}: kernel forbidden call {dotted.split('.', 1)[1]} ({dotted})")

    for node in idx.names:
        if not isinstance(node.ctx, ast.Load):
            continue
        if node.id in {"open", "print"}:
            violations.append(f"{rel}:{node.lineno}: kernel forbidden call {node.id} ({node.id})")
        elif node.id in _UUID_FORBIDDEN_NAMES:
            violations.append(f"{rel}:{node.lineno}: kernel forbidden call uuid.{node.id}")
        else:
            matched = _matches_forbidden_call(aliases.get(node.id))
            if matched is not None:
                violations.append(f"{rel}:{node.lineno}: kernel forbidden call {matched} ({aliases[node.id]})")

    for node in idx.defs:
        if node.name in KERNEL_REJECTED_SYMBOLS:
            violations.append(f"{rel}:{node.lineno}: kernel rejected symbol {node.name}")
    for node in idx.classes:
        if node.name in KERNEL_REJECTED_SYMBOLS:
            violations.append(f"{rel}:{node.lineno}: kernel rejected symbol {node.name}")

    if isinstance(tree, ast.Module):
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and target.id in KERNEL_REJECTED_SYMBOLS:
                        violations.append(f"{rel}:{stmt.lineno}: kernel rejected symbol {target.id}")
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                if stmt.target.id in KERNEL_REJECTED_SYMBOLS:
                    violations.append(f"{rel}:{stmt.lineno}: kernel rejected symbol {stmt.target.id}")


def _check_storage_file(
    rel: str,
    mod_name: str,
    idx: _TreeIndex,
    aliases: dict[str, str],
    violations: list[str],
) -> None:
    if mod_name not in STORAGE_INTERNAL_LAYERS:
        violations.append(f"{rel}:1: unexpected storage module {mod_name!r}")
        return

    permitted_siblings = STORAGE_INTERNAL_PERMITTED_IMPORTS[mod_name]
    fn_nodes = idx.fn_import_ids

    for node in idx.imports:
        if id(node) in fn_nodes:
            violations.append(f"{rel}:{node.lineno}: storage lazy in-function import forbidden")
        for alias in node.names:
            top = alias.name.split(".", 1)[0]
            if top not in _STDLIB_MODULES:
                violations.append(f"{rel}:{node.lineno}: storage non-stdlib import {alias.name}")

    for node in idx.import_froms:
        if id(node) in fn_nodes:
            violations.append(f"{rel}:{node.lineno}: storage lazy in-function import forbidden")
        if node.level == 0:
            module = node.module or ""
            top = module.split(".", 1)[0]
            if top not in _STDLIB_MODULES:
                violations.append(f"{rel}:{node.lineno}: storage non-stdlib import from {module}")
            if module == "ctypes":
                for alias in node.names:
                    if alias.name == "_Dirent":
                        violations.append(f"{rel}:{node.lineno}: storage forbidden pattern ctypes._Dirent")
            for alias in node.names:
                if alias.name in {"seekdir", "telldir"}:
                    violations.append(f"{rel}:{node.lineno}: storage forbidden pattern {alias.name}")
        else:
            if node.level > 1:
                violations.append(f"{rel}:{node.lineno}: storage relative import escapes storage package")
                continue
            if node.module:
                target = node.module.split(".", 1)[0]
                if target not in permitted_siblings:
                    violations.append(f"{rel}:{node.lineno}: storage forbidden internal edge {mod_name} -> {target}")
            else:
                for alias in node.names:
                    target = alias.name
                    if target == "*":
                        continue
                    if target not in permitted_siblings:
                        violations.append(
                            f"{rel}:{node.lineno}: storage forbidden internal edge {mod_name} -> {target}"
                        )

    for node in idx.attrs:
        if node.attr in {"seekdir", "telldir"}:
            violations.append(f"{rel}:{node.lineno}: storage forbidden pattern {node.attr}")
        elif node.attr == "_Dirent":
            dotted = _dotted_name(node, aliases)
            if dotted is not None and (dotted == "ctypes._Dirent" or dotted.endswith(".ctypes._Dirent")):
                violations.append(f"{rel}:{node.lineno}: storage forbidden pattern ctypes._Dirent")

    for node in idx.names:
        if node.id in {"seekdir", "telldir"}:
            violations.append(f"{rel}:{node.lineno}: storage forbidden pattern {node.id}")


def _check_cross_subsystem_target(
    rel: str,
    rel_path: Path,
    lineno: int,
    src_subsystem: str | None,
    target_top: str,
    pkg_parts: tuple[str, ...],
    violations: list[str],
) -> None:
    if src_subsystem is None:
        if len(pkg_parts) == 0 and rel == "_pkg.py":
            violations.append(f"{rel}:{lineno}: _pkg.py must have zero intra-package imports (-> {target_top})")
        elif len(pkg_parts) == 0 and rel == "__init__.py":
            if target_top != "_pkg":
                violations.append(
                    f"{rel}:{lineno}: package root __init__.py must stay lazy (cannot import {target_top})"
                )
        else:
            violations.append(f"{rel}:{lineno}: unexpected root module import -> {target_top}")
        return

    if src_subsystem not in GLOBAL_LAYER_PERMITTED_IMPORTS:
        violations.append(f"{rel}:{lineno}: unknown subsystem {src_subsystem!r}")
        return

    if target_top == "_pkg":
        if SUBSYSTEM_LAYERS[src_subsystem] == 0:
            violations.append(f"{rel}:{lineno}: L0 subsystem {src_subsystem} must not import _pkg")
        return

    if (rel in RUNNER_NO_MACHINE_RELPATHS or _is_runner_leaf(rel_path)) and target_top == "machine":
        violations.append(f"{rel}:{lineno}: runner leaf must not import machine ({rel} -> machine)")
        return

    permitted = GLOBAL_LAYER_PERMITTED_IMPORTS[src_subsystem]
    if target_top not in permitted:
        violations.append(f"{rel}:{lineno}: forbidden edge {src_subsystem} -> {target_top}")


def _check_qualified_abs_import(
    rel: str,
    lineno: int,
    qualified: str,
    package_name: str,
    legacy_package_name: str,
    violations: list[str],
    *,
    label: str = "import",
) -> None:
    parent_prefixes = _parent_prefixes(package_name) | _parent_prefixes(legacy_package_name)
    if _is_package_match(qualified, "asyncio"):
        violations.append(f"{rel}:{lineno}: asyncio import forbidden ({qualified})")
    if qualified in parent_prefixes:
        violations.append(f"{rel}:{lineno}: parent namespace {label} forbidden ({qualified})")
    if package_name != legacy_package_name and _is_package_match(qualified, legacy_package_name):
        violations.append(f"{rel}:{lineno}: legacy {label} forbidden ({qualified})")
    if _is_package_match(qualified, package_name):
        violations.append(f"{rel}:{lineno}: hardcoded absolute intra-package {label} forbidden ({qualified})")


def _is_package_root_fstring(expr: ast.expr, param_name: str) -> bool:
    """Match strictly ``f"{PACKAGE_ROOT}.{<param_name>}"`` with zero conversions or format specs."""
    if not isinstance(expr, ast.JoinedStr) or len(expr.values) != 3:
        return False
    first, sep, last = expr.values
    return (
        isinstance(first, ast.FormattedValue)
        and isinstance(first.value, ast.Name)
        and first.value.id == "PACKAGE_ROOT"
        and first.conversion == -1
        and first.format_spec is None
        and isinstance(sep, ast.Constant)
        and sep.value == "."
        and isinstance(last, ast.FormattedValue)
        and isinstance(last.value, ast.Name)
        and last.value.id == param_name
        and last.conversion == -1
        and last.format_spec is None
    )


def _audited_root_import_module_call_ids(tree: ast.AST, aliases: dict[str, str]) -> set[int]:
    """Return ``id(node)`` of ``import_module(...)`` calls allowed inside top-level ``__getattr__``."""
    allowed_calls: set[int] = set()
    if not isinstance(tree, ast.Module):
        return allowed_calls

    for stmt in tree.body:
        if not (isinstance(stmt, ast.FunctionDef) and stmt.name == "__getattr__"):
            continue
        pos_args = (*stmt.args.posonlyargs, *stmt.args.args)
        if len(pos_args) != 1:
            continue
        param_name = pos_args[0].arg
        # Track variables assigned ONLY from an exact unformatted `f"{PACKAGE_ROOT}.{name}"` inside __getattr__.
        assignments: dict[str, list[ast.expr]] = {}
        for node in ast.walk(stmt):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                assignments.setdefault(node.targets[0].id, []).append(node.value)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                assignments.setdefault(node.target.id, []).append(node.value)
        safe_target_vars = {
            name
            for name, exprs in assignments.items()
            if exprs and all(_is_package_root_fstring(e, param_name) for e in exprs)
        }
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Call):
                continue
            dotted = _dotted_name(node.func, aliases)
            if dotted != "importlib.import_module":
                continue
            if len(node.args) != 1 or node.keywords:
                continue
            arg = node.args[0]
            if _is_package_root_fstring(arg, param_name) or (isinstance(arg, ast.Name) and arg.id in safe_target_vars):
                allowed_calls.add(id(node))
    return allowed_calls


def _check_dynamic_loading(
    rel: str,
    tree: ast.AST,
    idx: _TreeIndex,
    aliases: dict[str, str],
    violations: list[str],
) -> None:
    is_root_init = rel == "__init__.py"
    allowed_call_ids = _audited_root_import_module_call_ids(tree, aliases) if is_root_init else set()
    allowed_func_ids: set[int] = set()
    if allowed_call_ids:
        for node in idx.calls:
            if id(node) in allowed_call_ids:
                allowed_func_ids.add(id(node.func))
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    allowed_func_ids.add(id(node.func.value))

    for node in idx.imports:
        for alias in node.names:
            name = alias.name
            if name == "importlib" or name.startswith("importlib."):
                if not is_root_init:
                    violations.append(f"{rel}:{node.lineno}: dynamic import forbidden ({name})")

    for node in idx.import_froms:
        if node.level != 0 or not node.module:
            continue
        module = node.module
        if module == "importlib":
            for alias in node.names:
                qualified = f"{module}.{alias.name}"
                if qualified == "importlib.import_module" and is_root_init:
                    continue
                violations.append(f"{rel}:{node.lineno}: dynamic import forbidden ({qualified})")
        elif module.startswith("importlib.") and not is_root_init:
            violations.append(f"{rel}:{node.lineno}: dynamic import forbidden (from {module})")
        elif module == "builtins":
            for alias in node.names:
                if alias.name == "__import__":
                    violations.append(f"{rel}:{node.lineno}: dynamic import forbidden (builtins.__import__)")

    for node in idx.calls:
        dotted = _dotted_name(node.func, aliases)
        if dotted in _DYNAMIC_LOADER_TARGETS and id(node) not in allowed_call_ids:
            violations.append(f"{rel}:{node.lineno}: dynamic import forbidden ({dotted})")

    for node in idx.attrs:
        dotted = _dotted_name(node, aliases)
        if dotted in _DYNAMIC_LOADER_TARGETS and id(node) not in allowed_func_ids:
            violations.append(f"{rel}:{node.lineno}: dynamic import forbidden ({dotted})")

    for node in idx.names:
        if not isinstance(node.ctx, ast.Load):
            continue
        resolved = aliases.get(node.id, node.id)
        if resolved in _DYNAMIC_LOADER_TARGETS and id(node) not in allowed_func_ids:
            violations.append(f"{rel}:{node.lineno}: dynamic import forbidden ({resolved})")


def _check_parent_package_access(
    rel: str,
    idx: _TreeIndex,
    aliases: dict[str, str],
    package_name: str,
    legacy_package_name: str,
    violations: list[str],
) -> None:
    parent_prefixes = _parent_prefixes(package_name) | _parent_prefixes(legacy_package_name)
    for node in idx.attrs:
        dotted = _dotted_name(node, aliases)
        if dotted is not None:
            if package_name != legacy_package_name and _is_package_match(dotted, legacy_package_name):
                violations.append(f"{rel}:{node.lineno}: legacy package access forbidden ({dotted})")
            if _is_package_match(dotted, package_name):
                violations.append(f"{rel}:{node.lineno}: hardcoded absolute intra-package access forbidden ({dotted})")
    for node in idx.calls:
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            base = _dotted_name(node.args[0], aliases)
            if base in parent_prefixes:
                combined = f"{base}.{node.args[1].value}"
                _check_qualified_abs_import(
                    rel,
                    node.lineno,
                    combined,
                    package_name,
                    legacy_package_name,
                    violations,
                    label="package access",
                )


def _check_fcntl_rules(
    rel: str,
    src_subsystem: str | None,
    idx: _TreeIndex,
    aliases: dict[str, str],
    violations: list[str],
) -> None:
    check_flock = rel != "storage/locks.py"
    check_isolation = src_subsystem == "isolation"
    if check_isolation:
        for node in idx.imports:
            for alias in node.names:
                if _is_package_match(alias.name, "fcntl"):
                    violations.append(f"{rel}:{node.lineno}: fcntl import forbidden in isolation/")
    for node in idx.import_froms:
        if node.level == 0 and node.module and _is_package_match(node.module, "fcntl"):
            if check_isolation:
                violations.append(f"{rel}:{node.lineno}: fcntl import forbidden in isolation/")
            elif check_flock:
                for alias in node.names:
                    if alias.name == "flock" or alias.name == "*":
                        violations.append(f"{rel}:{node.lineno}: raw fcntl.flock forbidden outside storage/locks.py")
    if check_isolation or check_flock:
        for node in idx.attrs:
            dotted = _dotted_name(node, aliases)
            if check_isolation and dotted is not None and _is_package_match(dotted, "fcntl"):
                violations.append(f"{rel}:{node.lineno}: fcntl import forbidden in isolation/")
            elif check_flock and (dotted == "fcntl.flock" or (dotted is not None and dotted.endswith(".fcntl.flock"))):
                violations.append(f"{rel}:{node.lineno}: raw fcntl.flock forbidden outside storage/locks.py")
    if check_flock:
        for node in idx.calls:
            dotted = _dotted_name(node.func, aliases)
            if dotted == "fcntl.flock" or (dotted is not None and dotted.endswith(".fcntl.flock")):
                violations.append(f"{rel}:{node.lineno}: raw fcntl.flock forbidden outside storage/locks.py")


def _is_pathlib_type_expr(expr: ast.expr, aliases: dict[str, str]) -> bool:
    dotted = _dotted_name(expr, aliases)
    if dotted in _PATHLIB_QUALIFIED_TYPES or dotted in _PATHLIB_TYPE_NAMES:
        return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        return _is_pathlib_type_expr(expr.left, aliases) or _is_pathlib_type_expr(expr.right, aliases)
    return False


def _is_pathlib_expr(
    expr: ast.expr,
    aliases: dict[str, str],
    path_vars: set[str],
    path_attrs: set[str],
) -> bool:
    if _is_pathlib_type_expr(expr, aliases):
        return True
    if isinstance(expr, ast.Name) and expr.id in path_vars:
        return True
    if isinstance(expr, ast.Call):
        if _is_pathlib_type_expr(expr.func, aliases):
            return True
        if isinstance(expr.func, ast.Attribute) and expr.func.attr in _PATHLIB_PROPAGATING_ATTRS:
            return _is_pathlib_expr(expr.func.value, aliases, path_vars, path_attrs)
    if isinstance(expr, ast.Attribute):
        if expr.attr in path_attrs:
            return True
        if expr.attr in _PATHLIB_PROPAGATING_ATTRS:
            return _is_pathlib_expr(expr.value, aliases, path_vars, path_attrs)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        return _is_pathlib_expr(expr.left, aliases, path_vars, path_attrs)
    return False


def _collect_path_vars(idx: _TreeIndex, aliases: dict[str, str]) -> tuple[set[str], set[str]]:
    path_vars: set[str] = set()
    path_attrs: set[str] = set()
    assigns: list[tuple[str, ast.expr]] = []
    attr_assigns: list[tuple[str, ast.expr]] = []

    for node in idx.defs:
        all_args = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
        for arg in all_args:
            if arg.annotation is not None and _is_pathlib_type_expr(arg.annotation, aliases):
                path_vars.add(arg.arg)
    for node in idx.classes:
        for stmt in node.body:
            if (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and _is_pathlib_type_expr(stmt.annotation, aliases)
            ):
                path_attrs.add(stmt.target.id)
    for node in idx.ann_assigns:
        if isinstance(node.target, ast.Name):
            if _is_pathlib_type_expr(node.annotation, aliases):
                path_vars.add(node.target.id)
            elif node.value is not None:
                assigns.append((node.target.id, node.value))
        elif isinstance(node.target, ast.Attribute):
            if _is_pathlib_type_expr(node.annotation, aliases):
                path_attrs.add(node.target.attr)
            elif node.value is not None:
                attr_assigns.append((node.target.attr, node.value))
    for node in idx.assigns:
        target = node.targets[0]
        if isinstance(target, ast.Name):
            assigns.append((target.id, node.value))
        elif isinstance(target, ast.Attribute):
            attr_assigns.append((target.attr, node.value))

    for _ in range(len(assigns) + len(attr_assigns) + 1):
        changed = False
        for name, value in assigns:
            if name not in path_vars and _is_pathlib_expr(value, aliases, path_vars, path_attrs):
                path_vars.add(name)
                changed = True
        for attr_name, value in attr_assigns:
            if attr_name not in path_attrs and _is_pathlib_expr(value, aliases, path_vars, path_attrs):
                path_attrs.add(attr_name)
                changed = True
        if not changed:
            break
    return path_vars, path_attrs


def _check_json_and_resolve_rules(
    rel: str,
    idx: _TreeIndex,
    aliases: dict[str, str],
    violations: list[str],
) -> None:
    check_json = rel != "storage/codec.py"
    resolver = PHYSICAL_PATH_RESOLVERS.get(rel)
    allowed = {id(node) for fn in idx.defs if fn.name == resolver and fn.col_offset == 0 for node in ast.walk(fn)}
    path_vars, path_attrs = _collect_path_vars(idx, aliases)
    # A path obtained from an untyped layout field can escape type propagation.
    strict_resolves = {
        id(call.func)
        for call in idx.calls
        if isinstance(call.func, ast.Attribute)
        and call.func.attr == "resolve"
        and any(kw.arg == "strict" for kw in call.keywords)
    }
    for call in idx.calls:
        if id(call) not in allowed and _dotted_name(call.func, aliases) in {
            "os.path.realpath",
            "posixpath.realpath",
            "ntpath.realpath",
        }:
            violations.append(f"{rel}:{call.lineno}: realpath() forbidden in {rel}")

    if check_json:
        for node in idx.imports:
            for alias in node.names:
                if _is_package_match(alias.name, "json"):
                    violations.append(f"{rel}:{node.lineno}: json import forbidden outside storage/codec.py")
        for node in idx.import_froms:
            if node.level == 0 and node.module and _is_package_match(node.module, "json"):
                violations.append(f"{rel}:{node.lineno}: json import forbidden outside storage/codec.py")
        for node in idx.calls:
            dotted = _dotted_name(node.func, aliases)
            if dotted is not None and dotted.startswith("json."):
                attr = dotted.split(".", 1)[1]
                if attr in _JSON_FORBIDDEN_ATTRS:
                    violations.append(f"{rel}:{node.lineno}: json.{attr} forbidden outside storage/codec.py")

    for node in idx.attrs:
        if check_json:
            dotted = _dotted_name(node, aliases)
            if dotted is not None and dotted.startswith("json."):
                attr = dotted.split(".", 1)[1]
                if attr in _JSON_FORBIDDEN_ATTRS:
                    violations.append(f"{rel}:{node.lineno}: json.{attr} forbidden outside storage/codec.py")
        if (
            id(node) not in allowed
            and node.attr == "resolve"
            and (id(node) in strict_resolves or _is_pathlib_expr(node.value, aliases, path_vars, path_attrs))
        ):
            violations.append(f"{rel}:{node.lineno}: Path.resolve() forbidden in {rel}")


def _module_key_from_relpath(rel_path: Path) -> tuple[str, ...]:
    if rel_path.name == "__init__.py":
        return rel_path.parts[:-1]
    return (*rel_path.parts[:-1], rel_path.stem)


@dataclass(slots=True)
class _ParsedFile:
    rel_path: Path
    rel: str
    mod_key: tuple[str, ...]
    pkg_parts: tuple[str, ...]
    src_subsystem: str | None
    tree: ast.AST
    idx: _TreeIndex
    local_aliases: dict[str, str]


def _propagate_reexport_bindings(parsed_files: list[_ParsedFile]) -> dict[tuple[str, ...], dict[str, str]]:
    """Map each module key -> {exported_name: resolved_target_module_or_symbol} for relative re-export tracking."""
    # Keep a fresh copy per module so local_aliases are never mutated during fixed-point propagation.
    raw_aliases: dict[tuple[str, ...], dict[str, str]] = {pf.mod_key: dict(pf.local_aliases) for pf in parsed_files}
    rel_import_specs: list[tuple[tuple[str, ...], list[tuple[tuple[str, ...], tuple[tuple[str, str], ...]]]]] = []
    for pf in parsed_files:
        specs: list[tuple[tuple[str, ...], tuple[tuple[str, str], ...]]] = []
        for node in pf.idx.rel_imports:
            up = node.level - 1
            if up > len(pf.pkg_parts):
                continue
            base_pkg = pf.pkg_parts[: len(pf.pkg_parts) - up]
            target_parts = (*base_pkg, *node.module.split(".")) if node.module else base_pkg
            pairs = tuple((alias.name, alias.asname or alias.name) for alias in node.names if alias.name != "*")
            if pairs:
                specs.append((target_parts, pairs))
        if specs:
            rel_import_specs.append((pf.mod_key, specs))

    # Propagate relative re-exports across modules (fixed point).
    for _ in range(len(parsed_files) + 1):
        changed = False
        for mod_key, specs in rel_import_specs:
            bindings = raw_aliases[mod_key]
            for target_parts, pairs in specs:
                target_bindings = raw_aliases.get(target_parts)
                if not target_bindings:
                    continue
                for orig_name, local_name in pairs:
                    resolved = target_bindings.get(orig_name)
                    if resolved is not None and bindings.get(local_name) != resolved:
                        bindings[local_name] = resolved
                        changed = True
        if not changed:
            break
    return raw_aliases


def scan_package_layer_violations(
    package_root: Path,
    package_name: str,
    *,
    legacy_package_name: str = LEGACY_QEXP_PACKAGE,
) -> list[str]:
    """Scan ``package_root`` for architecture, DAG, purity, and import-hygiene violations."""
    violations: list[str] = []
    if not package_root.is_dir():
        return [f"{package_root}: package root directory does not exist"]

    parsed_files: list[_ParsedFile] = []
    paths = sorted(package_root.rglob("*.py"))
    if len(paths) < 16:
        sources = [path.read_text(encoding="utf-8") for path in paths]
    else:
        with ThreadPoolExecutor(max_workers=min(16, len(paths))) as pool:
            sources = list(pool.map(lambda p: p.read_text(encoding="utf-8"), paths))
    for path, source in zip(paths, sources, strict=True):
        rel_path = path.relative_to(package_root)
        rel = rel_path.as_posix()
        pkg_parts = rel_path.parts[:-1]
        src_subsystem = pkg_parts[0] if pkg_parts else None
        tree = ast.parse(source, filename=str(path))
        idx = _index_tree(tree)
        local_aliases = _collect_import_aliases_from_index(idx)
        parsed_files.append(
            _ParsedFile(
                rel_path=rel_path,
                rel=rel,
                mod_key=_module_key_from_relpath(rel_path),
                pkg_parts=pkg_parts,
                src_subsystem=src_subsystem,
                tree=tree,
                idx=idx,
                local_aliases=local_aliases,
            )
        )

    reexport_bindings = _propagate_reexport_bindings(parsed_files)

    for pf in parsed_files:
        rel_path = pf.rel_path
        rel = pf.rel
        pkg_parts = pf.pkg_parts
        src_subsystem = pf.src_subsystem
        tree = pf.tree
        idx = pf.idx

        # Merge resolved relative re-export bindings while preserving local_aliases precedence.
        aliases = dict(pf.local_aliases)
        for name, target in reexport_bindings.get(pf.mod_key, {}).items():
            aliases.setdefault(name, target)
        fn_nodes = idx.fn_import_ids
        is_lazy_init = rel in LAZY_INITIALIZER_RELPATHS

        for node in idx.imports:
            for alias in node.names:
                _check_qualified_abs_import(
                    rel,
                    node.lineno,
                    alias.name,
                    package_name,
                    legacy_package_name,
                    violations,
                )

        for node in idx.import_froms:
            module = node.module or ""
            if any(alias.name == "*" for alias in node.names):
                violations.append(f"{rel}:{node.lineno}: wildcard import forbidden")
            if node.level == 0:
                if module:
                    _check_qualified_abs_import(
                        rel,
                        node.lineno,
                        module,
                        package_name,
                        legacy_package_name,
                        violations,
                    )
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    qualified = f"{module}.{alias.name}" if module else alias.name
                    _check_qualified_abs_import(
                        rel,
                        node.lineno,
                        qualified,
                        package_name,
                        legacy_package_name,
                        violations,
                    )
            else:
                up = node.level - 1
                if up > len(pkg_parts):
                    violations.append(f"{rel}:{node.lineno}: relative import escapes package root")
                    continue
                base_pkg = pkg_parts[: len(pkg_parts) - up]
                target_mod_parts = (*base_pkg, *module.split(".")) if module else base_pkg
                target_exports = reexport_bindings.get(target_mod_parts, {})
                for alias in node.names:
                    resolved_origin = target_exports.get(alias.name, alias.name)
                    if (
                        _is_package_match(resolved_origin, "json") or alias.name == "json"
                    ) and rel != "storage/codec.py":
                        violations.append(
                            f"{rel}:{node.lineno}: json import forbidden outside storage/codec.py (relative re-export)"
                        )
                    elif (
                        _is_package_match(resolved_origin, "fcntl") or alias.name == "fcntl"
                    ) and rel != "storage/locks.py":
                        if src_subsystem == "isolation":
                            violations.append(f"{rel}:{node.lineno}: fcntl import forbidden in isolation/")
                        else:
                            violations.append(
                                f"{rel}:{node.lineno}: fcntl import forbidden outside storage/locks.py (relative re-export)"
                            )
                    elif _is_package_match(resolved_origin, "asyncio") or alias.name == "asyncio":
                        violations.append(f"{rel}:{node.lineno}: asyncio import forbidden (relative re-export)")
                if module:
                    target_parts = (*base_pkg, *module.split("."))
                    _check_cross_subsystem_target(
                        rel,
                        rel_path,
                        node.lineno,
                        src_subsystem,
                        target_parts[0],
                        pkg_parts,
                        violations,
                    )
                    if not _relative_module_exists(package_root, target_parts):
                        violations.append(f"{rel}:{node.lineno}: unresolved_relative_target {'.' * node.level}{module}")
                    if is_lazy_init and id(node) not in fn_nodes and target_parts[0] in _HEAVY_SUBSYSTEMS:
                        violations.append(
                            f"{rel}:{node.lineno}: lazy initializer must not eagerly import heavy subsystem "
                            f"{target_parts[0]}"
                        )
                else:
                    for alias in node.names:
                        if alias.name == "*":
                            target_top = base_pkg[0] if base_pkg else ""
                            if target_top:
                                _check_cross_subsystem_target(
                                    rel,
                                    rel_path,
                                    node.lineno,
                                    src_subsystem,
                                    target_top,
                                    pkg_parts,
                                    violations,
                                )
                            continue
                        target_parts = (*base_pkg, alias.name)
                        _check_cross_subsystem_target(
                            rel,
                            rel_path,
                            node.lineno,
                            src_subsystem,
                            target_parts[0],
                            pkg_parts,
                            violations,
                        )
                        if not _relative_module_exists(package_root, target_parts):
                            violations.append(
                                f"{rel}:{node.lineno}: unresolved_relative_target {'.' * node.level}{alias.name}"
                            )
                        if is_lazy_init and id(node) not in fn_nodes and target_parts[0] in _HEAVY_SUBSYSTEMS:
                            violations.append(
                                f"{rel}:{node.lineno}: lazy initializer must not eagerly import heavy subsystem "
                                f"{target_parts[0]}"
                            )

        _check_dynamic_loading(rel, tree, idx, aliases, violations)
        _check_parent_package_access(rel, idx, aliases, package_name, legacy_package_name, violations)
        _check_fcntl_rules(rel, src_subsystem, idx, aliases, violations)
        _check_json_and_resolve_rules(rel, idx, aliases, violations)

        if src_subsystem == "kernel":
            if len(pkg_parts) != 1:
                violations.append(f"{rel}:1: unexpected nested package under kernel/")
            else:
                _check_kernel_file(rel, rel_path.stem, tree, idx, aliases, violations)
        elif src_subsystem == "storage":
            if len(pkg_parts) != 1:
                violations.append(f"{rel}:1: unexpected nested package under storage/")
            else:
                _check_storage_file(rel, rel_path.stem, idx, aliases, violations)

    return sorted(set(violations))


# ---------------------------------------------------------------------------
# Real qexp package gates
# ---------------------------------------------------------------------------


def test_pkg_metadata_and_module_path() -> None:
    assert _pkg.PACKAGE_ROOT == QEXP_PACKAGE
    assert _pkg.module_path("entry.worker") == f"{QEXP_PACKAGE}.entry.worker"
    assert _pkg.module_path(".kernel.ids") == f"{QEXP_PACKAGE}.kernel.ids"

    for bad in ("", " ", "   ", ".", "...", "entry..worker", "entry.worker.", "entry.worker ", "entry/worker", "1bad"):
        with pytest.raises(ValueError):
            _pkg.module_path(bad)


def test_qexp_init_is_lazy_pep562() -> None:
    assert qexp.__all__ == ("PACKAGE_ROOT",)
    assert qexp.PACKAGE_ROOT == QEXP_PACKAGE

    init_path = QEXP_ROOT / "__init__.py"
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    fn_names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert {"__getattr__", "__dir__"}.issubset(fn_names)

    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level > 0:
            assert node.module == "_pkg"

    with pytest.raises(AttributeError):
        _ = qexp.nonexistent_attribute_xyz

    for name in (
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
    ):
        assert name in dir(qexp)
        if not (QEXP_ROOT / name).exists():
            assert f"{QEXP_PACKAGE}.{name}" not in sys.modules
            with pytest.raises(AttributeError):
                getattr(qexp, name)


@functools.lru_cache(maxsize=1)
def _live_qexp_layer_violations() -> tuple[str, ...]:
    """Cache the single live scan shared by ``test_qexp_passes_layer_dag`` and ``test_qexp_no_legacy_imports``."""
    return tuple(
        scan_package_layer_violations(
            QEXP_ROOT,
            QEXP_PACKAGE,
            legacy_package_name=LEGACY_QEXP_PACKAGE,
        )
    )


def test_qexp_passes_layer_dag() -> None:
    assert list(_live_qexp_layer_violations()) == []


def test_qexp_no_legacy_imports() -> None:
    violations = _live_qexp_layer_violations()
    assert [v for v in violations if "legacy import" in v] == []


def test_qexp_landed_subsystems_consistent() -> None:
    present = frozenset(p.name for p in QEXP_ROOT.iterdir() if p.is_dir() and not p.name.startswith("__"))
    assert present == LANDED_SUBSYSTEMS


def test_qexp_landed_files_consistent() -> None:
    present = frozenset(p.relative_to(QEXP_ROOT).as_posix() for p in QEXP_ROOT.rglob("*.py"))
    missing = sorted(LANDED_FILES - present)
    unexpected = sorted(present - LANDED_FILES)
    assert missing == [], f"missing expected landed files: {missing}"
    assert unexpected == [], f"unexpected unmanifested files: {unexpected}"


def test_manifest_constants_integrity() -> None:
    assert len(KERNEL_STDLIB_WHITELIST) == 12
    assert set(KERNEL_INTERNAL_LAYERS) == set(KERNEL_INTERNAL_PERMITTED_IMPORTS)
    assert set(STORAGE_INTERNAL_LAYERS) == set(STORAGE_INTERNAL_PERMITTED_IMPORTS)
    assert set(SUBSYSTEM_LAYERS) == set(GLOBAL_LAYER_PERMITTED_IMPORTS)
    assert STORAGE_FORBIDDEN_PATTERNS == frozenset({"ctypes._Dirent", "seekdir", "telldir"})

    for mod, deps in KERNEL_INTERNAL_PERMITTED_IMPORTS.items():
        for dep in deps:
            assert KERNEL_INTERNAL_LAYERS[dep] < KERNEL_INTERNAL_LAYERS[mod], f"kernel DAG violation {mod} -> {dep}"

    for mod, deps in STORAGE_INTERNAL_PERMITTED_IMPORTS.items():
        for dep in deps:
            assert STORAGE_INTERNAL_LAYERS[dep] < STORAGE_INTERNAL_LAYERS[mod], f"storage DAG violation {mod} -> {dep}"


# ---------------------------------------------------------------------------
# Synthetic positive and negative fixture self-tests
# ---------------------------------------------------------------------------


def _write_files(root: Path, files: dict[str, str]) -> Path:
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return root


def _make_clean_synthetic_tree(root: Path) -> Path:
    return _write_files(
        root,
        {
            "__init__.py": (
                "from __future__ import annotations\n"
                "from importlib import import_module\n"
                "from ._pkg import PACKAGE_ROOT\n"
                "def __getattr__(name: str):\n"
                "    return import_module(f'{PACKAGE_ROOT}.{name}')\n"
                "__all__ = ('PACKAGE_ROOT',)\n"
            ),
            "_pkg.py": "PACKAGE_ROOT = __package__\n",
            "kernel/__init__.py": "from .ids import x\n",
            "kernel/errors.py": "from __future__ import annotations\nfrom enum import StrEnum\n",
            "kernel/ids.py": "from collections.abc import Mapping\nfrom uuid import UUID\nfrom .errors import StrEnum\nx = 1\n",
            "kernel/algebra.py": "from .errors import StrEnum\nfrom .ids import x\n",
            "kernel/models.py": "from .algebra import x\nfrom .clock import y\n",
            "kernel/clock.py": "from .ids import x\ny = x\n",
            "kernel/policies.py": "from .models import x\n",
            "storage/__init__.py": "from .locks import lock\n",
            "storage/errors.py": "class StorageError(Exception): pass\n",
            "storage/codec.py": "import json\nfrom .errors import StorageError\ndef encode(v):\n    return json.dumps(v)\n",
            "storage/store.py": "import os\nfrom .codec import encode\nfrom .errors import StorageError\n",
            "storage/locks.py": "import fcntl\nfrom .errors import StorageError\nfrom .store import os\ndef lock(fd): fcntl.flock(fd, fcntl.LOCK_EX)\n",
            "storage/os_env.py": "from pathlib import Path\ndef classify_filesystem_mount(p: Path): return p.resolve()\n",
            "app/project_path.py": "from pathlib import Path\ndef resolve_project_path(p: Path): return p.resolve()\n",
            "project/__init__.py": "from ..kernel import ids\nfrom ..storage import locks\nfrom .._pkg import PACKAGE_ROOT\n",
            "project/registration.py": "def norm(p: str) -> str:\n    return p\n",
            "project/machine_paths.py": (
                "class MachinePaths:\n    def resolve(self) -> str:\n        return '.'\nx = MachinePaths().resolve()\n"
            ),
            "machine/__init__.py": "from ..kernel import ids\nfrom ..storage import locks\n",
            "machine/registry.py": "def norm(p: str) -> str:\n    return p\n",
            "isolation/__init__.py": "from ..kernel import ids\nfrom ..storage import locks\n",
            "projections/__init__.py": "from ..kernel import ids\nfrom ..storage import locks\nfrom ..project import ids as p\n",
            "execution/__init__.py": "def __getattr__(name: str):\n    from ..kernel import ids\n    return ids\n",
            "execution/launch_gate.py": "from ..kernel import ids\nfrom ..storage import locks\n",
            "execution/runner_port.py": "from ..kernel import ids\nfrom ..storage import locks\n",
            "execution/supervisor.py": "from ..kernel import ids\nfrom ..storage import locks\nfrom ..machine import registry\n",
            "agent/__init__.py": "def __getattr__(name: str):\n    return name\n",
            "agent/daemon.py": "from ..kernel import ids\nfrom ..storage import locks\nfrom ..machine import ids as m\nfrom ..isolation import ids as i\nfrom ..execution import launch_gate as e\n",
            "app/__init__.py": "from ..agent import daemon as m\nfrom ..projections import p\n",
            "app/cli/__init__.py": "",
            "app/notifications/__init__.py": "",
            "app/progress/__init__.py": "",
            "entry/__init__.py": "from ..app import m\n",
        },
    )


def test_synthetic_clean_tree_passes_with_tmp_path(tmp_path: Path) -> None:
    pkg = _make_clean_synthetic_tree(tmp_path / "qexp_v2")
    assert (
        scan_package_layer_violations(pkg, "qqtools.plugins.qexp_v2", legacy_package_name="qqtools.plugins.qexp") == []
    )


def test_synthetic_renamed_package_root_parameterization(tmp_path: Path) -> None:
    pkg = _make_clean_synthetic_tree(tmp_path / "qexp")
    assert scan_package_layer_violations(pkg, "qqtools.plugins.qexp", legacy_package_name="qqtools.plugins.qexp") == []

    _write_files(
        pkg,
        {
            "project/abs_bad.py": "from qqtools.plugins.qexp.kernel import ids\n",
            "project/parent_bad.py": "from qqtools.plugins import qexp as old\n",
        },
    )
    violations = scan_package_layer_violations(
        pkg,
        "qqtools.plugins.qexp",
        legacy_package_name="qqtools.plugins.qexp",
    )
    assert any("hardcoded absolute intra-package import" in v and "project/abs_bad.py" in v for v in violations)
    assert any("hardcoded absolute intra-package import" in v and "project/parent_bad.py" in v for v in violations)


def test_synthetic_parent_package_and_dynamic_loading_bypasses_caught(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "qexp_v2",
        {
            "project/legacy_alias.py": "from qqtools.plugins import qexp as old\n",
            "project/v2_alias.py": "from qqtools.plugins import qexp_v2 as v\nm = v.machine\n",
            "project/parent_attr.py": "from qqtools import plugins as p\nx = p.qexp\ny = p.qexp_v2\n",
            "project/parent_star.py": "from qqtools.plugins import *\n",
            "project/dunder_import.py": '__import__("qqtools.plugins.qexp")\n',
            "project/importlib_call.py": 'import importlib\nimportlib.import_module("qqtools.plugins.qexp")\n',
            "project/importlib_alias.py": 'from importlib import import_module as im\nim("qqtools.plugins.qexp")\n',
            "project/__init__.py": "from qqtools.plugins import qexp as old\nfrom qqtools.plugins import qexp_v2 as v\n",
        },
    )
    violations = scan_package_layer_violations(
        pkg, "qqtools.plugins.qexp_v2", legacy_package_name="qqtools.plugins.qexp"
    )
    joined = "\n".join(violations)
    assert any("project/legacy_alias.py" in v and "legacy import forbidden" in v for v in violations)
    assert any(
        "project/v2_alias.py" in v and "hardcoded absolute intra-package import forbidden" in v for v in violations
    )
    assert any("project/parent_attr.py" in v and "legacy package access forbidden" in v for v in violations)
    assert any(
        "project/parent_attr.py" in v and "hardcoded absolute intra-package access forbidden" in v for v in violations
    )
    assert any("project/parent_star.py" in v and "wildcard import forbidden" in v for v in violations)
    assert any("project/dunder_import.py" in v and "dynamic import forbidden" in v for v in violations)
    assert any("project/importlib_call.py" in v and "dynamic import forbidden" in v for v in violations)
    assert any("project/importlib_alias.py" in v and "dynamic import forbidden" in v for v in violations)
    assert "project/__init__.py" in joined
    assert any("project/__init__.py" in v and "legacy import forbidden" in v for v in violations)
    assert any(
        "project/__init__.py" in v and "hardcoded absolute intra-package import forbidden" in v for v in violations
    )


def test_synthetic_two_file_parent_reexport_getattr_alias_and_root_deferred_loader_caught(tmp_path: Path) -> None:
    # Two-file parent namespace re-export: project/bridge.py -> project/a.py
    pkg_reexport = _make_clean_synthetic_tree(tmp_path / "reexport")
    _write_files(
        pkg_reexport,
        {
            "project/bridge.py": "from qqtools import plugins\n",
            "project/a.py": "from .bridge import plugins as p\nold = p.qexp\n",
        },
    )
    v_reexport = scan_package_layer_violations(
        pkg_reexport, "qqtools.plugins.qexp_v2", legacy_package_name="qqtools.plugins.qexp"
    )
    assert any("project/bridge.py" in v and "parent namespace import forbidden" in v for v in v_reexport)

    # Aliased getattr: get = getattr; old = get(p, "qexp")
    pkg_getattr = _make_clean_synthetic_tree(tmp_path / "getattr_alias")
    _write_files(
        pkg_getattr,
        {
            "project/a.py": 'from qqtools import plugins as p\nget = getattr\nold = get(p, "qexp")\n',
        },
    )
    v_getattr = scan_package_layer_violations(
        pkg_getattr, "qqtools.plugins.qexp_v2", legacy_package_name="qqtools.plugins.qexp"
    )
    assert any("project/a.py" in v and "parent namespace import forbidden" in v for v in v_getattr)

    # Deferred unauthorized import_module inside root __init__.py outside __getattr__
    pkg_root_deferred = _make_clean_synthetic_tree(tmp_path / "root_deferred")
    _write_files(
        pkg_root_deferred,
        {
            "__init__.py": (
                "from __future__ import annotations\n"
                "from importlib import import_module\n"
                "from ._pkg import PACKAGE_ROOT\n"
                "def __getattr__(name: str):\n"
                "    return import_module(f'{PACKAGE_ROOT}.{name}')\n"
                "def old():\n"
                '    return import_module("qqtools.plugins.qexp")\n'
                "__all__ = ('PACKAGE_ROOT',)\n"
            ),
        },
    )
    v_root = scan_package_layer_violations(
        pkg_root_deferred, "qqtools.plugins.qexp_v2", legacy_package_name="qqtools.plugins.qexp"
    )
    assert any("__init__.py" in v and "dynamic import forbidden (importlib.import_module)" in v for v in v_root)


@pytest.mark.parametrize("leaf_relpath", sorted(RUNNER_NO_MACHINE_RELPATHS))
def test_synthetic_all_eight_runner_leaves_forbid_machine(tmp_path: Path, leaf_relpath: str) -> None:
    pkg = _make_clean_synthetic_tree(tmp_path / leaf_relpath.replace("/", "_"))
    _write_files(pkg, {leaf_relpath: "from ..machine import registry\n"})
    violations = scan_package_layer_violations(
        pkg, "qqtools.plugins.qexp_v2", legacy_package_name="qqtools.plugins.qexp"
    )
    assert any(leaf_relpath in v and "runner leaf must not import machine" in v for v in violations)


def test_physical_resolution_is_confined_to_entry_functions(tmp_path: Path) -> None:
    pkg = _make_clean_synthetic_tree(tmp_path)
    _write_files(
        pkg,
        {
            "project/task_cell.py": "def archive(layout): return layout.shared_root.resolve(strict=True)\n",
            "machine/registry.py": "import os as system\nsystem.path.realpath('.')\n",
            "project/format.py": "from os.path import realpath as physical\nphysical('.')\n",
            "storage/mount_qual.py": "import posixpath as pp\nf = pp.realpath\nf('.')\n",
            "app/project_path.py": "from pathlib import Path\ndef other(p: Path): return p.resolve()\n",
        },
    )
    violations = scan_package_layer_violations(pkg, "qqtools.plugins.qexp_v2")
    for path in ("machine/registry.py", "project/format.py", "storage/mount_qual.py"):
        assert any(f"realpath() forbidden in {path}" in v for v in violations)
    assert any("Path.resolve() forbidden in project/task_cell.py" in v for v in violations)
    assert any("Path.resolve() forbidden in app/project_path.py" in v for v in violations)


def test_synthetic_business_path_resolve_and_codec_reexport_caught(tmp_path: Path) -> None:
    # project/registration.py calling Path(".").resolve() must fail
    pkg_proj = _make_clean_synthetic_tree(tmp_path / "proj_resolve")
    _write_files(pkg_proj, {"project/registration.py": 'from pathlib import Path\nx = Path(".").resolve()\n'})
    v_proj = scan_package_layer_violations(pkg_proj, "qqtools.plugins.qexp_v2")
    assert any("project/registration.py" in v and "Path.resolve() forbidden" in v for v in v_proj)

    # machine/registry.py calling Path(".").resolve() must fail
    pkg_mach = _make_clean_synthetic_tree(tmp_path / "mach_resolve")
    _write_files(pkg_mach, {"machine/registry.py": 'from pathlib import Path\nx = Path(".").resolve()\n'})
    v_mach = scan_package_layer_violations(pkg_mach, "qqtools.plugins.qexp_v2")
    assert any("machine/registry.py" in v and "Path.resolve() forbidden" in v for v in v_mach)

    # Relative re-export of json from storage.codec must fail independently
    pkg_codec = _make_clean_synthetic_tree(tmp_path / "codec_reexport")
    _write_files(
        pkg_codec,
        {
            "project/a.py": 'from ..storage.codec import json as js\njs.loads("{}")\n',
        },
    )
    v_codec = scan_package_layer_violations(pkg_codec, "qqtools.plugins.qexp_v2")
    assert any("project/a.py" in v and "json import forbidden outside storage/codec.py" in v for v in v_codec)
    assert any("project/a.py" in v and "json.loads forbidden outside storage/codec.py" in v for v in v_codec)


def test_synthetic_relative_target_runner_leaf_and_lazy_init_caught(tmp_path: Path) -> None:
    pkg = _make_clean_synthetic_tree(tmp_path / "qexp_v2")
    _write_files(
        pkg,
        {
            "project/missing_target.py": "from ..kernel.missing import X\nfrom .missing import Y\n",
            "execution/runner_port.py": "from ..machine import registry\n",
            "agent/__init__.py": "from ..machine import registry\n",
            "execution/__init__.py": "from . import launch_gate\n",
        },
    )
    violations = scan_package_layer_violations(
        pkg, "qqtools.plugins.qexp_v2", legacy_package_name="qqtools.plugins.qexp"
    )
    assert any(
        "project/missing_target.py" in v and "unresolved_relative_target ..kernel.missing" in v for v in violations
    )
    assert any("project/missing_target.py" in v and "unresolved_relative_target .missing" in v for v in violations)
    assert any("execution/runner_port.py" in v and "runner leaf must not import machine" in v for v in violations)
    assert any(
        "agent/__init__.py" in v and "lazy initializer must not eagerly import heavy subsystem machine" in v
        for v in violations
    )
    assert any(
        "execution/__init__.py" in v and "lazy initializer must not eagerly import heavy subsystem execution" in v
        for v in violations
    )


def test_synthetic_purity_alias_and_wildcard_probes_caught(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "qexp_v2",
        {
            "kernel/ids.py": ("from uuid import *\nuuid4()\n"),
            "kernel/errors.py": "import re._parser\n",
            "kernel/clock.py": ("from typing import TYPE_CHECKING as TC\nif TC:\n    from .errors import X\n"),
            "kernel/models.py": ("import typing as t\nif t.TYPE_CHECKING:\n    from .errors import X\n"),
            "kernel/algebra.py": "import uuid\n",
            "project/a.py": ("import fcntl\nlock = fcntl.flock\nlock(3, 1)\n"),
            "project/b.py": ('import json\nfrom pathlib import Path\njson.loads("{}")\nPath(".").resolve()\n'),
        },
    )
    violations = scan_package_layer_violations(
        pkg, "qqtools.plugins.qexp_v2", legacy_package_name="qqtools.plugins.qexp"
    )
    assert any("kernel/ids.py" in v and "wildcard import forbidden" in v for v in violations)
    assert any("kernel/ids.py" in v and "kernel forbidden call uuid.uuid4" in v for v in violations)
    assert any("kernel/errors.py" in v and "kernel non-whitelisted import re._parser" in v for v in violations)
    assert any("kernel/clock.py" in v and "kernel TYPE_CHECKING import forbidden" in v for v in violations)
    assert any("kernel/models.py" in v and "kernel TYPE_CHECKING import forbidden" in v for v in violations)
    assert any("kernel/algebra.py" in v and "kernel non-whitelisted import uuid" in v for v in violations)
    assert any("project/a.py" in v and "raw fcntl.flock forbidden outside storage/locks.py" in v for v in violations)
    assert any("project/b.py" in v and "json import forbidden outside storage/codec.py" in v for v in violations)
    assert any("project/b.py" in v and "json.loads forbidden outside storage/codec.py" in v for v in violations)
    assert any("project/b.py" in v and "Path.resolve() forbidden in project/b.py" in v for v in violations)


def test_synthetic_upward_and_sibling_edges_caught(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "qexp_v2",
        {
            "kernel/errors.py": "from ..storage import codec\n",
            "storage/errors.py": "from ..kernel import ids\n",
            "project/bad.py": "from ..machine import api\ndef f():\n    from ..execution import runner\n",
            "machine/bad.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from ..agent import daemon\n",
            "projections/bad.py": "from ..execution import api\n",
            "execution/bad.py": "from ..projections import api\n",
        },
    )
    violations = scan_package_layer_violations(
        pkg, "qqtools.plugins.qexp_v2", legacy_package_name="qqtools.plugins.qexp"
    )
    joined = "\n".join(violations)
    assert "kernel -> storage" in joined
    assert "storage -> kernel" in joined
    assert "project -> machine" in joined
    assert "project -> execution" in joined
    assert "machine -> agent" in joined
    assert "projections -> execution" in joined
    assert "execution -> projections" in joined


def test_synthetic_escape_alias_absolute_asyncio_and_legacy_caught(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "qexp_v2",
        {
            "project/escape.py": "from ...outside import mod\n",
            "project/alias_bypass.py": "from .. import machine as m\nfrom .. import isolation as iso\n",
            "project/abs_intra.py": "from qqtools.plugins.qexp_v2.kernel import ids\nimport qqtools.plugins.qexp_v2.storage.codec\n",
            "project/async_bad.py": "import asyncio as aio\ndef f():\n    from asyncio import run\n",
            "project/legacy_bad.py": "import qqtools.plugins.qexp.runtime.store\nfrom qqtools.plugins.qexp import models\n",
        },
    )
    violations = scan_package_layer_violations(
        pkg, "qqtools.plugins.qexp_v2", legacy_package_name="qqtools.plugins.qexp"
    )
    joined = "\n".join(violations)
    assert "relative import escapes package root" in joined
    assert "forbidden edge project -> machine" in joined
    assert "forbidden edge project -> isolation" in joined
    assert joined.count("hardcoded absolute intra-package import") >= 2
    assert joined.count("asyncio import forbidden") >= 2
    assert joined.count("legacy import forbidden") >= 2


def test_synthetic_kernel_purity_and_internal_dag_caught(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "qexp_v2",
        {
            "kernel/errors.py": "from .models import X\n",
            "kernel/ids.py": (
                "import json\n"
                "import collections\n"
                "from datetime import datetime as dt\n"
                "from uuid import uuid4 as gen\n"
                "from .errors import _secret\n"
                "StableReasonCode = object\n"
                "OBSERVATION_SHARD_COUNT = 16\n"
                "def would_create_cycle():\n"
                "    import re\n"
                "    x = dt.now()\n"
                "    y = gen()\n"
                "    open('x')\n"
                "    print(x, y)\n"
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n"
                "    from .clock import z\n"
            ),
            "kernel/algebra.py": "from .clock import z\n",
            "kernel/budget.py": "from .models import X\n",
            "kernel/sharding.py": "X = 1\n",
        },
    )
    violations = scan_package_layer_violations(
        pkg, "qqtools.plugins.qexp_v2", legacy_package_name="qqtools.plugins.qexp"
    )
    joined = "\n".join(violations)
    assert "kernel forbidden internal edge errors -> models" in joined
    assert "kernel forbidden import json" in joined
    assert "kernel non-whitelisted import collections" in joined
    assert "kernel forbidden uuid symbol uuid4" in joined
    assert "kernel cross-module underscore import _secret" in joined
    assert "kernel rejected symbol StableReasonCode" in joined
    assert "kernel rejected symbol OBSERVATION_SHARD_COUNT" in joined
    assert "kernel rejected symbol would_create_cycle" in joined
    assert "kernel lazy in-function import forbidden" in joined
    assert "kernel forbidden call datetime.now" in joined
    assert "kernel forbidden call uuid.uuid4" in joined
    assert "kernel forbidden call open" in joined
    assert "kernel forbidden call print" in joined
    assert "kernel TYPE_CHECKING import forbidden" in joined
    assert "kernel forbidden internal edge algebra -> clock" in joined
    assert "kernel forbidden internal edge budget -> models" in joined
    assert "unexpected kernel module 'sharding'" in joined


def test_synthetic_storage_isolation_and_fcntl_rules_caught(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "qexp_v2",
        {
            "storage/store.py": (
                "import ctypes\n"
                "from pathlib import Path\n"
                "import yaml\n"
                "x = ctypes._Dirent\n"
                "def f(p: Path):\n"
                "    seekdir(0)\n"
                "    telldir(0)\n"
                "    return p.resolve()\n"
            ),
            "storage/locks.py": "from pathlib import Path\ndef g(p: Path): return p.resolve()\n",
            "storage/blobs.py": "import fcntl as fc\ndef h(fd): fc.flock(fd, 1)\n",
            "isolation/bad.py": "import fcntl\n",
            "machine/bad.py": "from fcntl import flock\n",
        },
    )
    violations = scan_package_layer_violations(
        pkg, "qqtools.plugins.qexp_v2", legacy_package_name="qqtools.plugins.qexp"
    )
    joined = "\n".join(violations)
    assert "storage non-stdlib import yaml" in joined
    assert "storage forbidden pattern ctypes._Dirent" in joined
    assert "storage forbidden pattern seekdir" in joined
    assert "storage forbidden pattern telldir" in joined
    assert "Path.resolve() forbidden in storage/store.py" in joined
    assert "Path.resolve() forbidden in storage/locks.py" in joined
    assert "storage/blobs.py" in joined and "raw fcntl.flock forbidden" in joined
    assert "isolation/bad.py" in joined and "fcntl import forbidden in isolation/" in joined
    assert "machine/bad.py" in joined and "raw fcntl.flock forbidden" in joined


def test_synthetic_root_loader_truncation_and_renamed_reexports_and_typed_path_field_caught(tmp_path: Path) -> None:
    # Probe A: f"{PACKAGE_ROOT:.20}" truncation inside root __getattr__
    pkg_trunc = _write_files(
        tmp_path / "trunc",
        {
            "_pkg.py": "PACKAGE_ROOT = __package__\n",
            "__init__.py": (
                "import importlib\n"
                "from ._pkg import PACKAGE_ROOT\n"
                "def __getattr__(name: str):\n"
                '    return importlib.import_module(f"{PACKAGE_ROOT:.20}")\n'
            ),
        },
    )
    v_trunc = "\n".join(scan_package_layer_violations(pkg_trunc, "qqtools.plugins.qexp_v2"))
    assert "dynamic import forbidden (importlib.import_module)" in v_trunc

    # Probe B: renamed json/fcntl re-exports + typed Path class field self.root.resolve()
    pkg_reexp = _write_files(
        tmp_path / "reexp",
        {
            "storage/__init__.py": "",
            "storage/codec.py": "import json as js\n",
            "storage/locks.py": "import fcntl as fc\n",
            "project/__init__.py": "",
            "project/a.py": 'from ..storage.codec import js\ndef f(): return js.loads("{}")\n',
            "isolation/__init__.py": "",
            "isolation/a.py": "from ..storage.locks import fc\ndef g(fd): fc.flock(fd, 1)\n",
            "machine/__init__.py": "",
            "machine/registry.py": (
                "from pathlib import Path\nclass Registry:\n    root: Path\n    def f(self): return self.root.resolve()\n"
            ),
        },
    )
    v_reexp = "\n".join(scan_package_layer_violations(pkg_reexp, "qqtools.plugins.qexp_v2"))
    assert "project/a.py" in v_reexp and "json" in v_reexp
    assert "isolation/a.py" in v_reexp and "fcntl" in v_reexp
    assert "Path.resolve() forbidden in machine/registry.py" in v_reexp


def test_synthetic_nested_async_def_imports_and_lazy_init(tmp_path: Path) -> None:
    pkg = _make_clean_synthetic_tree(tmp_path / "nested_async")
    _write_files(
        pkg,
        {
            "project/nested_async.py": ("def outer():\n    async def inner():\n        from ..machine import api\n"),
            "agent/__init__.py": (
                "def outer():\n    async def inner():\n        from ..machine import registry\n        return registry\n"
            ),
            "execution/__init__.py": "from . import launch_gate\n",
            "kernel/ids.py": ("async def helper():\n    import socket\n    return socket\n"),
        },
    )
    violations = scan_package_layer_violations(
        pkg, "qqtools.plugins.qexp_v2", legacy_package_name="qqtools.plugins.qexp"
    )
    assert any("project/nested_async.py" in v and "forbidden edge project -> machine" in v for v in violations)
    assert not any("agent/__init__.py" in v and "lazy initializer must not eagerly import" in v for v in violations)
    assert any(
        "execution/__init__.py" in v and "lazy initializer must not eagerly import heavy subsystem execution" in v
        for v in violations
    )
    assert any("kernel/ids.py" in v and "kernel lazy in-function import forbidden" in v for v in violations)
    assert any("kernel/ids.py" in v and "kernel forbidden import socket" in v for v in violations)


def test_synthetic_renamed_multihop_reexports_and_assignment_aliases(tmp_path: Path) -> None:
    pkg = _make_clean_synthetic_tree(tmp_path / "multihop")
    _write_files(
        pkg,
        {
            "storage/codec.py": "import json as js\n",
            "project/hop1.py": "from ..storage.codec import js as j1\n",
            "project/hop2.py": 'from .hop1 import j1 as j2\ndef f(): return j2.loads("{}")\n',
            "project/assign_alias.py": (
                "import json as j\n"
                "from pathlib import Path\n"
                "loader = j.loads\n"
                'x = loader("{}")\n'
                "P = Path\n"
                'y = P(".").resolve()\n'
            ),
        },
    )
    violations = scan_package_layer_violations(pkg, "qqtools.plugins.qexp_v2")
    assert any("project/hop1.py" in v and "json import forbidden" in v for v in violations)
    assert any("project/hop2.py" in v and "json import forbidden" in v for v in violations)
    assert any("project/hop2.py" in v and "json.loads forbidden" in v for v in violations)
    assert any("project/assign_alias.py" in v and "json.loads forbidden" in v for v in violations)
    assert any("project/assign_alias.py" in v and "Path.resolve() forbidden" in v for v in violations)


def test_synthetic_mixed_import_alias_precedence_both_orders(tmp_path: Path) -> None:
    pkg = _make_clean_synthetic_tree(tmp_path / "mixed_precedence")
    _write_files(
        pkg,
        {
            "__init__.py": (
                "def a():\n"
                "    from pathlib import Path as mod\n"
                "    return mod\n"
                "async def b():\n"
                "    import importlib as mod\n"
                "    return mod.import_module('math')\n"
            ),
            "app/example.py": (
                "def a():\n"
                "    from os import path as mod\n"
                "    return mod\n"
                "async def b():\n"
                "    import pathlib as mod\n"
                '    return mod.Path(".").resolve()\n'
            ),
            "project/from_last.py": (
                "def a():\n"
                "    import math as loader\n"
                "    return loader\n"
                "async def b():\n"
                "    from json import loads as loader\n"
                '    return loader("{}")\n'
            ),
            "project/import_last.py": (
                "def a():\n"
                "    from math import floor as j\n"
                "    return j\n"
                "async def b():\n"
                "    import json as j\n"
                '    return j.loads("{}")\n'
            ),
        },
    )
    violations = scan_package_layer_violations(pkg, "qqtools.plugins.qexp_v2")
    assert any("__init__.py" in v and "dynamic import forbidden (importlib.import_module)" in v for v in violations)
    assert any("app/example.py" in v and "Path.resolve() forbidden in app/example.py" in v for v in violations)
    assert any("project/from_last.py" in v and "json.loads forbidden" in v for v in violations)
    assert any("project/import_last.py" in v and "json.loads forbidden" in v for v in violations)
