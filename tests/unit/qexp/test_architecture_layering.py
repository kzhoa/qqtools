"""Zero-allowlist AST layering gates for qexp infrastructure/runtime/domain."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[3]
QEXP_ROOT = PROJECT_ROOT / "src/qqtools/plugins/qexp"
QEXP_PACKAGE = "qqtools.plugins.qexp"


@lru_cache(maxsize=None)
def _cached_qexp_source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def _cached_qexp_ast(path: Path) -> ast.AST:
    return ast.parse(_cached_qexp_source(path), filename=str(path))


@lru_cache(maxsize=1)
def _all_qexp_py_files() -> tuple[Path, ...]:
    return tuple(sorted(QEXP_ROOT.rglob("*.py")))


def _read_source(path: Path, qexp_root: Path) -> str:
    if qexp_root == QEXP_ROOT:
        return _cached_qexp_source(path)
    return path.read_text(encoding="utf-8")


def _parse_ast(path: Path, qexp_root: Path, source: str | None = None) -> ast.AST:
    if qexp_root == QEXP_ROOT:
        return _cached_qexp_ast(path)
    text = path.read_text(encoding="utf-8") if source is None else source
    return ast.parse(text, filename=str(path))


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
        "upgrade_progress",
    }
)
PERMITTED_FOR_DOMAIN = frozenset({"domain", "runtime", "infrastructure", "config_types", "models"})
PERMITTED_FOR_QUEUE_PROVIDERS = frozenset(
    {
        "queue_providers",
        "domain",
        "runtime",
        "infrastructure",
        "config_types",
        "models",
    }
)


def _upward_imports_in_file(
    path: Path,
    permitted_roots: frozenset[str],
    qexp_root: Path,
) -> list[str]:
    violations: list[str] = []
    rel = path.relative_to(qexp_root)
    pkg_parts = rel.parts[:-1]
    tree = _parse_ast(path, qexp_root)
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
    violations: list[str] = []
    for path in target_paths:
        violations.extend(_upward_imports_in_file(path, permitted_roots, qexp_root))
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


def test_queue_providers_has_zero_upward_imports() -> None:
    paths = sorted((QEXP_ROOT / "queue_providers").rglob("*.py"))
    assert paths
    assert _find_upward_imports(QEXP_ROOT / "queue_providers", PERMITTED_FOR_QUEUE_PROVIDERS, paths=paths) == []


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


_RAW_PLACEMENT_ATTRS = frozenset({"placement_policy", "placement_runtime"})
_RAW_PLACEMENT_ACCESS_ALLOWLIST = frozenset(
    {
        "runtime/records.py",
        "runtime/upgrade/ranked_queue_activation.py",
    }
)


def _raw_legacy_placement_accesses_in_file(path: Path, qexp_root: Path) -> list[str]:
    rel = path.relative_to(qexp_root).as_posix()
    if rel in _RAW_PLACEMENT_ACCESS_ALLOWLIST:
        return []
    source = _read_source(path, qexp_root)
    if not any(token in source for token in _RAW_PLACEMENT_ATTRS):
        return []
    tree = _parse_ast(path, qexp_root, source)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _RAW_PLACEMENT_ATTRS:
            violations.append(f"{rel}:{node.lineno}: attribute .{node.attr}")
        elif isinstance(node, ast.Subscript):
            key = node.slice
            if isinstance(key, ast.Constant) and key.value in _RAW_PLACEMENT_ATTRS:
                violations.append(f"{rel}:{node.lineno}: subscript [{key.value!r}]")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"get", "pop", "setdefault"}
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value in _RAW_PLACEMENT_ATTRS
        ):
            violations.append(f"{rel}:{node.lineno}: .{node.func.attr}({node.args[0].value!r})")
    return violations


def _find_raw_legacy_placement_accesses(
    qexp_root: Path = QEXP_ROOT,
    *,
    paths: Sequence[Path] | None = None,
) -> list[str]:
    if paths is None:
        target_paths: Sequence[Path] = (
            _all_qexp_py_files() if qexp_root == QEXP_ROOT else sorted(qexp_root.rglob("*.py"))
        )
    else:
        target_paths = paths
    violations: list[str] = []
    for path in target_paths:
        violations.extend(_raw_legacy_placement_accesses_in_file(path, qexp_root))
    return sorted(violations)


def test_no_raw_legacy_placement_access_outside_codecs() -> None:
    assert _find_raw_legacy_placement_accesses(QEXP_ROOT) == []


def test_ready_v3_has_zero_agent_imports() -> None:
    paths = sorted((QEXP_ROOT / "runtime" / "ready_v3").rglob("*.py"))
    assert paths
    assert _find_upward_imports(QEXP_ROOT / "runtime" / "ready_v3", PERMITTED_FOR_RUNTIME, paths=paths) == []


def _ready_v3_imports_in_file(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if "ready_v3" in parts:
                    violations.append(f"{path.name}:{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            parts = module.split(".") if module else []
            if "ready_v3" in parts or (not module and any(alias.name == "ready_v3" for alias in node.names)):
                violations.append(f"{path.name}:{node.lineno}: from {'.' * node.level}{module}")
    return violations


def test_queue_contracts_has_zero_ready_v3_imports() -> None:
    path = QEXP_ROOT / "runtime" / "queue_contracts.py"
    assert path.exists()
    assert _ready_v3_imports_in_file(path) == []


def test_synthetic_ready_v3_import_in_queue_contracts_fails_ast_check(tmp_path: Path) -> None:
    bad = tmp_path / "queue_contracts.py"
    bad.write_text(
        "from .ready_v3.facade import HealthFinding\n"
        "from . import ready_v3\n"
        "import qqtools.plugins.qexp.runtime.ready_v3.facade\n",
        encoding="utf-8",
    )
    assert _ready_v3_imports_in_file(bad) == [
        "queue_contracts.py:1: from .ready_v3.facade",
        "queue_contracts.py:2: from .",
        "queue_contracts.py:3: import qqtools.plugins.qexp.runtime.ready_v3.facade",
    ]


def test_synthetic_raw_legacy_placement_access_fails_ast_check(tmp_path: Path) -> None:
    fake_qexp = tmp_path / "qexp"
    (fake_qexp / "runtime" / "upgrade").mkdir(parents=True)
    (fake_qexp / "runtime" / "records.py").write_text("x = task.placement_policy\n", encoding="utf-8")
    (fake_qexp / "runtime" / "upgrade" / "ranked_queue_activation.py").write_text(
        "y = task.placement_runtime\n", encoding="utf-8"
    )
    (fake_qexp / "bad_access.py").write_text(
        "def f(task, d):\n"
        "    a = task.placement_policy\n"
        "    b = task.placement_runtime\n"
        "    c = d['placement_policy']\n"
        "    e = d.get('placement_runtime')\n"
        "    return a, b, c, e\n",
        encoding="utf-8",
    )

    assert _find_raw_legacy_placement_accesses(fake_qexp) == [
        "bad_access.py:2: attribute .placement_policy",
        "bad_access.py:3: attribute .placement_runtime",
        "bad_access.py:4: subscript ['placement_policy']",
        "bad_access.py:5: .get('placement_runtime')",
    ]


_TASK_PERSISTENCE_FIELDS = frozenset({"placement", "scheduling"})
_TASK_PERSISTENCE_ACCESS_ALLOWLIST = frozenset(
    {
        "runtime/records.py",
        "runtime/scheduling_mutations.py",
        "runtime/placement.py",
        "runtime/ready_v3/layout.py",
        "runtime/upgrade/ranked_queue_activation.py",
    }
)


def _raw_task_persistence_accesses_in_file(path: Path, qexp_root: Path) -> list[str]:
    rel = path.relative_to(qexp_root).as_posix()
    if rel in _TASK_PERSISTENCE_ACCESS_ALLOWLIST:
        return []
    source = _read_source(path, qexp_root)
    if not any(token in source for token in _TASK_PERSISTENCE_FIELDS):
        return []
    tree = _parse_ast(path, qexp_root, source)
    violations: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr in _TASK_PERSISTENCE_FIELDS
        ):
            violations.append(f"{rel}:{node.lineno}: subscript .{node.value.attr}[...]")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"get", "pop", "setdefault"}
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr in _TASK_PERSISTENCE_FIELDS
        ):
            violations.append(f"{rel}:{node.lineno}: .{node.func.value.attr}.{node.func.attr}(...)")
        elif isinstance(node, ast.Dict):
            keys = {k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
            if "placement" in keys and "scheduling" in keys:
                violations.append(f"{rel}:{node.lineno}: hand-constructed TaskRecord scheduling/placement dict")
    return violations


def _find_raw_task_persistence_accesses(
    qexp_root: Path = QEXP_ROOT,
    *,
    paths: Sequence[Path] | None = None,
) -> list[str]:
    if paths is None:
        target_paths: Sequence[Path] = (
            _all_qexp_py_files() if qexp_root == QEXP_ROOT else sorted(qexp_root.rglob("*.py"))
        )
    else:
        target_paths = paths
    violations: list[str] = []
    for path in target_paths:
        violations.extend(_raw_task_persistence_accesses_in_file(path, qexp_root))
    return sorted(violations)


def test_fitness_gate_1_no_raw_task_persistence_access_outside_codecs() -> None:
    assert _find_raw_task_persistence_accesses(QEXP_ROOT) == []


def test_fitness_gate_1_synthetic_violation_and_view_dict_non_false_positive(tmp_path: Path) -> None:
    fake_qexp = tmp_path / "qexp"
    (fake_qexp / "runtime").mkdir(parents=True)
    (fake_qexp / "runtime" / "scheduling_mutations.py").write_text("x = task.scheduling['paused']\n", encoding="utf-8")
    (fake_qexp / "view_ok.py").write_text(
        "paths = {'scheduling': '/tmp/s'}\nmanifest = {'scheduling_model': 'ranked_queue_v1'}\n",
        encoding="utf-8",
    )
    (fake_qexp / "bad_task_access.py").write_text(
        "def f(task):\n"
        "    a = task.scheduling['paused']\n"
        "    b = task.placement.get('mode')\n"
        "    c = {'placement': {}, 'scheduling': {}}\n"
        "    return a, b, c\n",
        encoding="utf-8",
    )
    assert _find_raw_task_persistence_accesses(fake_qexp) == [
        "bad_task_access.py:2: subscript .scheduling[...]",
        "bad_task_access.py:3: .placement.get(...)",
        "bad_task_access.py:4: hand-constructed TaskRecord scheduling/placement dict",
    ]


_SIDECAR_MUTATION_PRIMITIVES = frozenset({"write_dirty_marker", "clear_dirty_marker", "apply_batch_ready_v3_mutations"})


def _is_sidecar_mutation_allowed(rel: str) -> bool:
    return (
        rel == "runtime/mutation_coordinator.py"
        or rel.startswith("runtime/ready_v3/")
        or rel.startswith("queue_providers/")
    )


def _sidecar_mutation_violations_in_file(path: Path, qexp_root: Path) -> list[str]:
    rel = path.relative_to(qexp_root).as_posix()
    if _is_sidecar_mutation_allowed(rel):
        return []
    source = _read_source(path, qexp_root)
    if not any(token in source for token in _SIDECAR_MUTATION_PRIMITIVES):
        return []
    tree = _parse_ast(path, qexp_root, source)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in _SIDECAR_MUTATION_PRIMITIVES:
                    violations.append(f"{rel}:{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _SIDECAR_MUTATION_PRIMITIVES:
                violations.append(f"{rel}:{node.lineno}: call {node.func.id}")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in _SIDECAR_MUTATION_PRIMITIVES:
                violations.append(f"{rel}:{node.lineno}: call .{node.func.attr}")
    return violations


def _find_sidecar_mutation_violations(
    qexp_root: Path = QEXP_ROOT,
    *,
    paths: Sequence[Path] | None = None,
) -> list[str]:
    if paths is None:
        target_paths: Sequence[Path] = (
            _all_qexp_py_files() if qexp_root == QEXP_ROOT else sorted(qexp_root.rglob("*.py"))
        )
    else:
        target_paths = paths
    violations: list[str] = []
    for path in target_paths:
        violations.extend(_sidecar_mutation_violations_in_file(path, qexp_root))
    return sorted(violations)


def test_fitness_gate_2_single_write_ahead_sidecar_mutation_path() -> None:
    assert _find_sidecar_mutation_violations(QEXP_ROOT) == []


def test_fitness_gate_2_synthetic_sidecar_bypass_fails_ast_check(tmp_path: Path) -> None:
    fake_qexp = tmp_path / "qexp"
    (fake_qexp / "runtime" / "ready_v3").mkdir(parents=True)
    (fake_qexp / "runtime" / "mutation_coordinator.py").write_text(
        "from .ready_v3 import write_dirty_marker\n", encoding="utf-8"
    )
    (fake_qexp / "runtime" / "ready_v3" / "store.py").write_text("def write_dirty_marker(): pass\n", encoding="utf-8")
    (fake_qexp / "bypass.py").write_text(
        "from .runtime.ready_v3 import write_dirty_marker, apply_batch_ready_v3_mutations\n"
        "def bad(cfg):\n"
        "    write_dirty_marker(cfg)\n",
        encoding="utf-8",
    )
    assert _find_sidecar_mutation_violations(fake_qexp) == [
        "bypass.py:1: import apply_batch_ready_v3_mutations",
        "bypass.py:1: import write_dirty_marker",
        "bypass.py:3: call write_dirty_marker",
    ]
