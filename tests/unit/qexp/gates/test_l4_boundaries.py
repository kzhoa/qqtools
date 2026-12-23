"""Pure static AST L4 architectural boundary and SDK stdlib gates.

Zero ``subprocess`` usage: all checks parse Python ASTs directly and are
parameterized so they enforce identical invariants both during parallel
``qexp_v2`` development and after the Wave 4 atomic swap to ``qexp``.
"""

from __future__ import annotations

import ast
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[4]
QEXP_ROOT = PROJECT_ROOT / "src" / "qqtools" / "plugins" / "qexp"
QEXP_PACKAGE = "qqtools.plugins.qexp"
SDK_DIR = PROJECT_ROOT / "src" / "qqtools" / "qexp"

_STDLIB_MODULES: frozenset[str] = frozenset(sys.stdlib_module_names)

_RUNTIME_AGENT_FORBIDDEN_SUBMODULES: frozenset[str] = frozenset(
    {
        "daemon",
        "reactor",
        "dispatch",
        "working_set",
        "local_lanes",
        "local_probes",
        "sync_adapter",
        "progress_mailbox",
        "idle_controller",
    }
)

_QUERY_FORBIDDEN_WRITE_PRIMITIVES: frozenset[str] = frozenset(
    {
        "ProjectTx",
        "ObligationRunner",
        "cas_publish",
        "atomic_replace_json",
        "create_if_absent_json",
    }
)

_QUERY_FORBIDDEN_METHOD_EXACT: frozenset[str] = frozenset(
    {
        "exclusive",
        "reserve_provisional",
        "commit_send_gate",
        "apply_transition",
        "ensure_directory",
        "set_cpu_lane_capacity",
        "release_unprepared_offer",
        "initialize_preemptible_lease_slot",
        "initialize_preemptible_lease_slot_locked",
        "prepare_preemptible_lease",
        "begin_preemptible_lease",
        "activate_preemptible_lease_and_send",
        "confirm_preemptible_lease_running",
        "request_preemptible_stop",
        "release_preemptible_lease",
        "run_cold_start_census",
        "snapshot_occupancy",
        "list_responsibilities",
        "set_idle_job_config",
        "upsert_binding",
        "remove_binding",
        "register_machine",
        "retire_machine",
        "initialize_project",
        "prepare_submission",
        "continue_submission",
        "abort_submission",
        "atomic_replace_bytes",
        "atomic_replace_advisory",
        "create_if_absent_bytes",
        "unlink_if_same_inode",
        "fsync_directory",
    }
)

_QUERY_FORBIDDEN_METHOD_PREFIXES: tuple[str, ...] = (
    "commit_",
    "record_",
    "save_",
    "write_",
    "delete_",
    "retire_",
)

_ENTRY_WORKER_ALLOWLIST: frozenset[str] = frozenset(
    {
        "_pkg",
        "storage",
        "kernel",
        "isolation",
        "project",
        "projections",
        "app.formatting",
        "app.progress.projector",
        "app.notifications.models",
        "app.notifications.store",
        "app.notifications.feishu",
        "app.notifications.delivery",
    }
)

_ENTRY_RUNNER_ALLOWLIST: frozenset[str] = frozenset(
    {
        "_pkg",
        "storage",
        "kernel",
        "execution.errors",
        "execution.runner_port",
        "execution.process_probe",
        "execution.evidence",
        "execution.env",
        "execution.launch_gate",
        "execution.guardian",
        "execution.runner",
    }
)

_ENTRY_RUNNER_PROJECT_MODULES: frozenset[str] = frozenset(
    {
        "project",
        "project.store",
        "project.layout",
        "project.config",
    }
)

_ENTRY_RUNNER_PROJECT_SYMBOLS: frozenset[str] = frozenset(
    {
        "ProjectStore",
        "ProjectTruthReader",
        "ProjectLayout",
        "ProgressPolicy",
        "validate_safe_attempt_log_path",
    }
)

_ENTRY_RUNNER_PROJECT_ALLOWED_EXACT: frozenset[str] = _ENTRY_RUNNER_PROJECT_MODULES | frozenset(
    f"{mod}.{sym}" for mod in _ENTRY_RUNNER_PROJECT_MODULES for sym in _ENTRY_RUNNER_PROJECT_SYMBOLS
)

_ENTRY_AGENT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "_pkg",
        "storage",
        "kernel",
        "machine",
        "execution",
        "isolation",
        "agent",
        "app.notifications.cleanup",
        "app.notifications.store",
    }
)


def _matches_prefix(target: str, prefix: str) -> bool:
    return target == prefix or target.startswith(f"{prefix}.")


def _matches_any_prefix(target: str, prefixes: frozenset[str] | tuple[str, ...]) -> str | None:
    for prefix in prefixes if isinstance(prefixes, tuple) else sorted(prefixes):
        if _matches_prefix(target, prefix):
            return prefix
    return None


_APP_PROGRESS_ALLOWED: tuple[str, ...] = tuple(
    sorted({"app.formatting", "app.progress", "kernel", "storage", "project"})
)
_APP_PROGRESS_PROJECTOR_ALLOWED: tuple[str, ...] = tuple(
    sorted({"app.formatting", "app.progress", "kernel", "storage", "project", "isolation.contracts"})
)
_APP_NOTIFICATIONS_FORBIDDEN: tuple[str, ...] = tuple(
    sorted({"app.cli", "app.commands", "app.queries", "agent", "machine", "execution", "isolation", "entry"})
)
_APP_NOTIFICATIONS_ALLOWED: tuple[str, ...] = tuple(
    sorted(
        {"app.formatting", "app.notifications", "app.progress.pull_log", "kernel", "storage", "project", "projections"}
    )
)
_APP_QUERIES_FORBIDDEN: tuple[str, ...] = tuple(
    sorted(
        {
            "app.commands",
            "app.cli",
            "entry",
            "execution",
            "app.notifications.delivery",
            "app.notifications.cleanup",
            "app.notifications.feishu",
            *(f"agent.{name}" for name in _RUNTIME_AGENT_FORBIDDEN_SUBMODULES),
        }
    )
)
_APP_COMMANDS_FORBIDDEN: tuple[str, ...] = tuple(
    sorted({"app.cli", "entry", *(f"agent.{name}" for name in _RUNTIME_AGENT_FORBIDDEN_SUBMODULES)})
)
_ENTRY_RUNNER_ALLOWLIST_SORTED: tuple[str, ...] = tuple(sorted(_ENTRY_RUNNER_ALLOWLIST))
_ENTRY_WORKER_ALLOWLIST_SORTED: tuple[str, ...] = tuple(sorted(_ENTRY_WORKER_ALLOWLIST))
_ENTRY_AGENT_ALLOWLIST_SORTED: tuple[str, ...] = tuple(sorted(_ENTRY_AGENT_ALLOWLIST))
_ENTRY_CLI_FORBIDDEN_INTRA: tuple[str, ...] = tuple(
    sorted(
        {
            "execution.idle_guardian",
            *(f"agent.{name}" for name in _RUNTIME_AGENT_FORBIDDEN_SUBMODULES),
        }
    )
)
_ENTRY_CLI_FORBIDDEN_EXT: tuple[str, ...] = ("numpy", "torch")


def _resolve_import_targets(
    node: ast.Import | ast.ImportFrom,
    pkg_parts: tuple[str, ...],
    package_name: str,
) -> list[tuple[str, str]]:
    """Return ``(kind, target)`` pairs where kind is ``'intra'`` or ``'ext'``."""
    results: list[tuple[str, str]] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            name = alias.name
            if name == package_name:
                results.append(("intra", ""))
            elif name.startswith(f"{package_name}."):
                results.append(("intra", name[len(package_name) + 1 :]))
            else:
                results.append(("ext", name))
        return results

    module = node.module or ""
    if node.level == 0:
        if module == package_name or module.startswith(f"{package_name}."):
            rel_mod = module[len(package_name) + 1 :] if module.startswith(f"{package_name}.") else ""
            for alias in node.names:
                if alias.name == "*":
                    results.append(("intra", rel_mod))
                else:
                    full = f"{rel_mod}.{alias.name}" if rel_mod else alias.name
                    results.append(("intra", full))
        else:
            for alias in node.names:
                if alias.name == "*":
                    results.append(("ext", module))
                else:
                    full = f"{module}.{alias.name}" if module else alias.name
                    results.append(("ext", full))
        return results

    up = node.level - 1
    if up > len(pkg_parts):
        return [("escape", "." * node.level + module)]
    base = pkg_parts[: len(pkg_parts) - up]
    mod_parts = (*base, *module.split(".")) if module else base
    mod_dotted = ".".join(mod_parts)
    if not node.names:
        results.append(("intra", mod_dotted))
    for alias in node.names:
        if alias.name == "*":
            results.append(("intra", mod_dotted))
        else:
            full = f"{mod_dotted}.{alias.name}" if mod_dotted else alias.name
            results.append(("intra", full))
    return results


def _check_rich(rel: str, lineno: int, kind: str, target: str, violations: list[str]) -> None:
    if kind == "ext" and _matches_prefix(target, "rich"):
        violations.append(f"{rel}:{lineno}: rich import forbidden ({target})")


def _check_app_formatting(rel: str, lineno: int, kind: str, target: str, violations: list[str]) -> None:
    if kind == "intra":
        violations.append(f"{rel}:{lineno}: app/formatting.py must have zero intra-package imports (-> {target})")
    elif kind == "ext":
        top = target.split(".", 1)[0]
        if top != "__future__" and top not in _STDLIB_MODULES:
            violations.append(f"{rel}:{lineno}: app/formatting.py must be stdlib-only (-> {target})")


def _check_app_progress(rel: str, lineno: int, kind: str, target: str, violations: list[str]) -> None:
    if kind != "intra":
        return
    allowed = _APP_PROGRESS_PROJECTOR_ALLOWED if rel == "app/progress/projector.py" else _APP_PROGRESS_ALLOWED
    if not _matches_any_prefix(target, allowed):
        violations.append(f"{rel}:{lineno}: app/progress forbidden import ({target})")


def _check_app_notifications(rel: str, lineno: int, kind: str, target: str, violations: list[str]) -> None:
    if kind != "intra":
        return
    if _matches_any_prefix(target, _APP_NOTIFICATIONS_FORBIDDEN):
        violations.append(f"{rel}:{lineno}: app/notifications forbidden import ({target})")
        return
    if _matches_prefix(target, "app.progress") and not _matches_prefix(target, "app.progress.pull_log"):
        if target != "app.progress":
            violations.append(f"{rel}:{lineno}: app/notifications may import only app.progress.pull_log ({target})")
        return
    if not _matches_any_prefix(target, _APP_NOTIFICATIONS_ALLOWED):
        violations.append(f"{rel}:{lineno}: app/notifications unexpected import ({target})")


def _check_app_queries(rel: str, lineno: int, kind: str, target: str, violations: list[str]) -> None:
    if kind != "intra":
        return
    if _matches_any_prefix(target, _APP_QUERIES_FORBIDDEN):
        violations.append(f"{rel}:{lineno}: app/queries forbidden import ({target})")
        return
    if target == "agent":
        violations.append(f"{rel}:{lineno}: app/queries must import only agent.telemetry ({target})")
        return
    if _matches_prefix(target, "app.notifications") and not _matches_prefix(target, "app.notifications.store"):
        if target != "app.notifications":
            violations.append(f"{rel}:{lineno}: app/queries may import only app.notifications.store ({target})")
    if target.rsplit(".", 1)[-1] in _QUERY_FORBIDDEN_WRITE_PRIMITIVES:
        violations.append(f"{rel}:{lineno}: app/queries forbidden write primitive ({target})")


def _check_app_commands(rel: str, lineno: int, kind: str, target: str, violations: list[str]) -> None:
    if kind != "intra":
        return
    if _matches_any_prefix(target, _APP_COMMANDS_FORBIDDEN):
        violations.append(f"{rel}:{lineno}: app/commands forbidden import ({target})")


def _check_app_cli(rel: str, lineno: int, kind: str, target: str, violations: list[str]) -> None:
    if kind == "intra" and _matches_prefix(target, "entry"):
        violations.append(f"{rel}:{lineno}: app/cli forbidden import ({target})")


def _check_entry_file(rel: str, lineno: int, kind: str, target: str, violations: list[str]) -> None:
    if rel == "entry/runner.py":
        if kind == "intra":
            allowed = target in _ENTRY_RUNNER_PROJECT_ALLOWED_EXACT or bool(
                _matches_any_prefix(target, _ENTRY_RUNNER_ALLOWLIST_SORTED)
            )
            if not allowed:
                violations.append(f"{rel}:{lineno}: entry/runner.py forbidden import ({target})")
    elif rel == "entry/worker.py":
        if kind == "intra" and not _matches_any_prefix(target, _ENTRY_WORKER_ALLOWLIST_SORTED):
            violations.append(f"{rel}:{lineno}: entry/worker.py forbidden import ({target})")
    elif rel == "entry/agent.py":
        if kind == "intra" and not _matches_any_prefix(target, _ENTRY_AGENT_ALLOWLIST_SORTED):
            violations.append(f"{rel}:{lineno}: entry/agent.py forbidden import ({target})")
    elif rel == "entry/cli.py":
        if kind == "intra" and _matches_any_prefix(target, _ENTRY_CLI_FORBIDDEN_INTRA):
            violations.append(f"{rel}:{lineno}: entry/cli.py forbidden import ({target})")
        elif kind == "ext" and _matches_any_prefix(target, _ENTRY_CLI_FORBIDDEN_EXT):
            violations.append(f"{rel}:{lineno}: entry/cli.py forbidden heavy import ({target})")


def scan_l4_boundary_violations(package_root: Path, package_name: str) -> list[str]:
    """Scan ``package_root`` for L4 DAG, ``rich``, query write-primitive, and ``entry/*`` allowlist violations."""
    violations: list[str] = []
    if not package_root.is_dir():
        return [f"{package_root}: package root directory does not exist"]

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
        is_query = rel.startswith("app/queries/")
        tree = ast.parse(source, filename=str(path))

        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if is_query and isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        if alias.name in _QUERY_FORBIDDEN_WRITE_PRIMITIVES:
                            violations.append(
                                f"{rel}:{node.lineno}: app/queries forbidden write primitive ({alias.name})"
                            )
                if rel == "entry/runner.py" and isinstance(node, ast.ImportFrom):
                    if any(alias.name == "*" for alias in node.names):
                        violations.append(f"{rel}:{node.lineno}: entry/runner.py wildcard import forbidden")
                        continue
                for kind, target in _resolve_import_targets(node, pkg_parts, package_name):
                    _check_rich(rel, node.lineno, kind, target, violations)
                    if rel == "app/formatting.py":
                        _check_app_formatting(rel, node.lineno, kind, target, violations)
                    elif rel.startswith("app/progress/"):
                        _check_app_progress(rel, node.lineno, kind, target, violations)
                    elif rel.startswith("app/notifications/"):
                        _check_app_notifications(rel, node.lineno, kind, target, violations)
                    elif is_query:
                        _check_app_queries(rel, node.lineno, kind, target, violations)
                    elif rel.startswith("app/commands/"):
                        _check_app_commands(rel, node.lineno, kind, target, violations)
                    elif rel.startswith("app/cli/"):
                        _check_app_cli(rel, node.lineno, kind, target, violations)
                    elif rel.startswith("entry/"):
                        _check_entry_file(rel, node.lineno, kind, target, violations)
            elif is_query:
                if isinstance(node, ast.Name) and node.id in _QUERY_FORBIDDEN_WRITE_PRIMITIVES:
                    violations.append(f"{rel}:{node.lineno}: app/queries forbidden write primitive ref ({node.id})")
                elif isinstance(node, ast.Attribute):
                    if node.attr in _QUERY_FORBIDDEN_WRITE_PRIMITIVES:
                        violations.append(
                            f"{rel}:{node.lineno}: app/queries forbidden write primitive attr ({node.attr})"
                        )
                    elif node.attr in _QUERY_FORBIDDEN_METHOD_EXACT or node.attr.startswith(
                        _QUERY_FORBIDDEN_METHOD_PREFIXES
                    ):
                        violations.append(f"{rel}:{node.lineno}: app/queries forbidden mutating method ({node.attr})")

    return sorted(set(violations))


def scan_sdk_stdlib_violations(sdk_dir: Path) -> list[str]:
    """Scan candidate SDK ``*.py`` files recursively for pure-stdlib, zero-plugin, and zero-mkdir invariants."""
    violations: list[str] = []
    if not sdk_dir.is_dir():
        return [f"{sdk_dir}: sdk directory does not exist"]

    for path in sorted(sdk_dir.rglob("*.py")):
        rel = path.relative_to(sdk_dir).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if _matches_prefix(alias.name, "qqtools.plugins"):
                        violations.append(f"{rel}:{node.lineno}: sdk forbidden plugin import ({alias.name})")
                    elif top not in _STDLIB_MODULES:
                        violations.append(f"{rel}:{node.lineno}: sdk non-stdlib import ({alias.name})")
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    if node.level > 1:
                        violations.append(f"{rel}:{node.lineno}: sdk relative import escapes package")
                    elif node.module and node.module != "_wire_v3":
                        violations.append(f"{rel}:{node.lineno}: sdk unexpected relative module ({node.module})")
                    elif not node.module:
                        for alias in node.names:
                            if alias.name not in {"progress", "_wire_v3"}:
                                violations.append(f"{rel}:{node.lineno}: sdk unexpected relative symbol ({alias.name})")
                else:
                    module = node.module or ""
                    top = module.split(".", 1)[0]
                    if _matches_prefix(module, "qqtools.plugins"):
                        violations.append(f"{rel}:{node.lineno}: sdk forbidden plugin import ({module})")
                    elif top not in _STDLIB_MODULES:
                        violations.append(f"{rel}:{node.lineno}: sdk non-stdlib import from ({module})")
                    if top == "os":
                        for alias in node.names:
                            if alias.name in {"mkdir", "makedirs"}:
                                violations.append(f"{rel}:{node.lineno}: sdk forbidden mkdir import ({alias.name})")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in {"mkdir", "makedirs"}:
                    violations.append(f"{rel}:{node.lineno}: sdk forbidden call ({node.func.attr})")
                elif isinstance(node.func, ast.Name) and node.func.id in {"mkdir", "makedirs"}:
                    violations.append(f"{rel}:{node.lineno}: sdk forbidden call ({node.func.id})")
            elif isinstance(node, ast.Attribute) and node.attr in {"mkdir", "makedirs"}:
                violations.append(f"{rel}:{node.lineno}: sdk forbidden mkdir reference ({node.attr})")

    return sorted(set(violations))


# ---------------------------------------------------------------------------
# Real repository gates
# ---------------------------------------------------------------------------


def test_l4_boundaries_gate_has_no_subprocess() -> None:
    source = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=__file__)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".", 1)[0] != "subprocess" for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            assert node.module.split(".", 1)[0] != "subprocess"


def test_qexp_passes_l4_boundary_gates() -> None:
    assert scan_l4_boundary_violations(QEXP_ROOT, QEXP_PACKAGE) == []


def test_sdk_passes_stdlib_and_no_mkdir_gates() -> None:
    assert scan_sdk_stdlib_violations(SDK_DIR) == []


# ---------------------------------------------------------------------------
# Synthetic positive and negative fixture self-tests
# ---------------------------------------------------------------------------


def _write_files(root: Path, files: dict[str, str]) -> Path:
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return root


def _make_clean_l4_tree(root: Path) -> Path:
    return _write_files(
        root,
        {
            "app/__init__.py": "",
            "app/formatting.py": "def format_duration(s: float) -> str:\n    return f'{s:.1f}s'\n",
            "app/progress/__init__.py": "",
            "app/progress/pull_log.py": (
                "from ..formatting import format_duration\n"
                "from ...kernel import ids\n"
                "from ...storage import store\n"
                "from ...project import layout\n"
            ),
            "app/notifications/__init__.py": "",
            "app/notifications/store.py": (
                "from ..formatting import format_duration\n"
                "from ..progress.pull_log import format_duration as _fd\n"
                "from ...kernel import ids\n"
                "from ...storage import store\n"
                "from ...project import layout\n"
                "from ...projections import sink\n"
            ),
            "app/notifications/delivery.py": "from .store import _fd\n",
            "app/queries/__init__.py": "",
            "app/queries/facade.py": (
                "from ..formatting import format_duration\n"
                "from ..progress import pull_log\n"
                "from ..notifications.store import _fd\n"
                "from ...agent.telemetry import TelemetryReader\n"
                "from ...projections import sink\n"
            ),
            "app/commands/__init__.py": "",
            "app/commands/task_ops.py": (
                "from ..formatting import format_duration\n"
                "from ..progress import pull_log\n"
                "from ..notifications import delivery\n"
                "from ..queries import facade\n"
            ),
            "app/cli/__init__.py": "",
            "app/cli/dispatch.py": (
                "from ..formatting import format_duration\n"
                "from ..progress import pull_log\n"
                "from ..notifications import store\n"
                "from ..queries import facade\n"
                "from ..commands import task_ops\n"
            ),
            "entry/__init__.py": "",
            "entry/runner.py": "from ..storage import store\nfrom ..kernel import ids\nfrom ..execution import runner\nfrom ..project import store as ps\n",
            "entry/worker.py": (
                "from ..storage import store\n"
                "from ..kernel import ids\n"
                "from ..isolation import worker\n"
                "from ..project import store as ps\n"
                "from ..projections import sink\n"
                "from ..app.formatting import format_duration\n"
                "from ..app.progress import projector\n"
                "from ..app.notifications import delivery\n"
            ),
            "entry/agent.py": (
                "from ..storage import store\n"
                "from ..kernel import ids\n"
                "from ..machine import paths\n"
                "from ..execution import supervisor\n"
                "from ..isolation import pool\n"
                "from ..agent import daemon\n"
                "from ..app.notifications import cleanup, store as nstore\n"
            ),
            "entry/cli.py": (
                "from ..storage import store\n"
                "from ..kernel import ids\n"
                "from ..agent.telemetry import TelemetryReader\n"
                "from ..app.cli import dispatch\n"
            ),
        },
    )


def test_synthetic_clean_l4_tree_passes(tmp_path: Path) -> None:
    pkg = _make_clean_l4_tree(tmp_path / "clean")
    assert scan_l4_boundary_violations(pkg, QEXP_PACKAGE) == []


def test_synthetic_rich_forbidden_anywhere(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "rich_bad",
        {
            "app/cli/watch.py": "from rich.live import Live\n",
            "app/formatting.py": "import rich\n",
            "entry/cli.py": "import rich.console\n",
        },
    )
    violations = scan_l4_boundary_violations(pkg, QEXP_PACKAGE)
    assert any("app/cli/watch.py" in v and "rich import forbidden" in v for v in violations)
    assert any("app/formatting.py" in v and "rich import forbidden" in v for v in violations)
    assert any("entry/cli.py" in v and "rich import forbidden" in v for v in violations)


def test_synthetic_formatting_must_be_stdlib_leaf(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "fmt_bad",
        {
            "app/formatting.py": "from ..kernel import ids\nfrom .progress import reader\n",
        },
    )
    violations = scan_l4_boundary_violations(pkg, QEXP_PACKAGE)
    assert sum("app/formatting.py" in v and "zero intra-package imports" in v for v in violations) == 2


def test_synthetic_progress_and_notifications_dag_violations(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "pn_bad",
        {
            "app/progress/reader.py": (
                "from ..notifications import store\nfrom ..queries import facade\nfrom ...agent import daemon\n"
            ),
            "app/notifications/feishu.py": (
                "from ..cli import parser\n"
                "from ..commands import task_ops\n"
                "from ..queries import facade\n"
                "from ..progress import reader\n"
                "from ...agent import daemon\n"
                "from ...machine import paths\n"
                "from ...execution import runner\n"
            ),
        },
    )
    v = "\n".join(scan_l4_boundary_violations(pkg, QEXP_PACKAGE))
    assert "app/progress/reader.py" in v and "app.notifications.store" in v
    assert "app/progress/reader.py" in v and "app.queries.facade" in v
    assert "app/progress/reader.py" in v and "agent.daemon" in v
    for forbidden in ("app.cli", "app.commands", "app.queries", "agent.daemon", "machine.paths", "execution.runner"):
        assert forbidden in v
    assert "may import only app.progress.pull_log" in v


def test_synthetic_queries_read_only_and_agent_restrictions(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "q_bad",
        {
            "app/queries/bad.py": (
                "from ..notifications import delivery, cleanup\n"
                "from ..commands import task_ops\n"
                "from ..cli import dispatch\n"
                "from ...project.tx import ProjectTx\n"
                "from ...projections.runner import ObligationRunner\n"
                "from ...storage.cas_cell import cas_publish\n"
                "from ...storage.store import atomic_replace_json, create_if_absent_json\n"
                "from ...agent import daemon, progress_mailbox, idle_controller\n"
            ),
        },
    )
    v = "\n".join(scan_l4_boundary_violations(pkg, QEXP_PACKAGE))
    for expected in (
        "app.notifications.delivery",
        "app.notifications.cleanup",
        "app.commands.task_ops",
        "app.cli.dispatch",
        "ProjectTx",
        "ObligationRunner",
        "cas_publish",
        "atomic_replace_json",
        "create_if_absent_json",
        "agent.daemon",
        "agent.progress_mailbox",
        "agent.idle_controller",
    ):
        assert expected in v, f"missing expected violation {expected!r} in:\n{v}"


def test_synthetic_commands_and_cli_upward_edges_caught(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "cc_bad",
        {
            "app/commands/bad.py": "from ..cli import dispatch\nfrom ...entry import cli\n",
            "app/cli/bad.py": "from ...entry import agent\n",
        },
    )
    v = "\n".join(scan_l4_boundary_violations(pkg, QEXP_PACKAGE))
    assert "app/commands/bad.py" in v and "app.cli.dispatch" in v
    assert "app/commands/bad.py" in v and "entry.cli" in v
    assert "app/cli/bad.py" in v and "entry.agent" in v


def test_synthetic_entry_allowlists_caught(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "entry_bad",
        {
            "entry/runner.py": (
                "from ..app import formatting\n"
                "from ..agent import daemon\n"
                "from ..machine import paths\n"
                "from ..projections import sink\n"
                "from ..isolation import pool\n"
            ),
            "entry/worker.py": (
                "from ..agent import daemon\n"
                "from ..machine import paths\n"
                "from ..execution import runner\n"
                "from ..app.cli import dispatch\n"
                "from ..app.queries import facade\n"
                "from ..app.commands import task_ops\n"
            ),
            "entry/agent.py": (
                "from ..project import store\n"
                "from ..projections import sink\n"
                "from ..app.cli import dispatch\n"
                "from ..app.queries import facade\n"
                "from ..app.commands import task_ops\n"
                "from ..app.progress import projector\n"
                "from ..app.notifications import delivery\n"
            ),
            "entry/cli.py": (
                "from ..agent import reactor, local_lanes, progress_mailbox, idle_controller\n"
                "from ..execution import idle_guardian\n"
                "import torch\n"
                "import numpy\n"
            ),
        },
    )
    v = "\n".join(scan_l4_boundary_violations(pkg, QEXP_PACKAGE))
    for marker in (
        "entry/runner.py",
        "entry/worker.py",
        "entry/agent.py",
        "entry/cli.py",
        "execution.idle_guardian",
        "agent.reactor",
        "agent.local_lanes",
        "agent.progress_mailbox",
        "agent.idle_controller",
        "app.notifications.delivery",
        "app.progress.projector",
        "torch",
        "numpy",
    ):
        assert marker in v, f"missing {marker!r} in:\n{v}"


def test_synthetic_sdk_stdlib_and_mkdir_fixtures(tmp_path: Path) -> None:
    clean = _write_files(
        tmp_path / "sdk_clean",
        {
            "__init__.py": "from . import progress\n",
            "_wire_v3.py": "import json, os, stat\n",
            "progress.py": "import threading\nfrom ._wire_v3 import PROTOCOL_VERSION_V3\n",
        },
    )
    assert scan_sdk_stdlib_violations(clean) == []

    bad = _write_files(
        tmp_path / "sdk_bad",
        {
            "progress.py": (
                "import yaml\n"
                "import numpy\n"
                "from qqtools.plugins.qexp_v2.kernel import ids\n"
                "from os import makedirs\n"
                "from pathlib import Path\n"
                "Path('x').mkdir(parents=True)\n"
                "makedirs('y')\n"
            ),
        },
    )
    v = "\n".join(scan_sdk_stdlib_violations(bad))
    assert "sdk non-stdlib import (yaml)" in v
    assert "sdk non-stdlib import (numpy)" in v
    assert "sdk forbidden plugin import (qqtools.plugins.qexp_v2.kernel)" in v
    assert "sdk forbidden mkdir import (makedirs)" in v
    assert "sdk forbidden call (mkdir)" in v
    assert "sdk forbidden call (makedirs)" in v

    nested_bad = _write_files(
        tmp_path / "sdk_nested_bad",
        {
            "__init__.py": "from . import progress\n",
            "sub/bad.py": "import yaml\nfrom pathlib import Path\nPath('d').mkdir()\n",
        },
    )
    vn = "\n".join(scan_sdk_stdlib_violations(nested_bad))
    assert "sub/bad.py" in vn and "sdk non-stdlib import (yaml)" in vn
    assert "sub/bad.py" in vn and "sdk forbidden call (mkdir)" in vn


def test_synthetic_r1_tightened_boundaries_caught(tmp_path: Path) -> None:
    # app/formatting.py must reject non-stdlib imports.
    pkg_fmt = _write_files(tmp_path / "fmt_ext", {"app/formatting.py": "import yaml\n"})
    assert any(
        "app/formatting.py" in v and "stdlib-only" in v for v in scan_l4_boundary_violations(pkg_fmt, QEXP_PACKAGE)
    )

    # app/progress/projector.py may import isolation.contracts, other progress files may not.
    pkg_prog = _write_files(
        tmp_path / "prog_iso",
        {
            "app/progress/projector.py": "from ...isolation.contracts import PublishProgressRequestPayload\n",
            "app/progress/reader.py": "from ...isolation.contracts import PublishProgressRequestPayload\n",
        },
    )
    vp = scan_l4_boundary_violations(pkg_prog, QEXP_PACKAGE)
    assert not any("app/progress/projector.py" in v for v in vp)
    assert any("app/progress/reader.py" in v and "isolation.contracts" in v for v in vp)

    # app/queries/ must reject .exclusive() and mutating ledger/store method calls.
    pkg_q = _write_files(
        tmp_path / "q_mut",
        {
            "app/queries/bad_mut.py": (
                "def f(locks, ledger, store):\n"
                "    locks.exclusive('k')\n"
                "    ledger.reserve_provisional()\n"
                "    ledger.apply_transition()\n"
                "    store.commit_claim()\n"
                "    store.record_cleanup_ack()\n"
                "    store.save_progress_policy()\n"
                "    store.write_mount_qualification()\n"
                "    store.delete_task()\n"
                "    store.retire_machine()\n"
                "    store.ensure_directory('x')\n"
            ),
        },
    )
    vq = "\n".join(scan_l4_boundary_violations(pkg_q, QEXP_PACKAGE))
    for name in (
        "exclusive",
        "reserve_provisional",
        "apply_transition",
        "commit_claim",
        "record_cleanup_ack",
        "save_progress_policy",
        "write_mount_qualification",
        "delete_task",
        "retire_machine",
        "ensure_directory",
    ):
        assert f"mutating method ({name})" in vq, f"missing {name!r} in:\n{vq}"

    # entry/worker.py positive allowlist catches app.progress.pull_log and app.notifications.cleanup.
    pkg_w = _write_files(
        tmp_path / "worker_pos",
        {
            "entry/worker.py": ("from ..app.progress import pull_log\nfrom ..app.notifications import cleanup\n"),
        },
    )
    vw = "\n".join(scan_l4_boundary_violations(pkg_w, QEXP_PACKAGE))
    assert "app.progress.pull_log" in vw
    assert "app.notifications.cleanup" in vw

    # entry/runner.py positive allowlist catches execution.supervisor and execution.launcher.
    pkg_r = _write_files(
        tmp_path / "runner_pos",
        {
            "entry/runner.py": (
                "from ..execution import supervisor\n"
                "from ..execution import launcher\n"
                "from ..project import tx\n"
                "from ..project import submission\n"
            ),
        },
    )
    vr = "\n".join(scan_l4_boundary_violations(pkg_r, QEXP_PACKAGE))
    assert "execution.supervisor" in vr
    assert "execution.launcher" in vr
    assert "project.tx" in vr
    assert "project.submission" in vr

    # app/queries/ catches real CapacityLedger mutation methods.
    pkg_q_cap = _write_files(
        tmp_path / "q_cap_mut",
        {
            "app/queries/cap_mut.py": (
                "def f(ledger):\n"
                "    ledger.set_cpu_lane_capacity(4)\n"
                "    ledger.release_unprepared_offer('a')\n"
                "    ledger.initialize_preemptible_lease_slot()\n"
                "    ledger.prepare_preemptible_lease()\n"
                "    ledger.begin_preemptible_lease()\n"
                "    ledger.activate_preemptible_lease_and_send()\n"
                "    ledger.confirm_preemptible_lease_running()\n"
                "    ledger.request_preemptible_stop()\n"
                "    ledger.release_preemptible_lease()\n"
                "    ledger.run_cold_start_census()\n"
                "    ledger.snapshot_occupancy()\n"
                "    ledger.list_responsibilities()\n"
            ),
        },
    )
    vqc = "\n".join(scan_l4_boundary_violations(pkg_q_cap, QEXP_PACKAGE))
    for method in (
        "set_cpu_lane_capacity",
        "release_unprepared_offer",
        "initialize_preemptible_lease_slot",
        "prepare_preemptible_lease",
        "begin_preemptible_lease",
        "activate_preemptible_lease_and_send",
        "confirm_preemptible_lease_running",
        "request_preemptible_stop",
        "release_preemptible_lease",
        "run_cold_start_census",
        "snapshot_occupancy",
        "list_responsibilities",
    ):
        assert f"mutating method ({method})" in vqc, f"missing {method!r} in:\n{vqc}"

    # entry/runner.py rejects unauthorized project symbols and wildcard imports.
    pkg_r_sym = _write_files(
        tmp_path / "runner_sym",
        {
            "entry/runner.py": ("from ..project.store import ProjectStore, ProjectTx\nfrom ..project.store import *\n"),
        },
    )
    vrs = "\n".join(scan_l4_boundary_violations(pkg_r_sym, QEXP_PACKAGE))
    assert "project.store.ProjectStore" not in vrs
    assert "project.store.ProjectTx" in vrs
    assert "wildcard import forbidden" in vrs

    # entry/agent.py positive allowlist catches app.formatting and app.notifications.feishu.
    pkg_a = _write_files(
        tmp_path / "agent_pos",
        {
            "entry/agent.py": (
                "from ..app import formatting\n"
                "from ..app.notifications import feishu\n"
                "from ..app.notifications import models\n"
            ),
        },
    )
    va = "\n".join(scan_l4_boundary_violations(pkg_a, QEXP_PACKAGE))
    assert "app.formatting" in va
    assert "app.notifications.feishu" in va
    assert "app.notifications.models" in va
