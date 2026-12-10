#!/usr/bin/env python3
"""Enforce the repository's Unit and Integration lane boundaries."""

from __future__ import annotations

import ast
import os
from concurrent.futures import ThreadPoolExecutor
from configparser import ConfigParser
from configparser import Error as ConfigError
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RETIRED_TOX_LANES = (
    "testenv:qexp-fast",
    "testenv:qexp-host-exclusive",
    "testenv:qexp-stress",
)
SHARED_PREFLIGHT_RUNNER = Path("scripts/ci/run_preflight.py")
UNIT_FORBIDDEN_MARKERS = (
    "integration",
    "qexp_fast_io",
    "qexp_integration",
    "host_exclusive",
    "machine_lab",
)
UNIT_FORBIDDEN_MARKER_SET = frozenset(UNIT_FORBIDDEN_MARKERS)
REAL_PROCESS_CALLS = frozenset(
    {
        "multiprocessing.Process",
        "subprocess.Popen",
        "subprocess.call",
        "subprocess.check_call",
        "subprocess.check_output",
        "subprocess.run",
    }
)


def _pytest_aliases(module: ast.Module) -> tuple[set[str], set[str]]:
    pytest_aliases: set[str] = set()
    mark_aliases: set[str] = set()
    for node in module.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pytest":
                    pytest_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "pytest":
            for alias in node.names:
                if alias.name == "mark":
                    mark_aliases.add(alias.asname or alias.name)
    return pytest_aliases, mark_aliases


def _matched_pytest_marker(
    node: ast.AST,
    pytest_aliases: set[str],
    mark_aliases: set[str],
    markers: frozenset[str],
) -> str | None:
    if not isinstance(node, ast.Attribute) or node.attr not in markers:
        return None
    owner = node.value
    if isinstance(owner, ast.Name) and owner.id in mark_aliases:
        return node.attr
    if (
        isinstance(owner, ast.Attribute)
        and owner.attr == "mark"
        and isinstance(owner.value, ast.Name)
        and owner.value.id in pytest_aliases
    ):
        return node.attr
    return None


def _uses_pytest_marker(path: Path, marker: str) -> bool:
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    pytest_aliases, mark_aliases = _pytest_aliases(module)
    target = frozenset({marker})
    return any(
        _matched_pytest_marker(node, pytest_aliases, mark_aliases, target) is not None for node in ast.walk(module)
    )


def _import_aliases(module: ast.Module) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for node in module.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return aliases


def _call_name(node: ast.Call, aliases: dict[str, str]) -> str | None:
    parts: list[str] = []
    owner: ast.expr = node.func
    while isinstance(owner, ast.Attribute):
        parts.append(owner.attr)
        owner = owner.value
    if not isinstance(owner, ast.Name):
        return None
    parts.append(aliases.get(owner.id, owner.id))
    return ".".join(reversed(parts))


def _real_process_calls(path: Path) -> list[tuple[int, str]]:
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    aliases = _import_aliases(module)
    calls: list[tuple[int, str]] = []
    for node in ast.walk(module):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node, aliases)
        if name in REAL_PROCESS_CALLS:
            calls.append((node.lineno, name))
    return sorted(calls)


def _scan_unit_file(path: Path, repo_root: Path) -> list[str]:
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    pytest_aliases, mark_aliases = _pytest_aliases(module)
    aliases = _import_aliases(module)
    found_markers: set[str] = set()
    calls: list[tuple[int, str]] = []
    for node in ast.walk(module):
        marker = _matched_pytest_marker(node, pytest_aliases, mark_aliases, UNIT_FORBIDDEN_MARKER_SET)
        if marker is not None:
            found_markers.add(marker)
        elif isinstance(node, ast.Call):
            name = _call_name(node, aliases)
            if name in REAL_PROCESS_CALLS:
                calls.append((node.lineno, name))
    relative = path.relative_to(repo_root)
    errors = [f"Unit may not use {marker}: {relative}" for marker in UNIT_FORBIDDEN_MARKERS if marker in found_markers]
    errors.extend(f"Unit may not start real processes: {relative}:{line} uses {call}" for line, call in sorted(calls))
    return errors


def _scan_integration_file(path: Path, repo_root: Path) -> list[str]:
    if _uses_pytest_marker(path, "host_exclusive"):
        return [f"Integration may not use host_exclusive: {path.relative_to(repo_root)}"]
    return []


def _check_marker_boundaries(repo_root: Path) -> list[str]:
    unit_paths = sorted((repo_root / "tests/unit").rglob("test_*.py"))
    integration_paths = sorted((repo_root / "tests/integration").rglob("test_*.py"))
    max_workers = min(max(1, os.cpu_count() or 1), 8)
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        unit_futures = [executor.submit(_scan_unit_file, path, repo_root) for path in unit_paths]
        integration_futures = [executor.submit(_scan_integration_file, path, repo_root) for path in integration_paths]
        for future in unit_futures:
            errors.extend(future.result())
        for future in integration_futures:
            errors.extend(future.result())
    return errors


def _load_tox_config(path: Path) -> ConfigParser:
    config = ConfigParser(interpolation=None)
    with path.open(encoding="utf-8") as file:
        config.read_file(file)
    return config


def _section_commands(config: ConfigParser, section: str) -> str | None:
    if not config.has_section(section):
        return None
    return config.get(section, "commands", fallback="")


def _preflight_contract_text(repo_root: Path, preflight_commands: str | None) -> tuple[str | None, list[str]]:
    """Return the executable preflight contract, following the shared runner when configured."""
    if preflight_commands is None:
        return None, []
    runner_name = SHARED_PREFLIGHT_RUNNER.as_posix()
    if runner_name not in preflight_commands:
        return preflight_commands, []
    runner_path = repo_root / SHARED_PREFLIGHT_RUNNER
    if not runner_path.is_file():
        return preflight_commands, [f"preflight shared runner is absent: {runner_name}"]
    return f"{preflight_commands}\n{runner_path.read_text(encoding='utf-8')}", []


def _check_tox_boundaries(repo_root: Path) -> list[str]:
    try:
        config = _load_tox_config(repo_root / "tox.ini")
    except ConfigError as error:
        return [f"tox.ini could not be parsed: {error}"]

    errors: list[str] = []
    if any(config.has_section(section) for section in RETIRED_TOX_LANES):
        errors.append("retired qexp tox lanes are present")

    preflight_commands = _section_commands(config, "testenv:preflight")
    preflight_contract, contract_errors = _preflight_contract_text(repo_root, preflight_commands)
    errors.extend(contract_errors)
    if preflight_contract is None or not all(
        path in preflight_contract for path in ("tests/unit", "tests/integration")
    ):
        errors.append("preflight must collect only Unit and Integration tests")
    lifecycle_test = "tests/integration/qexp/test_agent_lifecycle_independence.py"
    if preflight_contract is None or lifecycle_test not in preflight_contract:
        errors.append("preflight must run the representative qexp lifecycle gate")

    parallel_commands = _section_commands(config, "testenv:qexp-lifecycle-parallel")
    if parallel_commands is None:
        errors.append("controlled qexp lifecycle parallel lane is absent")
    else:
        if (
            "--lifecycle-gate=full" not in parallel_commands
            or "-n 4" not in parallel_commands
            or "--dist load" not in parallel_commands
        ):
            errors.append("controlled lifecycle lane must run the full gate with four isolated workers")

    qexp_commands = _section_commands(config, "testenv:qexp-integration")
    if qexp_commands is None:
        errors.append("complete qexp integration lane is absent")
    else:
        if "python scripts/qexp_integration_gate.py --budget-seconds 600" not in qexp_commands:
            errors.append("qexp integration must use the bounded two-phase aggregate gate")

    return errors


def check_test_lanes(repo_root: Path = REPO_ROOT) -> list[str]:
    """Return violations of the repository's executable test-lane boundaries."""
    errors = [
        *_check_marker_boundaries(repo_root),
        *_check_tox_boundaries(repo_root),
    ]
    lifecycle_test = repo_root / "tests/integration/qexp/test_agent_lifecycle_independence.py"
    if not lifecycle_test.is_file():
        errors.append("qexp lifecycle gate test is absent")
    return errors


def main() -> int:
    errors = check_test_lanes()
    if errors:
        details = "\n".join(f"- {error}" for error in errors)
        raise SystemExit(f"test lane governance failed:\n{details}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
