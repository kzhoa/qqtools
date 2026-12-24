"""Pure static dual-domain lock-rank gates for ``qexp_v2``."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from tests.unit.qexp.gates.manifests import (
    EXPECTED_LOCAL_LOCK_RANKS,
    EXPECTED_SHARED_LOCK_RANKS,
    LANDED_LOCK_RANK_OWNERS,
    LockRankSpec,
)

PROJECT_ROOT = Path(__file__).resolve().parents[4]
QEXP_V2_ROOT = PROJECT_ROOT / "src" / "qqtools" / "plugins" / "qexp"

ALL_EXPECTED_LOCK_RANKS: tuple[LockRankSpec, ...] = (
    *EXPECTED_SHARED_LOCK_RANKS,
    *EXPECTED_LOCAL_LOCK_RANKS,
)


def validate_lock_rank_specs(specs: Sequence[LockRankSpec]) -> list[str]:
    """Validate authoritative lock-rank manifest tables for domain invariants."""
    errors: list[str] = []
    seen_rank: dict[tuple[str, int], str] = {}
    seen_name: dict[tuple[str, str], int] = {}

    for spec in specs:
        if spec.domain not in {"shared", "local"}:
            errors.append(f"invalid lock domain {spec.domain!r} for {spec.name}")
            continue
        if type(spec.rank) is not int or spec.rank <= 0:
            errors.append(f"invalid lock rank {spec.rank!r} for {spec.domain}:{spec.name}")
        if not spec.name or not spec.name.isupper():
            errors.append(f"invalid lock constant name {spec.name!r} for {spec.domain}:{spec.rank}")
        if not spec.owner_relpath:
            errors.append(f"missing owner_relpath for {spec.domain}:{spec.name}")
        if (
            not spec.declaring_relpath
            or spec.declaring_relpath.endswith("/")
            or not spec.declaring_relpath.endswith(".py")
        ):
            errors.append(
                f"invalid declaring_relpath {spec.declaring_relpath!r} for {spec.domain}:{spec.name} "
                "(must be an exact .py file)"
            )
        elif spec.owner_relpath:
            if spec.owner_relpath.endswith("/"):
                if not spec.declaring_relpath.startswith(spec.owner_relpath):
                    errors.append(
                        f"declaring_relpath {spec.declaring_relpath!r} outside owner_relpath {spec.owner_relpath!r}"
                    )
            elif spec.declaring_relpath != spec.owner_relpath:
                errors.append(
                    f"declaring_relpath {spec.declaring_relpath!r} does not match owner_relpath {spec.owner_relpath!r}"
                )
        if not spec.lock_path_pattern:
            errors.append(f"missing lock_path_pattern for {spec.domain}:{spec.name}")

        rank_key = (spec.domain, spec.rank)
        if rank_key in seen_rank:
            errors.append(f"duplicate ({spec.domain}, {spec.rank}) between {seen_rank[rank_key]} and {spec.name}")
        else:
            seen_rank[rank_key] = spec.name

        name_key = (spec.domain, spec.name)
        if name_key in seen_name:
            errors.append(
                f"duplicate lock name ({spec.domain}, {spec.name}) with ranks {seen_name[name_key]} and {spec.rank}"
            )
        else:
            seen_name[name_key] = spec.rank

    return sorted(errors)


def _owner_matches(declaring_relpath: str, owner_entry: str) -> bool:
    if owner_entry.endswith("/"):
        return declaring_relpath.startswith(owner_entry)
    return declaring_relpath == owner_entry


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


def _resolve_symbol_aliases(aliases: dict[str, str], simple_assigns: list[tuple[str, ast.expr]]) -> dict[str, str]:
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


def _is_int_enum_expr(expr: ast.expr, aliases: dict[str, str]) -> bool:
    """Return True ONLY when ``expr`` positively resolves to ``enum.IntEnum``."""
    return _dotted_name(expr, aliases) == "enum.IntEnum"


def _is_enum_expr(expr: ast.expr, aliases: dict[str, str]) -> bool:
    dotted = _dotted_name(expr, aliases)
    if dotted in {"enum.Enum", "enum.IntEnum", "enum.StrEnum", "Enum", "IntEnum", "StrEnum"}:
        return True
    return False


def _prefix_domain(name: str) -> Literal["shared", "local"] | None:
    if name.startswith("Shared"):
        return "shared"
    if name.startswith("Local"):
        return "local"
    return None


def _is_lock_rank_class_name(name: str) -> bool:
    upper = name.upper()
    return "LOCK" in upper and "RANK" in upper


def _is_rank_class_name(name: str) -> bool:
    return "RANK" in name.upper()


def _extract_strict_positive_int(expr: ast.expr | None) -> int | None:
    if isinstance(expr, ast.Constant) and type(expr.value) is int and expr.value > 0:
        return expr.value
    return None


def _collect_module_level_domains(tree: ast.AST) -> dict[str, Literal["shared", "local"]]:
    domains: dict[str, Literal["shared", "local"]] = {}
    if not isinstance(tree, ast.Module):
        return domains
    for stmt in tree.body:
        target_name: str | None = None
        value_expr: ast.expr | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            target_name = stmt.targets[0].id
            value_expr = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            target_name = stmt.target.id
            value_expr = stmt.value
        if (
            target_name is not None
            and (target_name == "LOCK_DOMAIN" or target_name.endswith("_LOCK_DOMAIN"))
            and isinstance(value_expr, ast.Constant)
            and value_expr.value in {"shared", "local"}
        ):
            domains[target_name] = value_expr.value
    return domains


def _assigned_member_names(class_node: ast.ClassDef) -> set[str]:
    names: set[str] = set()
    for stmt in class_node.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            names.add(stmt.targets[0].id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names.add(stmt.target.id)
    return names


def _extract_lock_rank_declarations(
    path: Path,
    source: str,
    rel: str,
    expected_member_names: frozenset[str],
    declaring_relpaths: frozenset[str],
) -> tuple[
    list[tuple[Literal["shared", "local"], str, int, str, int]],
    list[tuple[Literal["shared", "local"], str, int, str, int]],
    list[str],
]:
    """Return ``(all_declarations, qualifying_declarations, violations)`` from ``path``."""
    tree = ast.parse(source, filename=str(path))
    module_domains = _collect_module_level_domains(tree)
    top_level_class_ids = (
        {id(stmt) for stmt in tree.body if isinstance(stmt, ast.ClassDef)} if isinstance(tree, ast.Module) else set()
    )

    aliases: dict[str, str] = {}
    simple_assigns: list[tuple[str, ast.expr]] = []
    calls: list[ast.Call] = []
    classes: list[ast.ClassDef] = []
    attr_targets: list[tuple[int, ast.Attribute]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    top = alias.name.split(".", 1)[0]
                    aliases[top] = top
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                aliases[bound] = f"{node.module}.{alias.name}"
        elif isinstance(node, ast.Assign):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                simple_assigns.append((node.targets[0].id, node.value))
            for target in node.targets:
                if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
                    attr_targets.append((node.lineno, target))
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.value is not None:
                simple_assigns.append((node.target.id, node.value))
            elif isinstance(node.target, ast.Attribute) and isinstance(node.target.value, ast.Name):
                attr_targets.append((node.lineno, node.target))
        elif isinstance(node, ast.Call):
            calls.append(node)
        elif isinstance(node, ast.ClassDef):
            classes.append(node)

    aliases = _resolve_symbol_aliases(aliases, simple_assigns)

    all_found: list[tuple[Literal["shared", "local"], str, int, str, int]] = []
    qualifying: list[tuple[Literal["shared", "local"], str, int, str, int]] = []
    violations: list[str] = []
    lock_rank_class_names: set[str] = set()

    for node in calls:
        if _is_int_enum_expr(node.func, aliases):
            violations.append(f"{rel}:{node.lineno}: unsupported_rank_expression functional IntEnum() call forbidden")

    for node in classes:
        is_int_enum = any(_is_int_enum_expr(base, aliases) for base in node.bases)
        is_any_enum = is_int_enum or any(_is_enum_expr(base, aliases) for base in node.bases)
        member_names = _assigned_member_names(node)
        has_known_member_in_declarer = rel in declaring_relpaths and bool(member_names & expected_member_names)
        prefix_domain = _prefix_domain(node.name)

        is_lock_rank_candidate = (
            _is_lock_rank_class_name(node.name)
            or (is_any_enum and _is_rank_class_name(node.name) and prefix_domain is not None)
            or (is_int_enum and has_known_member_in_declarer)
        )
        if not is_lock_rank_candidate:
            continue

        lock_rank_class_names.add(node.name)
        is_qualifying = True

        if id(node) not in top_level_class_ids:
            violations.append(
                f"{rel}:{node.lineno}: conditional_lock_rank_declaration {node.name} "
                "(must be an unconditional module-level class)"
            )
            is_qualifying = False

        if not is_int_enum:
            violations.append(
                f"{rel}:{node.lineno}: non_int_enum_lock_rank_class {node.name} (must inherit from enum.IntEnum)"
            )
            is_qualifying = False

        members: list[tuple[str, int, int]] = []
        for stmt in node.body:
            if isinstance(stmt, ast.Pass):
                continue
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                continue

            target_name: str | None = None
            value_expr: ast.expr | None = None

            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                    violations.append(f"{rel}:{stmt.lineno}: unsupported_rank_expression in {node.name}")
                    is_qualifying = False
                    continue
                target_name = stmt.targets[0].id
                value_expr = stmt.value
            elif isinstance(stmt, ast.AnnAssign):
                if not isinstance(stmt.target, ast.Name) or stmt.value is None:
                    violations.append(f"{rel}:{stmt.lineno}: unsupported_rank_expression in {node.name}")
                    is_qualifying = False
                    continue
                target_name = stmt.target.id
                value_expr = stmt.value
            else:
                violations.append(f"{rel}:{stmt.lineno}: unsupported_rank_expression in {node.name}")
                is_qualifying = False
                continue

            val = _extract_strict_positive_int(value_expr)
            if val is None:
                violations.append(f"{rel}:{stmt.lineno}: unsupported_rank_expression for {node.name}.{target_name}")
                is_qualifying = False
                continue
            members.append((target_name, val, stmt.lineno))

        meta_domain = module_domains.get(f"{node.name}_LOCK_DOMAIN") or module_domains.get("LOCK_DOMAIN")
        if meta_domain is not None and prefix_domain is not None and meta_domain != prefix_domain:
            violations.append(
                f"{rel}:{node.lineno}: ambiguous_lock_domain {node.name} prefix {prefix_domain!r} "
                f"conflicts with module LOCK_DOMAIN={meta_domain!r}"
            )
            continue

        class_domain = prefix_domain if prefix_domain is not None else meta_domain
        if class_domain is None:
            violations.append(
                f"{rel}:{node.lineno}: ambiguous_lock_domain for class {node.name} "
                "(require Shared*/Local* prefix or module-level LOCK_DOMAIN = 'shared' | 'local')"
            )
            continue

        for name, rank, lineno in members:
            entry = (class_domain, name, rank, rel, lineno)
            all_found.append(entry)
            if is_qualifying:
                qualifying.append(entry)

    # Reject module-level attribute mutation of lock-rank classes (e.g. `SharedLockRank.ROGUE = 999`).
    for lineno, target in attr_targets:
        if target.value.id in lock_rank_class_names or _is_lock_rank_class_name(target.value.id):
            violations.append(
                f"{rel}:{lineno}: unsupported_rank_expression attribute mutation {target.value.id}.{target.attr}"
            )

    return all_found, qualifying, violations


def scan_lock_rank_declarations(
    package_root: Path,
    expected_specs: Sequence[LockRankSpec],
    *,
    landed_owners: frozenset[str] = LANDED_LOCK_RANK_OWNERS,
) -> list[str]:
    """Scan ``package_root`` lock-rank declarations against ``expected_specs``."""
    violations: list[str] = []
    if not package_root.is_dir():
        return [f"{package_root}: package root directory does not exist"]

    expected_by_domain_name: dict[tuple[str, str], LockRankSpec] = {
        (spec.domain, spec.name): spec for spec in expected_specs
    }
    expected_by_domain_rank: dict[tuple[str, int], LockRankSpec] = {
        (spec.domain, spec.rank): spec for spec in expected_specs
    }
    expected_member_names = frozenset(spec.name for spec in expected_specs)
    declaring_relpaths = frozenset(spec.declaring_relpath for spec in expected_specs)

    py_files = sorted(package_root.rglob("*.py"))
    if len(py_files) < 16:
        sources = [path.read_text(encoding="utf-8") for path in py_files]
    else:
        with ThreadPoolExecutor(max_workers=min(16, len(py_files))) as pool:
            sources = list(pool.map(lambda p: p.read_text(encoding="utf-8"), py_files))
    declarations: list[tuple[Literal["shared", "local"], str, int, str, int]] = []
    qualifying_declarations: list[tuple[Literal["shared", "local"], str, int, str, int]] = []
    for path, source in zip(py_files, sources, strict=True):
        rel = path.relative_to(package_root).as_posix()
        file_decls, file_qualifying, file_violations = _extract_lock_rank_declarations(
            path,
            source,
            rel,
            expected_member_names,
            declaring_relpaths,
        )
        declarations.extend(file_decls)
        qualifying_declarations.extend(file_qualifying)
        violations.extend(file_violations)

    # Check collisions, undeclared members, wrong ranks, and wrong declaring files.
    by_domain_rank: dict[tuple[str, int], list[tuple[str, str, int]]] = defaultdict(list)
    by_domain_name: dict[tuple[str, str], list[tuple[int, str, int]]] = defaultdict(list)

    for domain, name, rank, rel, lineno in declarations:
        by_domain_rank[(domain, rank)].append((name, rel, lineno))
        by_domain_name[(domain, name)].append((rank, rel, lineno))

        reserved = expected_by_domain_rank.get((domain, rank))
        if reserved is not None and (reserved.name != name or rel != reserved.declaring_relpath):
            violations.append(
                f"{rel}:{lineno}: ({domain}, {rank}) {name} collides with reserved owner "
                f"{reserved.declaring_relpath}:{reserved.name}"
            )

        spec = expected_by_domain_name.get((domain, name))
        if spec is None:
            violations.append(f"{rel}:{lineno}: undeclared lock rank member ({domain}, {name})={rank}")
        else:
            if spec.rank != rank:
                violations.append(f"{rel}:{lineno}: ({domain}, {name}) declared rank {rank}, expected {spec.rank}")
            if rel != spec.declaring_relpath:
                violations.append(
                    f"{rel}:{lineno}: ({domain}, {name}) declared in {rel}, expected {spec.declaring_relpath}"
                )

    for (domain, rank), entries in sorted(by_domain_rank.items()):
        if len(entries) > 1:
            desc = ", ".join(f"{rel}:{lineno}:{name}" for name, rel, lineno in entries)
            violations.append(f"duplicate ({domain}, {rank}) declared at {desc}")

    for (domain, name), entries in sorted(by_domain_name.items()):
        if len(entries) > 1:
            desc = ", ".join(f"{rel}:{lineno}={rank}" for rank, rel, lineno in entries)
            violations.append(f"duplicate ({domain}, {name}) declared at {desc}")

    # Verify every landed owner declares all of its expected constants as qualifying module-level IntEnums.
    qualifying_set: set[tuple[str, str, int, str]] = {
        (domain, name, rank, rel) for domain, name, rank, rel, _ in qualifying_declarations
    }
    for owner in sorted(landed_owners):
        owner_specs = [
            spec
            for spec in expected_specs
            if _owner_matches(spec.declaring_relpath, owner) or spec.owner_relpath == owner
        ]
        if not owner_specs:
            violations.append(f"landed lock rank owner {owner!r} has no manifest entries")
            continue
        for spec in owner_specs:
            if (spec.domain, spec.name, spec.rank, spec.declaring_relpath) not in qualifying_set:
                violations.append(
                    f"missing expected lock rank {spec.domain}:{spec.name}={spec.rank} in {spec.declaring_relpath}"
                )

    return sorted(set(violations))


# ---------------------------------------------------------------------------
# Authoritative manifest & real qexp_v2 tests
# ---------------------------------------------------------------------------


def test_authoritative_lock_rank_manifests_are_valid() -> None:
    assert len(EXPECTED_SHARED_LOCK_RANKS) == 15
    assert len(EXPECTED_LOCAL_LOCK_RANKS) == 10
    assert all(spec.domain == "shared" for spec in EXPECTED_SHARED_LOCK_RANKS)
    assert all(spec.domain == "local" for spec in EXPECTED_LOCAL_LOCK_RANKS)
    assert all(spec.declaring_relpath.endswith(".py") for spec in ALL_EXPECTED_LOCK_RANKS)
    assert validate_lock_rank_specs(ALL_EXPECTED_LOCK_RANKS) == []

    # Distinct domains may legitimately share numeric rank values (e.g. SHARED:10 vs LOCAL:10).
    shared_10 = {spec.name for spec in EXPECTED_SHARED_LOCK_RANKS if spec.rank == 10}
    local_10 = {spec.name for spec in EXPECTED_LOCAL_LOCK_RANKS if spec.rank == 10}
    assert shared_10 == {"SCHEMA"}
    assert local_10 == {"SCHEDULER_AUTHORITY"}


def test_manifest_validator_rejects_same_domain_duplicates() -> None:
    dup_rank = (
        LockRankSpec("shared", 10, "A", "project/a.py", "project/a.py", "locks/a.lock"),
        LockRankSpec("shared", 10, "B", "project/b.py", "project/b.py", "locks/b.lock"),
    )
    assert any("duplicate (shared, 10)" in e for e in validate_lock_rank_specs(dup_rank))

    dup_name = (
        LockRankSpec("local", 10, "SAME", "agent/a.py", "agent/a.py", "locks/a.lock"),
        LockRankSpec("local", 20, "SAME", "agent/b.py", "agent/b.py", "locks/b.lock"),
    )
    assert any("duplicate lock name (local, SAME)" in e for e in validate_lock_rank_specs(dup_name))

    dir_declarer = (LockRankSpec("shared", 90, "LEAF", "projections/coverage/", "projections/coverage/", "locks/l"),)
    assert any("invalid declaring_relpath" in e for e in validate_lock_rank_specs(dir_declarer))

    cross_domain_ok = (
        LockRankSpec("shared", 10, "SCHEMA", "project/format.py", "project/format.py", "locks/schema.lock"),
        LockRankSpec("local", 10, "SCHEDULER_AUTHORITY", "agent/daemon.py", "agent/daemon.py", "locks/scheduler.lock"),
    )
    assert validate_lock_rank_specs(cross_domain_ok) == []


def test_qexp_v2_landed_lock_rank_owners() -> None:
    assert (
        scan_lock_rank_declarations(
            QEXP_V2_ROOT,
            ALL_EXPECTED_LOCK_RANKS,
            landed_owners=LANDED_LOCK_RANK_OWNERS,
        )
        == []
    )


# ---------------------------------------------------------------------------
# Synthetic positive and negative fixture self-tests
# ---------------------------------------------------------------------------


def _write_files(root: Path, files: dict[str, str]) -> Path:
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return root


def test_synthetic_cross_domain_coexistence_passes(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "qexp",
        {
            "project/format.py": "from enum import IntEnum\nclass SharedLockRank(IntEnum):\n    SCHEMA = 10\n",
            "agent/daemon.py": "from enum import IntEnum\nclass LocalLockRank(IntEnum):\n    SCHEDULER_AUTHORITY = 10\n",
        },
    )
    assert (
        scan_lock_rank_declarations(
            pkg,
            ALL_EXPECTED_LOCK_RANKS,
            landed_owners=frozenset({"project/format.py", "agent/daemon.py"}),
        )
        == []
    )


def test_synthetic_duplicate_rank_within_domain_caught(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "qexp",
        {
            "project/format.py": (
                "from enum import IntEnum\nclass SharedLockRank(IntEnum):\n    SCHEMA = 10\n    BOGUS = 10\n"
            ),
        },
    )
    violations = scan_lock_rank_declarations(
        pkg,
        ALL_EXPECTED_LOCK_RANKS,
        landed_owners=frozenset({"project/format.py"}),
    )
    joined = "\n".join(violations)
    assert "duplicate (shared, 10)" in joined
    assert "undeclared lock rank member (shared, BOGUS)=10" in joined
    assert "collides with reserved owner project/format.py:SCHEMA" in joined


def test_synthetic_cross_file_duplicate_and_undeclared_owner_caught(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "qexp",
        {
            "project/format.py": "from enum import IntEnum\nclass SharedLockRank(IntEnum):\n    SCHEMA = 10\n",
            "project/rogue.py": "from enum import IntEnum\nclass SharedLockRank(IntEnum):\n    ROGUE = 10\n",
        },
    )
    violations = scan_lock_rank_declarations(
        pkg,
        ALL_EXPECTED_LOCK_RANKS,
        landed_owners=frozenset({"project/format.py"}),
    )
    joined = "\n".join(violations)
    assert "duplicate (shared, 10)" in joined
    assert "project/rogue.py" in joined
    assert "collides with reserved owner project/format.py:SCHEMA" in joined


def test_synthetic_missing_and_mismatched_owner_constant_caught(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "qexp",
        {
            "project/registration.py": (
                "from enum import IntEnum\nclass SharedLockRank(IntEnum):\n    REGISTRATIONS = 99\n"
            ),
        },
    )
    violations = scan_lock_rank_declarations(
        pkg,
        ALL_EXPECTED_LOCK_RANKS,
        landed_owners=frozenset({"project/registration.py"}),
    )
    joined = "\n".join(violations)
    assert "declared rank 99, expected 66" in joined
    assert "missing expected lock rank shared:REGISTRATIONS=66 in project/registration.py" in joined
    assert "missing expected lock rank shared:MACHINE=67 in project/registration.py" in joined


def test_synthetic_duplicate_name_across_files_caught(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "qexp",
        {
            "project/format.py": "from enum import IntEnum\nclass SharedLockRank(IntEnum):\n    SCHEMA = 10\n",
            "project/other.py": "from enum import IntEnum\nclass SharedLockRank(IntEnum):\n    SCHEMA = 99\n",
        },
    )
    violations = scan_lock_rank_declarations(
        pkg,
        ALL_EXPECTED_LOCK_RANKS,
        landed_owners=frozenset({"project/format.py"}),
    )
    joined = "\n".join(violations)
    assert "duplicate (shared, SCHEMA)" in joined


def test_synthetic_astra_enum_alias_expr_domain_and_undeclared_probes_caught(tmp_path: Path) -> None:
    # Probe 1: aliased IntEnum base (from enum import IntEnum as E)
    pkg1 = _write_files(
        tmp_path / "p1",
        {
            "project/format.py": "from enum import IntEnum\nclass SharedLockRank(IntEnum):\n    SCHEMA = 10\n",
            "project/rogue.py": "from enum import IntEnum as E\nclass SharedLockRank(E):\n    ROGUE = 10\n",
        },
    )
    v1 = "\n".join(
        scan_lock_rank_declarations(pkg1, ALL_EXPECTED_LOCK_RANKS, landed_owners=frozenset({"project/format.py"}))
    )
    assert "duplicate (shared, 10)" in v1
    assert "undeclared lock rank member (shared, ROGUE)=10" in v1

    # Probe 1b: aliased enum module (import enum as e; class X(e.IntEnum))
    pkg1b = _write_files(
        tmp_path / "p1b",
        {
            "project/format.py": "from enum import IntEnum\nclass SharedLockRank(IntEnum):\n    SCHEMA = 10\n",
            "project/rogue.py": "import enum as e\nclass SharedLockRank(e.IntEnum):\n    ROGUE = 10\n",
        },
    )
    v1b = "\n".join(
        scan_lock_rank_declarations(pkg1b, ALL_EXPECTED_LOCK_RANKS, landed_owners=frozenset({"project/format.py"}))
    )
    assert "duplicate (shared, 10)" in v1b
    assert "undeclared lock rank member (shared, ROGUE)=10" in v1b

    # Probe 2: non-literal integer expression (ROGUE = 5 + 5)
    pkg2 = _write_files(
        tmp_path / "p2",
        {
            "project/format.py": "from enum import IntEnum\nclass SharedLockRank(IntEnum):\n    SCHEMA = 10\n",
            "project/rogue.py": "from enum import IntEnum\nclass SharedLockRank(IntEnum):\n    ROGUE = 5 + 5\n",
        },
    )
    v2 = "\n".join(
        scan_lock_rank_declarations(pkg2, ALL_EXPECTED_LOCK_RANKS, landed_owners=frozenset({"project/format.py"}))
    )
    assert "unsupported_rank_expression" in v2
    assert "ROGUE" in v2

    # Probe 3: ambiguous lock-rank enum (class LockRank(IntEnum): SCHEMA = 10)
    pkg3 = _write_files(
        tmp_path / "p3",
        {
            "project/format.py": "from enum import IntEnum\nclass LockRank(IntEnum):\n    SCHEMA = 10\n",
        },
    )
    v3 = "\n".join(scan_lock_rank_declarations(pkg3, ALL_EXPECTED_LOCK_RANKS))
    assert "ambiguous_lock_domain" in v3
    assert "LockRank" in v3

    # Probe 4: undeclared member (SharedLockRank.ROGUE = 999) inside class and via mutation
    pkg4 = _write_files(
        tmp_path / "p4",
        {
            "project/format.py": (
                "from enum import IntEnum\nclass SharedLockRank(IntEnum):\n    SCHEMA = 10\n    ROGUE = 999\n"
            ),
        },
    )
    v4 = "\n".join(
        scan_lock_rank_declarations(pkg4, ALL_EXPECTED_LOCK_RANKS, landed_owners=frozenset({"project/format.py"}))
    )
    assert "undeclared lock rank member (shared, ROGUE)=999" in v4

    pkg4b = _write_files(
        tmp_path / "p4b",
        {
            "project/format.py": (
                "from enum import IntEnum\n"
                "class SharedLockRank(IntEnum):\n"
                "    SCHEMA = 10\n"
                "SharedLockRank.ROGUE = 999\n"
                "SharedLockRank.ANNOTATED_BOGUS: int = 998\n"
            ),
        },
    )
    v4b = "\n".join(
        scan_lock_rank_declarations(pkg4b, ALL_EXPECTED_LOCK_RANKS, landed_owners=frozenset({"project/format.py"}))
    )
    assert "unsupported_rank_expression" in v4b
    assert "SharedLockRank.ROGUE" in v4b
    assert "SharedLockRank.ANNOTATED_BOGUS" in v4b


def test_synthetic_exact_declaring_file_enforced_over_directory_owner(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "qexp",
        {
            "projections/coverage/wrong.py": (
                "from enum import IntEnum\nclass SharedLockRank(IntEnum):\n    PROJECTION_LEAF = 90\n"
            ),
        },
    )
    violations = scan_lock_rank_declarations(
        pkg,
        ALL_EXPECTED_LOCK_RANKS,
        landed_owners=frozenset({"projections/coverage/locks.py"}),
    )
    joined = "\n".join(violations)
    assert "declared in projections/coverage/wrong.py, expected projections/coverage/locks.py" in joined
    assert "missing expected lock rank shared:PROJECTION_LEAF=90 in projections/coverage/locks.py" in joined


def test_synthetic_non_qualifying_candidates_cannot_satisfy_landed_owner(tmp_path: Path) -> None:
    # Probe A: plain class without IntEnum inheritance
    pkg_plain = _write_files(
        tmp_path / "plain",
        {
            "project/format.py": "class SharedLockRank:\n    SCHEMA = 10\n",
        },
    )
    v_plain = "\n".join(
        scan_lock_rank_declarations(pkg_plain, ALL_EXPECTED_LOCK_RANKS, landed_owners=frozenset({"project/format.py"}))
    )
    assert "non_int_enum_lock_rank_class" in v_plain
    assert "missing expected lock rank shared:SCHEMA=10 in project/format.py" in v_plain

    # Probe B: conditional IntEnum inside `if False:`
    pkg_cond = _write_files(
        tmp_path / "cond",
        {
            "project/format.py": (
                "from enum import IntEnum\nif False:\n    class SharedLockRank(IntEnum):\n        SCHEMA = 10\n"
            ),
        },
    )
    v_cond = "\n".join(
        scan_lock_rank_declarations(pkg_cond, ALL_EXPECTED_LOCK_RANKS, landed_owners=frozenset({"project/format.py"}))
    )
    assert "conditional_lock_rank_declaration" in v_cond
    assert "missing expected lock rank shared:SCHEMA=10 in project/format.py" in v_cond

    # Probe C: non-integer LOCK_DOMAIN attribute inside IntEnum body (invalid in Python 3.13)
    pkg_str = _write_files(
        tmp_path / "str_attr",
        {
            "project/format.py": (
                "from enum import IntEnum\n"
                "class SharedLockRank(IntEnum):\n"
                '    LOCK_DOMAIN = "shared"\n'
                "    SCHEMA = 10\n"
            ),
        },
    )
    v_str = "\n".join(
        scan_lock_rank_declarations(pkg_str, ALL_EXPECTED_LOCK_RANKS, landed_owners=frozenset({"project/format.py"}))
    )
    assert "unsupported_rank_expression" in v_str
    assert "LOCK_DOMAIN" in v_str
    assert "missing expected lock rank shared:SCHEMA=10 in project/format.py" in v_str


def test_synthetic_unrelated_int_enum_is_not_flagged(tmp_path: Path) -> None:
    pkg = _write_files(
        tmp_path / "unrelated",
        {
            "kernel/status.py": "from enum import IntEnum\nclass Status(IntEnum):\n    READY = 1\n",
            "project/format.py": "from enum import IntEnum\nclass SharedLockRank(IntEnum):\n    SCHEMA = 10\n",
        },
    )
    assert (
        scan_lock_rank_declarations(pkg, ALL_EXPECTED_LOCK_RANKS, landed_owners=frozenset({"project/format.py"})) == []
    )


def test_synthetic_non_int_enum_aliased_as_int_enum_rejected_for_landed_owner(tmp_path: Path) -> None:
    # Negative: `from enum import Enum as IntEnum` must NOT qualify as enum.IntEnum
    pkg_bad = _write_files(
        tmp_path / "bad_alias",
        {
            "project/format.py": "from enum import Enum as IntEnum\nclass SharedLockRank(IntEnum):\n    SCHEMA = 10\n",
        },
    )
    v_bad = "\n".join(
        scan_lock_rank_declarations(pkg_bad, ALL_EXPECTED_LOCK_RANKS, landed_owners=frozenset({"project/format.py"}))
    )
    assert "non_int_enum_lock_rank_class" in v_bad
    assert "missing expected lock rank shared:SCHEMA=10 in project/format.py" in v_bad

    # Positive: genuine `from enum import IntEnum as E` DOES qualify
    pkg_ok = _write_files(
        tmp_path / "good_alias",
        {
            "project/format.py": "from enum import IntEnum as E\nclass SharedLockRank(E):\n    SCHEMA = 10\n",
        },
    )
    assert (
        scan_lock_rank_declarations(pkg_ok, ALL_EXPECTED_LOCK_RANKS, landed_owners=frozenset({"project/format.py"}))
        == []
    )
