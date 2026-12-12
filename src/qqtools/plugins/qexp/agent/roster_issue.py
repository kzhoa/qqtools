"""Safe, actionable explanations for failed read-only roster observations.

QQTOOLS-COMPAT-0035: Distinguishes eligible L1 v1->v2 inventory migration from
repairable enablement divergence and blocked naming/transaction conflicts while
keeping observation strictly read-only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..runtime.store import read_regular_json_limited
from .bindings import RECOVERY_REGISTRY_VERSION, REGISTRY_VERSION, decode_registry
from .context import MachineRuntime
from .inventory import INVENTORY_VERSION, DuplicateInventoryEntry, decode_inventory
from .inventory_migration import LEGACY_INVENTORY_VERSION, inspect_v1_inventory_migration

if TYPE_CHECKING:
    from .inventory_migration import InventoryMigrationPlan

ROSTER_LIMIT = 16 * 1024 * 1024


def _v1_inventory_issue_details(plan: InventoryMigrationPlan) -> dict[str, Any]:
    """Build read-only v1 migration classification fields without mutating state."""
    if plan.status == "eligible":
        return {
            "migration_eligible": True,
            "migration_status": "eligible",
            "message": "Local inventory is v1; v2 is required.",
            "guidance": (
                "Restart or start the local agent (`qexp agent restart` or `qexp agent start`) to "
                "automatically migrate the local inventory to v2 without interrupting running workloads. "
                "Do not edit the version."
            ),
        }
    if plan.status == "enablement_mismatch":
        return {
            "migration_eligible": False,
            "migration_status": "repairable",
            "migration_blocker": "enablement_mismatch",
            "affected_projects": [dict(item) for item in plan.enablement_mismatches],
            "message": (
                "Local inventory is v1 (v2 is required) and cannot auto-migrate because "
                "inventory enablement diverges from the authoritative registry."
            ),
            "guidance": (
                "Run `qexp doctor --fix` to preview and repair enablement from the registry during "
                "v1 -> v2 migration. Restarting will not resolve this divergence."
            ),
        }

    blockers = [dict(item) for item in plan.blockers]
    blocker_code = plan.blocker_code
    first = blockers[0] if blockers else {}
    if blocker_code in {"name_conflict", "binding_name_mismatch"}:
        project_id = first.get("project_id") or "unknown"
        registered_name = first.get("registered_name") or "unknown"
        machine_name = first.get("machine_name") or plan.agent_name or "unknown"
        message = (
            f"Local inventory is v1 (v2 is required) and cannot be migrated safely: "
            f"Project {project_id!r} uses name {registered_name!r}, machine name is {machine_name!r}."
        )
        guidance = (
            "Action required: resolve the registration name conflict with the machine owner. "
            "No files changed. Restarting will not resolve this conflict."
        )
    elif blocker_code == "unresolved_name":
        message = (
            "Local inventory is v1 (v2 is required) and cannot be migrated safely: "
            f"{plan.blocker_message or 'legacy naming is unresolved.'}"
        )
        guidance = (
            "Action required: resolve the unresolved legacy naming with the machine owner. "
            "No files changed. Restarting will not convert this file."
        )
    else:
        detail = plan.blocker_message or "local inventory migration is blocked."
        message = f"Local inventory is v1 (v2 is required) and cannot be migrated automatically: {detail}"
        guidance = (
            "Preserve the local files and resolve the reported blocker. "
            "No files changed. Restarting will not resolve this blocker."
        )
    return {
        "migration_eligible": False,
        "migration_status": "blocked",
        "migration_blocker": blocker_code,
        "blockers": blockers,
        "message": message,
        "guidance": guidance,
    }


def record_issue(
    path: Path,
    raw: dict[str, Any] | None = None,
    *,
    code: str = "malformed_record",
    migration_plan: InventoryMigrationPlan | None = None,
) -> dict[str, Any]:
    """Describe an already failed read/decode without exposing record contents."""
    record = path.stem
    versions = [INVENTORY_VERSION] if record == "inventory" else [REGISTRY_VERSION, RECOVERY_REGISTRY_VERSION]
    body = raw.get(record) if isinstance(raw, dict) else None
    version = body.get("version") if isinstance(body, dict) else None
    issue: dict[str, Any] = {"record": record, "path": str(path)}
    guidance = "Preserve the local files. Ask the machine administrator to recover the matching inventory and registry."
    if type(version) is int and version not in versions:
        code = "unsupported_version"
        issue.update(version=version, supported_versions=versions)
        supported = " or ".join(f"v{v}" for v in versions)
        if record == "inventory" and version == LEGACY_INVENTORY_VERSION:
            if migration_plan is not None:
                details = _v1_inventory_issue_details(migration_plan)
                message = details.pop("message")
                guidance = details.pop("guidance")
                issue.update(details)
            else:
                message = f"Local {record} is v{version}; {supported} is required."
                guidance = (
                    "Inspect migration eligibility with `qexp status` or `qexp doctor` before restarting. "
                    "Do not edit the version."
                )
        else:
            message = f"Local {record} is v{version}; {supported} is required."
            guidance = (
                "Restarting will not convert this file. Preserve it and request a supported upgrade. "
                "Do not edit the version."
            )
    else:
        reason = {
            "permission_denied": "access denied",
            "missing": "file missing",
            "invalid_json": "invalid JSON",
            "duplicate_identity": "duplicate project ID or path",
            "malformed_record": "invalid record fields",
            "unavailable": "cannot read safely",
        }[code]
        message = f"Local {record} unavailable: {reason}."
        if code == "permission_denied":
            guidance = "Check file ownership and read access for the agent account."
    return {**issue, "code": code, "message": message, "guidance": guidance}


def roster_issues(runtime: MachineRuntime) -> list[dict[str, Any]]:
    """Diagnose a failed observation; a second read never upgrades its verdict."""
    issues = []
    for record, decode in [("inventory", decode_inventory), ("registry", decode_registry)]:
        path = runtime.paths[record]
        raw = None
        migration_plan = None
        try:
            raw = read_regular_json_limited(path, max_bytes=ROSTER_LIMIT)
            _, rows = decode(raw)
            if len({r.project_id for r in rows}) == len(rows) == len({r.shared_root for r in rows}):
                continue
            code = "duplicate_identity"
        except FileNotFoundError:
            code = "missing"
        except PermissionError:
            code = "permission_denied"
        except (json.JSONDecodeError, UnicodeDecodeError):
            code = "invalid_json"
        except OSError:
            code = "unavailable"
        except DuplicateInventoryEntry:
            code = "duplicate_identity"
        except (ValueError, RuntimeError, TypeError, KeyError):
            code = "malformed_record"
        if record == "inventory" and isinstance(raw, dict):
            body = raw.get("inventory")
            if (
                isinstance(body, dict)
                and type(body.get("version")) is int
                and body["version"] == LEGACY_INVENTORY_VERSION
            ):
                migration_plan = inspect_v1_inventory_migration(runtime)
        issues.append(record_issue(path, raw, code=code, migration_plan=migration_plan))
    return issues
