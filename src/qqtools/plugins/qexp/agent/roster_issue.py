"""Safe, actionable explanations for failed read-only roster observations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..runtime.store import read_regular_json_limited
from .bindings import RECOVERY_REGISTRY_VERSION, REGISTRY_VERSION, decode_registry
from .context import MachineRuntime
from .inventory import INVENTORY_VERSION, DuplicateInventoryEntry, decode_inventory

ROSTER_LIMIT = 16 * 1024 * 1024


def record_issue(
    path: Path,
    raw: dict[str, Any] | None = None,
    *,
    code: str = "malformed_record",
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
        issues.append(record_issue(path, raw, code=code))
    return issues
