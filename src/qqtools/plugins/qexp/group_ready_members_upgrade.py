"""Resume historical Group member activation under its original session ID."""

# QQTOOLS-COMPAT-0027: bridge-only activation of historical member projections.
from __future__ import annotations

import uuid
from pathlib import Path

from .config_types import RootConfig
from .layout import CPU_LANE_CAPABILITY, GROUP_READY_MEMBERS_CAPABILITY, TASK_DEPENDENCIES_CAPABILITY
from .runtime.locks import schema_lock
from .runtime.paths import shared_paths
from .runtime.ready.group_members import read_group_ready_members_state
from .runtime.ready.group_members_rebuild import advance_group_ready_members_build, begin_group_ready_members_build
from .runtime.records import utc_now
from .runtime.store import atomic_replace, read_json
from .schema6_upgrade import (
    _blockers,
    _refresh_participants,
    _registration_owner,
    _runtime_binding,
    _validate_attestations,
    schema6_upgrade_status,
)


def migrate_group_ready_members(
    cfg: RootConfig,
    action: str,
    *,
    machine_runtime_root: str | Path | None,
    activation_id: str | None,
    machine_name: str | None,
) -> dict:
    paths = shared_paths(cfg.shared_root)
    journal = paths["schema"] / "group-ready-members-upgrade.json"
    schema_path = paths["schema"] / "version.json"

    def status():
        value = read_json(journal)["group_ready_members_upgrade"] if journal.exists() else {}
        if value and value["phase"] != "completed":
            return value
        if GROUP_READY_MEMBERS_CAPABILITY in read_json(schema_path)["schema"].get("required_capabilities", []):
            try:
                projection = read_group_ready_members_state(cfg)
            except (FileNotFoundError, KeyError, ValueError, TypeError):
                projection = {"state": "unavailable"}
            if projection["state"] == "active":
                return {
                    **value,
                    "phase": "completed",
                    "activation_id": value.get("activation_id"),
                    "projection": projection,
                }
        if value:
            return {
                **value,
                "phase": "building",
                "attestations": {},
                "restart_build": True,
                "reason": "completed activation no longer has an active member projection",
            }
        return {"phase": "legacy", "activation_id": None}

    if action == "status":
        return status()

    def blockers():
        issues = _blockers(cfg, machine_runtime_root=machine_runtime_root)
        caps = read_json(schema_path)["schema"].get("required_capabilities", [])
        if schema6_upgrade_status(cfg)["phase"] not in {"legacy", "completed"} or not {
            CPU_LANE_CAPABILITY,
            TASK_DEPENDENCIES_CAPABILITY,
        }.issubset(caps):
            issues.append("complete the schema6 CPU and dependencies activation first")
        for path in paths["machines"].glob("*/state/agent.json"):
            agent = read_json(path)["agent"]
            if agent.get("observed_state") in {"active", "idle"} and GROUP_READY_MEMBERS_CAPABILITY not in agent.get(
                "writer_capabilities", []
            ):
                issues.append(f"incompatible agent: {path.parents[1].name}")
        return issues

    if action == "check":
        return {**status(), "blockers": blockers()}
    with schema_lock(cfg.shared_root):
        value = status()
        if action == "start" and value["phase"] != "legacy":
            return value
        if action != "start" and (not activation_id or value["activation_id"] != activation_id):
            raise ValueError("activation ID does not match the Group member activation")
        if value["phase"] == "completed":
            return value
        issues = blockers()
        if issues:
            raise RuntimeError("Group member activation is blocked: " + ", ".join(issues))
        if action == "start":
            participants = sorted(p.name for p in paths["machines"].iterdir() if p.is_dir())
            value = {
                "activation_id": uuid.uuid4().hex,
                "phase": "building",
                "participants": participants,
                "capability": GROUP_READY_MEMBERS_CAPABILITY,
                "attestations": {},
                "created_at": utc_now(),
            }
        else:
            runtime, binding = _runtime_binding(cfg, machine_runtime_root)
            _refresh_participants(cfg, value)
            participants = value["participants"]
            if action == "attest":
                if binding.machine_name != machine_name or machine_name not in participants:
                    raise ValueError("attestation machine is not a declared local participant")
                value["attestations"][machine_name] = {
                    "machine_name": machine_name,
                    "binding_machine_name": machine_name,
                    "project_id": binding.project_id,
                    "shared_root": str(binding.shared_root),
                    "runtime_root": str(runtime.root),
                    "attested_at": utc_now(),
                    "registration_owner": _registration_owner(cfg, machine_name, binding.project_id),
                }
            elif action == "resume":
                missing = [m for m in participants if not value["attestations"].get(m, {}).get("project_id")]
                if missing:
                    raise RuntimeError("Group member activation is missing attestations: " + ", ".join(missing))
                _validate_attestations(cfg, value, runtime=runtime, binding=binding)
                schema = read_json(schema_path)
                required = schema["schema"]["required_capabilities"]
                if value.pop("restart_build", False) or GROUP_READY_MEMBERS_CAPABILITY not in required:
                    begin_group_ready_members_build(cfg, is_repair=True)
                if GROUP_READY_MEMBERS_CAPABILITY not in required:
                    required.append(GROUP_READY_MEMBERS_CAPABILITY)
                    required.sort()
                    atomic_replace(schema_path, schema)
                projection = advance_group_ready_members_build(cfg)
                value["projection"] = projection
                if projection["state"] == "active":
                    value.update(phase="completed", completed_at=utc_now())
                elif projection["state"] == "degraded":
                    value["phase"] = "blocked"
            else:
                raise ValueError(f"unknown activation action {action}")
        value["updated_at"] = utc_now()
        atomic_replace(journal, {"group_ready_members_upgrade": value})
        return value
