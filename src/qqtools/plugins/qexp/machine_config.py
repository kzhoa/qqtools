"""Machine metadata lifecycle, including compatibility normalization."""

from __future__ import annotations

import shlex
from pathlib import Path

from .config_types import MachinePolicy, RootConfig
from .layout import (
    ensure_machine_layout,
    initialize_shared_root,
    load_machine_record,
    project_id,
    read_schema_version,
    save_machine_record,
)
from .policy import normalize_agent_mode, resolve_machine_policy
from .runtime.locks import machine_lock
from .runtime.records import SCHEMA_VERSION
from .runtime.store import read_json

MACHINE_AGENT_RUNTIME = "machine"


def require_current_machine_metadata(shared_root: Path) -> None:
    """Direct operators to the bridge for the specific machine that requires migration."""
    machines_root = shared_root / "machines"
    for record_path in machines_root.glob("*/machine.json"):
        record = read_json(record_path)
        if record.get("machine", {}).get("agent_runtime") != MACHINE_AGENT_RUNTIME:
            command = shlex.join(
                [
                    "qexp",
                    "admin",
                    "migrate",
                    "agent",
                    "--project",
                    str(shared_root),
                    "--machine",
                    record_path.parent.name,
                ]
            )
            raise ValueError(
                "legacy project metadata requires migration. Select the released qqtools 1.3.35 bridge "
                f"and run '{command}'. Upgrade to 1.4.0 after verifying the migration."
            )


def save_machine_config(cfg: RootConfig, *, agent_mode: str | None) -> None:
    """Normalize and persist the current machine's metadata record."""
    with machine_lock(cfg.shared_root, cfg.machine_name):
        current = load_machine_record(cfg) or {}
        current["machine"] = {
            "machine_name": cfg.machine_name,
            "project_id": project_id(cfg.shared_root),
            "shared_root": str(cfg.shared_root),
            "runtime_root": str(cfg.runtime_root),
            "agent_mode": normalize_agent_mode(agent_mode),
            "agent_runtime": MACHINE_AGENT_RUNTIME,
        }
        save_machine_record(cfg, current)


def load_machine_policy(cfg: RootConfig) -> MachinePolicy:
    """Read machine metadata and map legacy modes to the active policy."""
    record = load_machine_record(cfg)
    raw_mode = record.get("machine", {}).get("agent_mode") if record else None
    return resolve_machine_policy(raw_mode)


def is_legacy_agent_project(cfg: RootConfig) -> bool:
    """Return whether this machine record predates the global-agent runtime."""
    record = load_machine_record(cfg) or {}
    return record.get("machine", {}).get("agent_runtime") != MACHINE_AGENT_RUNTIME


def init_shared_root(
    shared_root: Path, machine_name: str, *, agent_mode: str = "on_demand", runtime_root: Path | None = None
) -> RootConfig:
    shared_root = Path(shared_root).expanduser().resolve()
    runtime_root = runtime_root or (Path.home() / ".qqtools" / "qexp-runtime" / project_id(shared_root) / machine_name)
    cfg = RootConfig(shared_root, shared_root.parent, machine_name, runtime_root)
    if read_schema_version(cfg) == SCHEMA_VERSION:
        require_current_machine_metadata(cfg.shared_root)
    initialize_shared_root(cfg)
    ensure_machine_layout(cfg)
    save_machine_config(cfg, agent_mode=agent_mode)
    return cfg
