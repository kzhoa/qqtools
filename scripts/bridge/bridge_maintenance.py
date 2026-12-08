"""Maintenance commands available in the schema 6 bridge build."""

from __future__ import annotations

import shlex
import sys
from pathlib import Path

from .config_types import RootConfig
from .migration_inspection import RECORD_ERRORS, MigrationInspection
from .offline_inventory import (
    SUPPORTED_REQUIRED_CAPABILITIES,
    _inventory,
    _require_drained_group_mutations,
    _require_no_registration_reservations,
    _terminal_maintenance,
    inspect_bridge_journals,
    inspect_claims_and_progress,
)
from .offline_records import _check_storage_tree
from .project_drain import _binding as _binding
from .project_drain import binding_label as binding_label
from .project_drain import cleanup_pass as cleanup_pass
from .project_drain import drain as drain
from .project_drain import local_state as local_state
from .project_drain import main
from .runtime.attempt_logs import log_readiness
from .runtime.locks import schema_lock
from .runtime.store import read_json


def preflight(runtime, path):
    report = MigrationInspection(progress=lambda line: print(line, file=sys.stderr, flush=True))
    with report.observing():
        return _inspect_preflight(runtime, path, report)


def _inspect_preflight(runtime, path, report):
    root = Path(path).expanduser().absolute()
    if root.name != ".qexp":
        root /= ".qexp"
    result = {
        "action": "migrate_preflight",
        "shared_root": str(root),
        "runtime_root": str(runtime.root),
        "next_action": "Inspect every remote machine and enforce exclusive storage before target conversion.",
    }
    try:
        if root.resolve() != root:
            raise ValueError(f"Unsafe Project root {root}")
        lock = root / "locks/schema.lock"
        if lock.resolve() != lock or not lock.is_file():
            raise ValueError(f"Missing or unsafe schema lock {lock}")
        with schema_lock(root, blocking=False) as acquired:
            if not acquired:
                raise ValueError(f"Schema lock busy during migrate-preflight: {lock}")
            for file in ("project/identity.json", "schema/version.json"):
                if (root / file).resolve() != root / file:
                    raise ValueError(f"Unsafe Project path {root / file}")
            identity = read_json(root / "project/identity.json")["project"]
            schema = read_json(root / "schema/version.json")["schema"]
            if (
                identity["shared_root"] != str(root)
                or not identity["project_id"]
                or schema["version"] != 6
                or "task_id_v140_migrating" in schema["required_capabilities"]
            ):
                raise ValueError("Expected an unfenced schema 6 Project with matching identity")
            report.check("admission")
            report.start("bridge inventory")
            with report.inspect("storage"):
                _check_storage_tree(root)
            report.require_passed()
            with report.inspect("migration_directory"):
                work = root / "upgrades/task-id-v140"
                if work.exists():
                    raise ValueError(f"Unexpected prior migration directory: {work}")
            with report.inspect("local_drain"):
                binding = _binding(runtime, root)
                if binding.project_id != identity["project_id"]:
                    raise ValueError("Local binding belongs to another Project")
                local = local_state(runtime, binding)
                result["machine"] = binding.machine_name
                report.check("local_drain")["details"]["observation"] = local
                if local["state"] != "drained":
                    raise ValueError(
                        "Disable and drain the local binding: " + shlex.join(["qexp", "project", "drain", str(root)])
                    )
            cfg = RootConfig(root, root.parent, "bridge-preflight", root.parent)
            inspect_bridge_journals(cfg, report)
            with report.inspect("bridge_layout"):
                missing = SUPPORTED_REQUIRED_CAPABILITIES.difference(schema["required_capabilities"]) - {
                    "idle-job-activation-writers-v1",
                    "task-observation-v1",
                    "group-service-v1",
                }
                if missing or set(schema.get("writer_capabilities", ())) != {"ready-v1", "ready-v2"}:
                    raise ValueError(f"Finish the bridge upgrade and ready writer floor: missing={sorted(missing)}")
            with report.inspect("registrations"):
                _require_no_registration_reservations(cfg)
                for directory in (root / "machines").iterdir():
                    path = directory / "registration.json"
                    if path.exists():
                        with report.inspect("registrations", path):
                            record = read_json(path)["registration"]
                            if record.get(
                                "registration_protocol"
                            ) != "qexp-registration-replacement-v1+standard-logs" or (
                                record["state"] == "eligible"
                                and record.get("recovery_protocol") != "qexp-local-responsibility-v1"
                            ):
                                raise ValueError(f"Registration unprepared: {path}")
            with report.inspect("maintenance"):
                list(_terminal_maintenance(cfg, report=report))
            with report.inspect("group_mutations"):
                _require_drained_group_mutations(root)
            with report.inspect("attempt_logs"):
                readiness = log_readiness(root)
                if readiness["state"] != "ready":
                    raise ValueError(f"Attempt logs: {readiness}")
            _inventory(cfg, validate_submission_observation=True, report=report)
            inspect_claims_and_progress(root, report)
    except RECORD_ERRORS as exc:
        if report.failure is None:
            report.blocked("storage" if "admission" in report.checks else "admission", exc)
    result.update(
        state="blocked" if report.failure else "ready",
        blocker=str(report.failure) if report.failure else None,
        checks=report.results(str(report.failure or "Target converter validates remaining cutover prerequisites")),
    )
    return result, int(report.failure is not None)


if __name__ == "__main__":
    sys.exit(main())
