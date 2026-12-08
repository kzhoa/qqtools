"""Maintenance commands available in the schema 6 bridge build."""

from __future__ import annotations

import json
import math
import shlex
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from .agent.context import MachineRuntime
from .agent.drain_inspection import inspect_local_drain
from .authority import AuthoritySupervisor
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
from .runtime.attempt_logs import log_readiness
from .runtime.locks import schema_lock, schema_writer_lock
from .runtime.responsibility import responsibility_root
from .runtime.responsibility_cleanup import complete_cleanup
from .runtime.responsibility_store import BUCKETS, Ledger
from .runtime.store import atomic_replace, read_json


def local_state(runtime, binding):
    return inspect_local_drain(runtime, binding.project_id, binding.shared_root, binding)


def binding_label(observation):
    state = observation["state"]
    return "disabled" if state == "drained" else state


def _binding(runtime, path):
    root = Path(path).expanduser().absolute()
    if root.name != ".qexp":
        root = root / ".qexp"
    matches = [item for item in runtime.load_registry_uncached()[1] if item.shared_root == root]
    if len(matches) != 1:
        raise ValueError(f"Expected one existing local binding for {root}")
    return matches[0]


def cleanup_pass(runtime, binding, *, before_mutation=None):
    """Service one reverse ledger slice per bucket under the exact binding fence."""
    local_root = runtime.project_paths(binding.project_id)["root"]
    ledger_root = responsibility_root(local_root)
    progress = {"examined": 0, "retired": 0, "remaining": "unexamined"}
    if not ledger_root.exists():
        return progress
    observed = Ledger(ledger_root, is_observation=True)
    if not observed.has_members(read_only=True):
        return progress
    cfg = replace(binding.root_config(), runtime_root=local_root)
    with runtime.binding_commit_guard(binding, blocking=False) as acquired:
        if not acquired:
            return progress
        if binding not in runtime.load_registry_uncached()[1] or binding.enabled:
            raise ValueError("Project binding changed during drain")
        with schema_writer_lock(cfg), runtime._registration_guard(cfg):
            if before_mutation is not None:
                before_mutation()
            identity = read_json(cfg.shared_root / "project/identity.json")["project"]
            if identity.get("project_id") != binding.project_id or identity.get("shared_root") != str(
                binding.shared_root
            ):
                raise ValueError("Project identity changed")
            ownership = runtime.registration_status(binding)
            if ownership["state"] not in {"eligible", "expired"}:
                raise ValueError(
                    f"Registration ownership is {ownership['state']}; inspect the current owner before recovery"
                )
            if not ownership["write_eligible"]:
                raise ValueError(
                    "Current registration cannot publish. Check same-owner registration with "
                    + shlex.join(
                        [
                            "qexp",
                            "--machine-runtime-root",
                            str(runtime.root),
                            "project",
                            "register",
                            str(binding.shared_root),
                            "--machine",
                            binding.machine_name,
                        ]
                    )
                )
            ledger = Ledger(ledger_root)
            cursor_path = local_root / "bridge-drain-cursor.json"
            try:
                saved = read_json(cursor_path)
            except FileNotFoundError:
                saved = {}
            positions = saved.get("positions", {}) if saved.get("instance") == ledger.instance else {}
            supervisor = AuthoritySupervisor(cfg, reservation_runtime_root=runtime.root)
            try:
                for bucket in range(BUCKETS):
                    try:
                        entries, cursor = ledger.service_page(bucket, positions.get(str(bucket)), limit=1)
                        positions[str(bucket)] = cursor
                        for entry in entries:
                            progress["examined"] += 1
                            request = supervisor.drain_cleanup_request(entry)
                            if request and complete_cleanup(ledger, local_root, request):
                                progress["retired"] += 1
                    except RECORD_ERRORS as exc:
                        progress.setdefault("error", f"Ledger bucket {bucket}: {exc}")
            finally:
                supervisor.close()
            atomic_replace(cursor_path, {"instance": ledger.instance, "positions": positions})
    return progress


def drain(runtime, path, wait, timeout):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("--timeout must be positive and finite")
    binding = _binding(runtime, path)
    deadline = time.monotonic() + timeout
    progress = {"examined": 0, "retired": 0}
    while True:
        observation = local_state(runtime, binding)
        state = observation["state"]
        result = {"action": "project_drain", **observation, "cleanup": progress}
        if state == "enabled":
            result["reason"] = "Close admission first: " + shlex.join(
                ["qexp", "project", "disable", str(binding.shared_root)]
            )
            return result, 1
        if state != "draining":
            progress["remaining"] = "none" if state == "drained" else "unexamined"
            return result, 0 if state == "drained" else 1
        try:
            # Each shared-I/O pass is disposable. The CLI can time out while storage is stalled.
            command = [
                sys.executable,
                "-m",
                __package__ + ".bridge_maintenance",
                str(runtime.root),
                str(binding.shared_root),
                binding.registration_generation,
            ]
            worker = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                stdout, stderr = worker.communicate(timeout=max(0.01, deadline - time.monotonic()))
            except BaseException:
                worker.kill()
                worker.stdout.close()
                worker.stderr.close()
                raise
            if worker.returncode:
                raise ValueError(stderr.strip() or "Cleanup worker failed")
            counts = json.loads(stdout)
            if counts.get("error"):
                raise ValueError(counts["error"])
            for key in ("examined", "retired"):
                progress[key] += counts[key]
        except subprocess.TimeoutExpired:
            result["reason"] = "Timed out waiting for cleanup"
            progress["remaining"] = "unexamined"
            return result, 2
        except RECORD_ERRORS as exc:
            result["reason"] = str(exc)
            progress["remaining"] = "blocked"
            return result, 1
        binding = _binding(runtime, path)
        observation = local_state(runtime, binding)
        progress["remaining"] = (
            "known"
            if observation["state"] == "draining"
            else "none"
            if observation["state"] == "drained"
            else "unexamined"
        )
        result.update(observation)
        if observation["state"] == "drained":
            return result, 0
        if observation["state"] != "draining":
            return result, 1
        if not wait or time.monotonic() >= deadline:
            result["reason"] = "Drain pending; keep the bridge agent supervising owned work"
            return result, 2
        time.sleep(min(0.25, max(0, deadline - time.monotonic())))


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
                list(_terminal_maintenance(cfg))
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
    try:
        machine = MachineRuntime(Path(sys.argv[1]))
        selected = _binding(machine, sys.argv[2])
        if selected.enabled or selected.registration_generation != sys.argv[3]:
            raise ValueError("Drain worker binding changed")
        print(json.dumps(cleanup_pass(machine, selected)))
    except RECORD_ERRORS as error:
        sys.exit(str(error))
