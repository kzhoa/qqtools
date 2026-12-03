"""Read-only drain proofs for retained evidence from released per-Project runners."""

import os
from pathlib import Path

from .runtime.records import validate_identifier
from .runtime.store import read_json


def is_drained_runner_manifest(cfg, path: Path, machine_name: str) -> bool:
    """Recognize an exited historical runner only with matching terminal shared truth and local absence."""
    from .runtime.process_evidence import inspect_group_identity, inspect_wrapper_identity
    from .runtime.terminal_evidence import canonical_attempt_number

    try:
        if path.is_symlink() or not path.is_file() or path.suffix != ".json":
            return False
        process = read_json(path)["process"]
        task_id = validate_identifier(process["task_id"], "task_id")
        attempt_id = validate_identifier(process["attempt_id"], "attempt_id")
        if task_id in {".", ".."} or path.stem != attempt_id or process.get("observed_state") != "exited":
            return False
        machine = read_json(cfg.shared_root / "machines" / machine_name / "machine.json")["machine"]
        if machine.get("hostname", os.uname().nodename) != os.uname().nodename:
            return False
        number = canonical_attempt_number(task_id, attempt_id)
        if not number:
            return False
        attempt = read_json(cfg.shared_root / "attempts" / task_id / f"{number}.json")["attempt"]
        task = read_json(cfg.shared_root / "tasks" / f"{task_id}.json")["task"]
        if (task["claim_control"].get("active_claim") or {}).get("attempt_id") == attempt_id:
            return False
        if (
            task["attempt_control"].get("current_attempt_id") == attempt_id
            and task["state"]["projection"] != attempt["phase"]
        ):
            return False
        code = process.get("observed_exit_code") if process.get("supervisor") == "agent" else process.get("exit_code")
        return (
            type(code) is int
            and attempt["attempt_id"] == attempt_id
            and attempt["attempt_number"] == number
            and attempt["phase"] in {"succeeded", "failed", "cancelled"}
            and attempt["machine_name"] == machine_name
            and attempt["task_id"] == task_id
            and process["fencing_token"] == attempt["current_fencing_token"]
            and code == attempt["result"]["exit_code"]
            and process["wrapper_pid"] == attempt["process"]["wrapper_pid"]
            and process["wrapper_start_time_ticks"] == attempt["process"]["wrapper_start_time_ticks"]
            and inspect_group_identity(attempt["process"], process).state == "absent"
            and inspect_wrapper_identity(process).state == "absent"
        )
    except (OSError, ValueError, TypeError, KeyError):
        return False


def is_drained_runner_inbox(cfg, paths, name: str, path: Path, machine_name: str) -> bool:
    """Match retained inbox entries to the exact exited wrapper, child and shared Attempt."""
    manifest = paths["processes"] / path.name
    if path.is_symlink() or not is_drained_runner_manifest(cfg, manifest, machine_name):
        return False
    try:
        process = read_json(manifest)["process"]
        key = {"registrations": "process_registration", "launch_intents": "launch_intent"}[name]
        inbox = read_json(path)[key]
        fields = ["task_id", "attempt_id", "fencing_token", "wrapper_pid", "wrapper_start_time_ticks"]
        if name == "registrations":
            fields.extend(["machine_name", "process_group_id", "process_group_start_time_ticks"])
        else:
            from .runtime.terminal_evidence import canonical_attempt_number

            task = process["task_id"]
            number = canonical_attempt_number(task, process["attempt_id"])
            attempt = read_json(cfg.shared_root / "attempts" / task / f"{number}.json")["attempt"]
            if not inbox.get("launch_id") or inbox["launch_id"] != attempt["authorization"]["launch_id"]:
                return False
        return inbox.get("protocol_version") == 1 and all(inbox[field] == process[field] for field in fields)
    except (OSError, ValueError, KeyError, TypeError):
        return False
