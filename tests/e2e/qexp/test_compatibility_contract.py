from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from qexp_e2e import (
    TASK_TERMINAL_TIMEOUT_SECONDS,
    ensure_site_packages_import,
    initialize_machine_project,
    is_machine_agent_running,
    jrun,
    machine_prefix,
    make_env,
    run,
    stop_agent,
    wait_for,
)


def _common(shared_root: Path, runtime_root: Path, machine_runtime_root: Path) -> list[str]:
    return [
        "qexp",
        "--project",
        str(shared_root),
        "--expect-machine",
        "gpu-1",
        "--runtime-root",
        str(runtime_root),
        "--machine-runtime-root",
        str(machine_runtime_root),
    ]


def _wait_for_terminal_task(common: list[str], task_id: str, env: dict[str, str]) -> dict[str, object]:
    def is_done() -> bool:
        task = jrun([*common, "task", "show", task_id], env=env)
        return task["task"]["state"]["projection"] in {"succeeded", "failed", "cancelled"}

    wait_for(
        is_done,
        timeout=TASK_TERMINAL_TIMEOUT_SECONDS,
        label="protected workflow task completion",
    )
    return jrun([*common, "task", "show", task_id], env=env)


def _assert_current_project_is_registered(common: list[str], shared_root: Path, env: dict[str, str]) -> None:
    projects = jrun([*machine_prefix(common), "project", "list"], env=env)["projects"]
    assert any(project["shared_root"] == str(shared_root) for project in projects)


# Protected compatibility test: New project workflow
def test_new_project_activation_uses_registered_binding_without_add_project(tmp_path: Path) -> None:
    base = tmp_path / "protected-new-project-activation"
    shared_root = base / ".qexp"
    runtime_root = base / "project-runtime"
    machine_runtime_root = base / "machine-runtime"
    env = make_env(base)
    common = _common(shared_root, runtime_root, machine_runtime_root)

    try:
        initialize_machine_project(common, env=env)
        _assert_current_project_is_registered(common, shared_root, env)
        started = run([*machine_prefix(common), "agent", "start", "--format=json"], env=env)
        status = json.loads(started.stdout)
        assert status["ready"] is True
        assert status["machine_runtime_root"] == str(machine_runtime_root)
        assert status["projects"]
        assert is_machine_agent_running(common, env=env)

        task_id = run(
            [*common, "submit", "--quiet", "--", "python", "-c", "print('protected start')"], env=env
        ).stdout.strip()
        task = _wait_for_terminal_task(common, task_id, env)

        assert "site-packages" in ensure_site_packages_import()
        assert task["task"]["state"]["projection"] == "succeeded"
    finally:
        stop_agent(common, env=env)


# Protected compatibility test: New project submission workflow
def test_new_project_submit_activates_agent_without_manual_registration(tmp_path: Path) -> None:
    base = tmp_path / "protected-new-project-submit"
    shared_root = base / ".qexp"
    runtime_root = base / "project-runtime"
    machine_runtime_root = base / "machine-runtime"
    env = make_env(base)
    common = _common(shared_root, runtime_root, machine_runtime_root)

    try:
        initialize_machine_project(common, env=env)
        _assert_current_project_is_registered(common, shared_root, env)
        assert not is_machine_agent_running(common, env=env)

        task_id = run(
            [*common, "submit", "--quiet", "--", "python", "-c", "print('protected submit')"], env=env
        ).stdout.strip()
        task = _wait_for_terminal_task(common, task_id, env)

        assert "site-packages" in ensure_site_packages_import()
        assert is_machine_agent_running(common, env=env)
        assert task["task"]["state"]["projection"] == "succeeded"
    finally:
        stop_agent(common, env=env)


# Protected compatibility test: Legacy migration workflow
def test_legacy_metadata_requires_migration_without_touching_unrelated_resources(
    tmp_path: Path,
) -> None:
    base = tmp_path / "protected-legacy-migration"
    shared_root = base / "legacy-project" / ".qexp"
    runtime_root = base / "legacy-runtime"
    bootstrap_runtime_root = base / "bootstrap-machine-runtime"
    machine_runtime_root = base / "machine-runtime"
    env = make_env(base)
    bridge_site = Path(os.environ["QQTOOLS_BRIDGE_SITE"])
    bridge_env = {**env, "PYTHONPATH": str(bridge_site)}
    bridge_cli = str(bridge_site / "bin/qexp")
    bootstrap_common = _common(shared_root, runtime_root, bootstrap_runtime_root)
    common = _common(shared_root, runtime_root, machine_runtime_root)
    record_path = shared_root / "machines" / "gpu-1" / "machine.json"
    legacy_reservation_path = runtime_root / "reservations" / "provisional" / "legacy-reservation.json"
    legacy_evidence_path = runtime_root / "processes" / "legacy-attempt.json"
    unrelated_reservation_path = machine_runtime_root / "reservations" / "active" / "unrelated.json"

    try:
        initialize_machine_project([bridge_cli, *bootstrap_common[1:]], env=bridge_env)
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record["machine"].pop("agent_runtime")
        record["machine"]["runtime_root"] = str(runtime_root)
        record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        original_legacy_record = record_path.read_bytes()
        legacy_reservation_path.parent.mkdir(parents=True, exist_ok=True)
        legacy_reservation_path.write_text(
            json.dumps(
                {
                    "reservation": {
                        "reservation_id": "legacy-reservation",
                        "gpu_ids": [0],
                        "state": "provisional",
                        "task_id": "legacy-task",
                    }
                }
            ),
            encoding="utf-8",
        )
        legacy_evidence_path.parent.mkdir(parents=True, exist_ok=True)
        legacy_evidence_path.write_text(json.dumps({"process": {"attempt_id": "legacy-attempt"}}), encoding="utf-8")

        other_root = base / "other-project" / ".qexp"
        other_runtime_root = base / "other-runtime"
        other_common = _common(other_root, other_runtime_root, machine_runtime_root)
        initialize_machine_project([bridge_cli, *other_common[1:]], env=bridge_env)
        unrelated_reservation_path.parent.mkdir(parents=True, exist_ok=True)
        unrelated_reservation_path.write_text(
            json.dumps(
                {
                    "reservation": {
                        "reservation_id": "unrelated-reservation",
                        "project_id": "unrelated-project",
                        "gpu_ids": [1],
                        "state": "active",
                        "task_id": "unrelated-task",
                    }
                }
            ),
            encoding="utf-8",
        )
        original_unrelated_reservation = unrelated_reservation_path.read_bytes()

        inventory = machine_runtime_root / "inventory.json"
        prior_inventory = inventory.read_bytes()
        rejected = run(
            [
                "qexp",
                "--machine-runtime-root",
                str(machine_runtime_root),
                "project",
                "register",
                str(shared_root.parent),
                "--machine",
                "gpu-2",
                "--format=json",
            ],
            env=env,
            check=False,
        )
        assert rejected.returncode == 2
        assert inventory.read_bytes() == prior_inventory
        rejected_payload = json.loads(rejected.stdout)
        [rejected_project] = rejected_payload["projects"]
        assert rejected_project["project_id"] == record["machine"]["project_id"]
        reason = rejected_project["reason"]
        assert "1.3.35" in reason
        assert "qexp admin migrate agent --project" in reason
        assert "--machine gpu-1" in reason
        assert record_path.read_bytes() == original_legacy_record
        assert not (shared_root / "machines" / "gpu-2" / "machine.json").exists()

        migrate_args = [
            bridge_cli,
            "admin",
            "migrate",
            "agent",
            "--project",
            str(shared_root),
            "--machine",
            "gpu-1",
            "--runtime-root",
            str(runtime_root),
            "--machine-runtime-root",
            str(machine_runtime_root),
        ]
        registration_path = record_path.with_name("registration.json")
        competing = run([*migrate_args, "--format=json"], env=bridge_env, check=False)
        assert competing.returncode != 0
        assert "active competing authority" in json.loads(competing.stdout)["error"]["message"]
        assert record_path.read_bytes() == original_legacy_record
        assert legacy_reservation_path.exists() and legacy_evidence_path.exists()
        assert unrelated_reservation_path.read_bytes() == original_unrelated_reservation

        registration = json.loads(registration_path.read_text(encoding="utf-8"))
        registration["registration"]["eligibility_expires_at"] = "2000-01-01T00:00:00Z"
        registration_path.write_text(json.dumps(registration), encoding="utf-8")
        migrated = jrun(migrate_args, env=bridge_env)
        assert migrated["action"] == "project_migrated"
        assert migrated["enabled"] is True
        assert record_path.read_bytes() != original_legacy_record
        migrated_record = json.loads(record_path.read_text(encoding="utf-8"))
        assert migrated_record["machine"]["agent_runtime"] == "machine"
        assert not legacy_reservation_path.exists()
        assert not legacy_evidence_path.exists()
        assert unrelated_reservation_path.read_bytes() == original_unrelated_reservation

        registry = json.loads((machine_runtime_root / "registry.json").read_text(encoding="utf-8"))
        bindings = registry["registry"]["bindings"]
        target = next(binding for binding in bindings if binding["shared_root"] == str(shared_root))
        assert target["enabled"] is True
        migrated_reservation = machine_runtime_root / "reservations" / "provisional" / "legacy-reservation.json"
        migrated_evidence = (
            machine_runtime_root / "projects" / target["project_id"] / "processes" / "legacy-attempt.json"
        )
        assert migrated_reservation.exists()
        assert migrated_evidence.exists()
        projects = jrun([*machine_prefix(common), "project", "list"], env=env)["projects"]
        assert any(project["shared_root"] == str(shared_root) for project in projects)
        assert "site-packages" in ensure_site_packages_import()
    finally:
        stop_agent(common, env=env)


def test_resume_recovery_started_on_bridge(tmp_path: Path) -> None:
    base = tmp_path / "recovery"
    env = make_env(base)
    bridge_site = Path(os.environ["QQTOOLS_BRIDGE_SITE"])
    bridge_env = {**env, "PYTHONPATH": str(bridge_site)}
    common = _common(base / ".qexp", base / "project-runtime", base / "machine-runtime")
    bridge = [str(bridge_site / "bin/qexp"), *common[1:]]
    initialize_machine_project(bridge, env=bridge_env)
    machine_args = ["--machine-runtime-root", str(base / "machine-runtime")]
    jrun([bridge[0], *machine_args, "agent", "start"], env=bridge_env)
    try:

        def bridge_ready():
            status = jrun([bridge[0], *machine_args, "agent", "status"], env=bridge_env)
            project = status["projects"][0]
            return project["group_authority"]["state"] == "active"

        wait_for(bridge_ready, timeout=120, label="released bridge Group authority activation")
    finally:
        jrun([bridge[0], *machine_args, "agent", "stop"], env=bridge_env)
    retire = """from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.runtime.project_activation_consumers import register_consumer, retire_consumer
import sys
runtime = MachineRuntime(sys.argv[1])
[binding] = runtime.load_registry()[1]
identity = dict(runtime_id=runtime.instance_id, project_id=binding.project_id,
                registration_generation=binding.registration_generation, process_fence="agent-one")
register_consumer(binding.shared_root, **identity)
retire_consumer(binding.shared_root, **identity)
"""
    run([sys.executable, "-c", retire, str(base / "machine-runtime")], env=bridge_env)
    old_path = [bridge[0], *machine_args, "project", "recover", str(base)]
    preview = jrun(old_path, env=bridge_env)
    operation = preview["operation_id"]
    selection = ["--operation-id", operation]
    jrun([*old_path, *selection, "--expected", preview["expected"], "--authorize-rebind"], env=bridge_env)
    current = ["qexp", *machine_args, "admin", "recover", str(base)]
    status = jrun([*current, *selection], env=env)
    assert status["operation_id"] == operation
    [binding] = jrun([*machine_prefix(common), "project", "list"], env=env)["projects"]
    assert not binding["enabled"]
    generation = binding["registration_generation"]
    confirm = [*current, *selection, "--confirm-generation", generation]
    blocked = run([*confirm, "--format=json"], env=env, check=False)
    assert blocked.returncode != 0
    result = json.loads(blocked.stdout)
    assert result["reason"] == "recovery_preconditions_changed"
    assert "offline Task ID migration" in result["detail"]
    assert result["enabled"] is False
    migrate = [sys.executable, "-m", "qqtools.plugins.qexp.task_id_migration", "--project", str(base), *machine_args]
    assert json.loads(run([*migrate, "--dry-run"], env=env).stdout)["state"] == "ready"
    assert (
        json.loads(run([*migrate, "--exclusive-storage", "--machines-drained"], env=env).stdout)["state"] == "completed"
    )
    confirmed = jrun(confirm, env=env)
    assert confirmed["operation_id"] == operation
    [enabled] = jrun([*machine_prefix(common), "project", "list"], env=env)["projects"]
    assert enabled["enabled"] and enabled["registration_generation"] == generation
