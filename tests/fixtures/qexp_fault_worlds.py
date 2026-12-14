"""On-disk and subprocess fixtures for Porcelain lifecycle journeys."""

import os
import shlex
import sys
from pathlib import Path

from qqtools.plugins.qexp.agent.idle_job_config import set_idle_job_config
from qqtools.plugins.qexp.agent.setup import initialize_project
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json


def shared_project_with_alias(tmp_path):
    project = tmp_path / "shared" / "training project"
    initialize_project(project)
    alias = tmp_path / "workspace link"
    alias.symlink_to(project, target_is_directory=True)
    return project, alias


def expire_registration(project, name):
    path = project / ".qexp" / "machines" / name / "registration.json"
    doc = read_json(path)
    doc["registration"]["eligibility_expires_at"] = "2000-01-01T00:00:00Z"
    atomic_replace(path, doc)


def configure_idle_marker(runtime, tmp_path, monkeypatch):
    # Exercise the real agent and Idle Job using the GPU inventory provider boundary.
    devices = tmp_path / "device-tools"
    devices.mkdir()
    smi = devices / "nvidia-smi"
    smi.write_text("#!/bin/sh\nprintf '0\\n1\\n'\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(devices) + os.pathsep + os.environ["PATH"])
    marker = tmp_path / "idle.marker"
    script = f"from pathlib import Path; import time; Path({str(marker)!r}).touch(); time.sleep(90)"
    set_idle_job_config(runtime, enabled=True, command=shlex.join([sys.executable, "-c", script]), idle_delay_seconds=0)
    return marker


def make_schema6_project(tmp_path: Path, monkeypatch, *, before_downgrade=None):
    import hashlib
    import json

    from qqtools.plugins.qexp import init_shared_root, submit
    from qqtools.plugins.qexp.runtime import submission_plan
    from qqtools.plugins.qexp.runtime.group_discovery import locator
    from qqtools.plugins.qexp.runtime.group_namespace import authority_path
    from qqtools.plugins.qexp.runtime.paths import shared_paths
    from qqtools.plugins.qexp.runtime.project_format import SUPPORTED_REQUIRED_CAPABILITIES
    from qqtools.plugins.qexp.runtime.submission import submit_specs

    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    with monkeypatch.context() as patch:
        patch.setattr(submission_plan, "new_task_id", lambda: "legacy-task-0")
        submit_specs(cfg, [{"command": ["true"]}], idempotency_key="k0")
    submit(cfg, ["true"])
    if before_downgrade is not None:
        before_downgrade(cfg)
    root = cfg.shared_root
    pin = authority_path(root)
    identity = read_json(pin)["group_directory"]
    atomic_replace(
        root / "schema/group-authority.json",
        {
            "group_authority": {
                "version": 1,
                "source": "groups",
                "destination": "groups-v2",
                "phase": "completed",
                "project_id": identity["project_id"],
                "shared_root": str(root),
                "source_identity": identity,
            }
        },
    )
    layout = locator.read_group_service_layout_marker(root)
    atomic_replace(
        root / "schema/group-service.json",
        {
            "version": 1,
            "revision": 1,
            "protocol": "group-service-v1",
            "identity": layout["identity"],
            "state": "active",
            "writer_floor": "1.3.22",
            "activation_epoch": "1" * 32,
            "layout": {"revision": 1, "manifest_digest": layout["manifest_digest"]},
            "bootstrap": {
                "generation": "2" * 32,
                "phase": "complete",
                "stable_pass": 1,
                "post_fence": True,
                "completed_at": layout["created_at"],
                "cursors": {
                    key: {"directory_revision": None, "cookie": 0, "complete": True}
                    for key in (
                        "groups",
                        "submissions",
                        "submission_control",
                        "group_control",
                        "cleanup",
                        "discovery_debt",
                    )
                },
            },
            "diagnostic": None,
            "updated_at": layout["created_at"],
        },
    )
    atomic_replace(root / "schema/group-working-set-v1.json", {"version": 1, "root": str(root), "state": "active"})
    atomic_replace(root / "indexes/group-working-set/initialized-v1.json", {"version": 1})
    atomic_replace(root / "schema/attempt-log-enrollment.json", {"project_id": identity["project_id"]})
    pin.unlink()
    path = cfg.shared_root / "schema/version.json"
    schema = read_json(path)
    caps = sorted(SUPPORTED_REQUIRED_CAPABILITIES)
    schema["schema"].update(
        version=6,
        minimum_reader_version=6,
        required_capabilities=caps,
        writer_capabilities=["ready-v1", "ready-v2"],
    )
    atomic_replace(path, schema)
    base = dict(
        schema["schema"],
        writer_capabilities=["ready-v1"],
        required_capabilities=["cpu-lane-v1", "group-ready-members-v1", "task-dependencies-v1"],
    )
    digest = hashlib.sha256(json.dumps({"schema": base}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    atomic_replace(
        shared_paths(cfg.shared_root)["upgrade"] / "protocol-manifest.json",
        {
            "upgrade_protocol_manifest": {
                "version": 1,
                "capability": "upgrade-journal-v1",
                "source_protocol": "schema-6",
                "protocol": "metadata:upgrade-journal-v1",
                "target_protocol": "metadata:upgrade-journal-v1",
                "schema_digest": digest,
            }
        },
    )
    return cfg


def retain_terminal_attempt(runtime, binding, monkeypatch):
    import multiprocessing

    from qqtools.plugins.qexp import submit
    from qqtools.plugins.qexp.agent.helpers import _binding_config
    from qqtools.plugins.qexp.authority import AuthoritySupervisor
    from qqtools.plugins.qexp.runtime.paths import attempt_path, local_paths
    from qqtools.plugins.qexp.runtime.records import AttemptRecord
    from qqtools.plugins.qexp.runtime.responsibility import publish_launch
    from tests.helpers.qexp.scheduling import authorize_launch, claim_task

    cfg = _binding_config(runtime, binding)
    task = submit(cfg, ["true"], name="completed job")
    claimed = claim_task(cfg, task.task_id, [0], reservation_runtime_root=runtime.root, project_id=binding.project_id)
    assert claimed is not None
    assert authorize_launch(
        cfg, task.task_id, claimed.attempt_id, claimed.current_fencing_token, reservation_runtime_root=runtime.root
    )
    path = attempt_path(cfg.shared_root, task.task_id, 1)
    attempt = AttemptRecord.from_dict(read_json(path))
    assert publish_launch(cfg, task.task_id, attempt)
    log = cfg.shared_root / "logs" / task.task_id / f"{attempt.attempt_id}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.touch()

    runner = multiprocessing.get_context("spawn").Process(target=_publish_and_exit, args=(cfg, attempt, task))
    runner.start()
    runner.join(timeout=20)
    if runner.is_alive():
        runner.kill()
        runner.join()
    assert runner.exitcode == 0
    supervisor = AuthoritySupervisor(cfg, reservation_runtime_root=runtime.root, work_limit=1)
    try:
        supervisor._materialize_registrations()
        with monkeypatch.context() as patch:
            # Interrupt accounting at the boundary after the durable terminal transition.
            patch.setattr("qqtools.plugins.qexp.authority.release", lambda *args: None)
            patch.setattr(supervisor, "_remove_terminal_attempt_evidence", lambda *args: False)
            supervisor._finalize(
                task.task_id, attempt.attempt_id, attempt.current_fencing_token, 0, was_terminated=False
            )
    finally:
        supervisor.close()
    assert read_json(path)["attempt"]["phase"] == "succeeded"
    return attempt


def _publish_and_exit(cfg, attempt, task):
    from types import SimpleNamespace

    from qqtools.plugins.qexp.runner import _publish_exit_observation, _publish_registration

    os.setsid()
    _publish_registration(cfg, attempt, task, SimpleNamespace(pid=os.getpid()))
    _publish_exit_observation(cfg, attempt.attempt_id, 0, task_id=task.task_id)
