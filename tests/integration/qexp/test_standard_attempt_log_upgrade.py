import hashlib
import json
import shlex

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.layout import shared_attempt_log_path, validate_root_contract
from qqtools.plugins.qexp.runtime.attempt_logs import log_admission_status, log_readiness
from qqtools.plugins.qexp.runtime.paths import attempt_path
from qqtools.plugins.qexp.runtime.records import AttemptRecord, utc_now
from qqtools.plugins.qexp.runtime.running_publication import publish_running_registration
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.scheduling.offline_authority import finalize_agent_supervised_attempt
from qqtools.plugins.qexp.scheduling.project_io_transitions import renew_project_io_attempt_lease
from tests.helpers.qexp.scheduling import authorize_launch, claim_task

pytestmark = pytest.mark.integration


def test_new_project_preserves_ready_generation_by_rejecting_private_log_writes(tmp_path):
    cfg = init_shared_root(tmp_path / ".qexp", "owner", runtime_root=tmp_path / "runtime")
    proof = log_readiness(cfg.shared_root)
    assert proof["state"] == "ready"
    task = submit(cfg, ["true"])
    attempt = claim_task(cfg, task.task_id, [0])
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    record = read_json(path)
    record["attempt"]["process"]["log_references"] = [str(tmp_path / "private.log")]
    before = path.read_bytes()
    with pytest.raises(ValueError, match="standard shared Project path"):
        atomic_replace(path, record)
    assert path.read_bytes() == before
    assert log_readiness(cfg.shared_root) == proof


@pytest.mark.parametrize(
    ("log_state", "has_reference"),
    [("intact", False), ("missing", False), ("missing", True), ("symlink", True)],
)
def test_terminal_update_preserves_outcome_and_detects_unverified_log(tmp_path, log_state, has_reference):
    cfg = init_shared_root(tmp_path / ".qexp", "owner", runtime_root=tmp_path / "runtime")
    task = submit(cfg, ["true"])
    queued = submit(cfg, ["true"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    attempt = AttemptRecord.from_dict(read_json(path))
    log = shared_attempt_log_path(cfg, task.task_id, attempt.attempt_id)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_bytes(b"execution output")
    attempt.phase = "running"
    attempt.timestamps["process_created_at"] = utc_now()
    if has_reference:
        attempt.process["log_references"] = [str(log.relative_to(cfg.shared_root / "logs"))]
    atomic_replace(path, attempt.to_dict())
    ready = log_readiness(cfg.shared_root)
    assert ready["state"] == "ready"

    other_log = tmp_path / "private.log"
    if log_state != "intact":
        log.unlink()
    if log_state == "symlink":
        other_log.write_bytes(b"other execution output")
        log.symlink_to(other_log)

    before = path.read_bytes()
    revision = load_task(cfg, task.task_id).meta["revision"]
    observed = renew_project_io_attempt_lease(
        cfg,
        task_id=task.task_id,
        attempt_id=attempt.attempt_id,
        attempt_number=attempt.attempt_number,
        fencing_token=attempt.current_fencing_token,
        reservation_id=attempt.reservation_id,
        process_identity=attempt.process,
        expected_task_revision=revision,
        expected_attempt_digest=hashlib.sha256(before).hexdigest(),
    )
    assert observed["outcome"] == "not_required", observed
    assert path.read_bytes() == before
    assert load_task(cfg, task.task_id).meta["revision"] == revision
    assert log_readiness(cfg.shared_root) == ready

    assert finalize_agent_supervised_attempt(
        cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, was_terminated=False
    )
    stored = read_json(path)["attempt"]
    assert stored["phase"] == "failed"
    assert stored["result"]["reason"] == "process_exited_without_status"
    assert stored["process"]["log_references"] == attempt.process["log_references"]
    assert load_task(cfg, task.task_id).state["projection"] == "failed"

    if log_state == "intact":
        assert log_readiness(cfg.shared_root) == ready
        assert claim_task(cfg, queued.task_id, [0]) is not None
    else:
        assert log_readiness(cfg.shared_root) == {"state": "pending", "reason": "current_attempt_log_unavailable"}
        assert claim_task(cfg, queued.task_id, [0]) is None
    if log_state == "symlink":
        assert other_log.read_bytes() == b"other execution output"


def test_current_log_incident_keeps_diagnostics_and_cancel_available_but_freezes_admission(tmp_path, capsys):
    cfg = init_shared_root(tmp_path / "project with spaces/.qexp", "owner", runtime_root=tmp_path / "project-runtime")
    runtime = MachineRuntime(tmp_path / "machine runtime")
    initialize_machine(runtime, "owner")
    binding, _ = runtime.ensure_binding(cfg.shared_root, cfg.machine_name)

    def publish_running_attempt(task_id, gpu):
        attempt = claim_task(cfg, task_id, [gpu], reservation_runtime_root=runtime.root, project_id=binding.project_id)
        assert attempt is not None
        assert authorize_launch(
            cfg, task_id, attempt.attempt_id, attempt.current_fencing_token, reservation_runtime_root=runtime.root
        )
        log = shared_attempt_log_path(cfg, task_id, attempt.attempt_id)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_bytes(b"execution output")
        manifest = runtime.project_paths(binding.project_id)["processes"] / f"{attempt.attempt_id}.json"
        assert publish_running_registration(
            cfg,
            {
                "task_id": task_id,
                "attempt_id": attempt.attempt_id,
                "fencing_token": attempt.current_fencing_token,
                "reservation_id": attempt.reservation_id,
                "process_created_at": utc_now(),
            },
            manifest,
        )
        return attempt, log

    first = submit(cfg, ["true"])
    running = submit(cfg, ["true"])
    queued = submit(cfg, ["true"])
    attempt, lost_log = publish_running_attempt(first.task_id, 0)
    publish_running_attempt(running.task_id, 1)
    path = attempt_path(cfg.shared_root, first.task_id, attempt.attempt_number)
    assert log_readiness(cfg.shared_root)["state"] == "ready"
    lost_log.unlink()
    assert finalize_agent_supervised_attempt(
        cfg,
        first.task_id,
        attempt.attempt_id,
        attempt.current_fencing_token,
        was_terminated=False,
        reservation_runtime_root=runtime.root,
    )
    assert log_readiness(cfg.shared_root)["reason"] == "current_attempt_log_unavailable"

    common = [
        "--project",
        str(cfg.project_root),
        "--runtime-root",
        str(cfg.runtime_root),
        "--machine-runtime-root",
        str(runtime.root),
    ]
    assert main([*common, "run", "--no-activate", "--format=json", "--", "true"]) != 0
    rejected = json.loads(capsys.readouterr().out)
    assert rejected["task_ids"] == []
    message = rejected["error"]["message"]
    assert "current Attempt log is unavailable" in message
    follow_up = shlex.split(message.split("Run ", 1)[1].split(" to identify", 1)[0])
    assert follow_up[:3] == ["qexp", "admin", "check"]
    assert main([*follow_up[1:], "--format=json"]) == 0
    check = json.loads(capsys.readouterr().out)
    assert any(
        issue["code"] == "attempt_log_reference_blocked" and issue["path"] == str(path) for issue in check["issues"]
    )

    assert main([*common, "show", queued.task_id, "--format=json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["task"]["task_id"] == queued.task_id
    assert shown["task"]["state"]["projection"].startswith("queued")

    assert claim_task(cfg, queued.task_id, [0], reservation_runtime_root=runtime.root) is None
    assert load_task(cfg, queued.task_id).claim_control["active_claim"] is None

    assert main([*common, "cancel", "--yes", running.task_id, "--format=json"]) == 0
    cancelled = json.loads(capsys.readouterr().out)
    assert cancelled["accepted"] == [{"task_id": running.task_id, "reason": "cancellation_requested"}]
    assert load_task(cfg, running.task_id).control["terminate_running"] is True


def test_malformed_previous_verified_generation_does_not_restore_log_readiness(tmp_path):
    cfg = init_shared_root(tmp_path / ".qexp", "owner", runtime_root=tmp_path / "runtime")
    generation_path = cfg.shared_root / "schema" / "attempt-log-generation.json"
    readiness_path = cfg.shared_root / "schema" / "attempt-log-readiness.json"
    generation = read_json(generation_path)
    generation["attempt_log_generation"]["previously_verified_generation"] = "malformed"
    readiness = read_json(readiness_path)
    readiness["attempt_logs"]["generation"] = "malformed"
    atomic_replace(generation_path, generation)
    atomic_replace(readiness_path, readiness)

    assert log_admission_status(cfg.shared_root)["state"] == "unverified"
    with pytest.raises(RuntimeError, match="Project Attempt log readiness is unverified"):
        validate_root_contract(cfg)
