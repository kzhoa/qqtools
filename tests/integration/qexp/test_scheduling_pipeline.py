import signal
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.commands.group import create_group
from qqtools.plugins.qexp.commands.task import cancel, retry
from qqtools.plugins.qexp.executor import Executor, LaunchHandle, LaunchHandoff
from qqtools.plugins.qexp.infrastructure.process import ProcessIdentityRead, terminate_process_group
from qqtools.plugins.qexp.runtime import process_evidence
from qqtools.plugins.qexp.runtime.paths import attempt_path, shared_paths
from qqtools.plugins.qexp.runtime.process_evidence import ProcessEvidence, inspect_wrapper_identity
from qqtools.plugins.qexp.runtime.records import AttemptRecord
from qqtools.plugins.qexp.runtime.resources.reservations import reserved_gpu_ids
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.scheduling.offline_authority import expire_claim, reconcile_running_tasks
from tests.fixtures.qexp_legacy_ownership import persist_legacy_orphan
from tests.helpers.qexp.scheduling import (
    attached_project_io_executor,
    authorize_launch,
    claim_task,
    run_isolated_dispatch_until,
)

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


class RecordingExecutor(Executor):
    def __init__(self):
        super().__init__(tmux_available=lambda: False, spawn_runner=lambda *args, **kwargs: None)
        self.launched = []

    def initiate_authorized_attempt(self, cfg, *, claim_identity, launch_id, launch_handoff_timeout_seconds=None):
        task_id = claim_identity["task_id"]
        attempt_id = claim_identity["attempt_id"]
        self.launched.append((task_id, attempt_id))
        intent = cfg.runtime_root / "launch-intents" / f"{attempt_id}.json"
        intent.parent.mkdir(parents=True, exist_ok=True)
        intent.touch()
        process = SimpleNamespace(pid=4321, poll=lambda: None)
        handle = LaunchHandle("detached", process, runner_process=process)
        return handle, LaunchHandoff(attempt_id, intent, time.monotonic() + 60.0, handle)


def test_dispatch_claims_and_launches_with_reservation(tmp_path: Path):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=runtime.root)
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    task = submit(cfg, ["echo", "ok"])
    executor = RecordingExecutor()
    with attached_project_io_executor(runtime):
        run_isolated_dispatch_until(
            runtime,
            lambda results: any(item.get("launched") == [task.task_id] for item in results),
            available_gpus=[0],
            executor=executor,
        )
    assert executor.launched
    assert reserved_gpu_ids(cfg.runtime_root) == {0}


def test_worker_set_blocks_intruder_claim(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")
    task = submit(cfg, ["echo", "ok"], group="exp", sharing_mode="spillover")
    other = cfg.__class__(cfg.shared_root, cfg.project_root, "intruder", tmp_path / "intruder-rt")
    assert claim_task(other, task.task_id, [0]) is None


def test_cancelled_prelaunch_claim_is_not_launchable(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    cancelled = cancel(cfg, task.task_id)
    assert cancelled.state["projection"] == "cancelled"
    assert reserved_gpu_ids(cfg.runtime_root) == set()


def test_prelaunch_cancel_with_missing_attempt_still_clears_claim_and_reservation(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number).unlink()

    cancelled = cancel(cfg, task.task_id)

    assert cancelled.state == {"phase_changed_at": ANY, "projection": "cancelled", "reason": "cancelled_before_launch"}
    assert cancelled.claim_control["active_claim"] is None
    assert cancelled.attempt_control["current_attempt_id"] is None
    assert reserved_gpu_ids(cfg.runtime_root) == set()


def test_prelaunch_cancel_increments_revision_once_and_event_matches_final_task(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    revision_before_cancel = load_task(cfg, task.task_id).meta["revision"]
    events = []
    monkeypatch.setattr(
        "qqtools.plugins.qexp.scheduling.offline_authority.dispatch_task_lifecycle_hooks_noexcept",
        lambda _cfg, event: events.append(event),
    )

    cancelled = cancel(cfg, task.task_id)

    assert cancelled.meta["revision"] == revision_before_cancel + 1
    assert len(events) == 1
    assert events[0].task_revision == cancelled.meta["revision"]


def test_cancel_running_task_persists_termination_intent_by_default(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    cancelled = cancel(cfg, task.task_id)
    assert cancelled.state["projection"] == "running"
    assert cancelled.control["terminate_running"] is True


def test_blocked_orphan_retry_supersedes_orphan_and_records_audit_event(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    persist_legacy_orphan(cfg, task.task_id)

    queued = retry(cfg, task.task_id)

    current = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)))
    events = [read_json(path) for path in shared_paths(cfg.shared_root)["events"].glob("*/*.json")]
    audit_event = next(event for event in events if event["event_type"] == "orphan_superseded_by_retry")
    assert queued.state == {"phase_changed_at": ANY, "projection": "queued", "reason": "orphan_superseded_by_retry"}
    assert queued.claim_control["active_claim"] is None
    assert queued.claim_control["fencing_epoch"] == attempt.current_fencing_token + 1
    assert queued.attempt_control["current_attempt_id"] is None
    assert queued.attempt_control["current_attempt_number"] == attempt.attempt_number
    assert current.phase == "orphaned"
    assert audit_event["task_id"] == task.task_id
    assert audit_event["details"]["attempt_id"] == attempt.attempt_id
    assert audit_event["details"]["fencing_token"] == attempt.current_fencing_token
    assert audit_event["details"]["operator"] == cfg.machine_name
    assert isinstance(audit_event["details"]["timestamp"], str)


def test_agent_does_not_acknowledge_unconfirmed_termination(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    manifest_path = cfg.runtime_root / "processes" / f"{attempt.attempt_id}.json"
    atomic_replace(
        manifest_path,
        {
            "process": {
                "task_id": task.task_id,
                "attempt_id": attempt.attempt_id,
                "fencing_token": attempt.current_fencing_token,
                "process_group_id": 4321,
                "observed_state": "running",
                "supervisor": "agent",
            }
        },
    )
    cancel(cfg, task.task_id)
    monkeypatch.setattr(
        "qqtools.plugins.qexp.scheduling.offline_authority.inspect_group_identity",
        lambda *_args: ProcessEvidence(state="alive"),
    )
    monkeypatch.setattr("qqtools.plugins.qexp.scheduling.offline_authority._terminate_process_group", lambda pid: False)
    monkeypatch.setattr("qqtools.plugins.qexp.scheduling.offline_authority.renew_attempt_lease", lambda *args: True)
    reconcile_running_tasks(cfg)
    stored = load_task(cfg, task.task_id)
    assert stored.state["projection"] == "running"
    assert stored.control["termination_acknowledged_at"] is None


def test_agent_acknowledges_termination_only_after_process_disappears(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    manifest_path = cfg.runtime_root / "processes" / f"{attempt.attempt_id}.json"
    atomic_replace(
        manifest_path,
        {
            "process": {
                "task_id": task.task_id,
                "attempt_id": attempt.attempt_id,
                "fencing_token": attempt.current_fencing_token,
                "process_group_id": 4321,
                "observed_state": "running",
                "supervisor": "agent",
            }
        },
    )
    cancel(cfg, task.task_id)
    monkeypatch.setattr(
        "qqtools.plugins.qexp.scheduling.offline_authority.inspect_group_identity",
        lambda *_args: ProcessEvidence(state="alive"),
    )
    monkeypatch.setattr("qqtools.plugins.qexp.scheduling.offline_authority._terminate_process_group", lambda pid: True)
    reconcile_running_tasks(cfg)
    stored = load_task(cfg, task.task_id)
    assert stored.state["projection"] == "cancelled"
    assert stored.control["termination_result"] == "terminated"
    assert stored.control["termination_acknowledged_at"] is not None
    assert reserved_gpu_ids(cfg.runtime_root) == set()


def test_agent_finalizes_missing_recovered_process_and_releases_gpu(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    manifest_path = cfg.runtime_root / "processes" / f"{attempt.attempt_id}.json"
    atomic_replace(
        manifest_path,
        {
            "process": {
                "task_id": task.task_id,
                "attempt_id": attempt.attempt_id,
                "fencing_token": attempt.current_fencing_token,
                "process_group_id": 4321,
                "observed_state": "running",
                "supervisor": "agent",
            }
        },
    )
    monkeypatch.setattr(
        "qqtools.plugins.qexp.scheduling.offline_authority.inspect_group_identity",
        lambda *_args: ProcessEvidence(state="absent"),
    )
    reconcile_running_tasks(cfg)
    stored = load_task(cfg, task.task_id)
    assert stored.state == {"phase_changed_at": ANY, "projection": "failed", "reason": "process_exited_without_status"}
    assert reserved_gpu_ids(cfg.runtime_root) == set()


def test_agent_termination_escalates_when_sigterm_does_not_stop_process(monkeypatch):
    signals: list[int] = []
    monkeypatch.setattr("qqtools.plugins.qexp.infrastructure.process.is_process_group_alive", lambda pid: True)
    monkeypatch.setattr(
        "qqtools.plugins.qexp.infrastructure.process.os.killpg",
        lambda pid, sent_signal: signals.append(sent_signal),
    )
    assert terminate_process_group(4321, grace_seconds=0) is False
    assert signals == [signal.SIGTERM, signal.SIGKILL]


def test_reused_wrapper_pid_is_not_treated_as_runner(monkeypatch):
    monkeypatch.setattr(
        process_evidence,
        "read_process_identity",
        lambda _pid: ProcessIdentityRead(state="present", start_time_ticks=222),
    )
    monkeypatch.setattr(
        process_evidence,
        "read_process_presence",
        lambda *_args, **_kwargs: pytest.fail("reused wrapper identity must stop before presence probe"),
    )
    manifest = {"wrapper_pid": 4321, "wrapper_start_time_ticks": 111}
    evidence = inspect_wrapper_identity(manifest)
    assert evidence == ProcessEvidence(state="unknown", reason="identity_mismatch")


def test_reused_process_group_pid_is_not_renewed_or_signalled(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    attempt_data = read_json(path)
    attempt_data["attempt"]["process"].update({"process_group_id": 4321, "process_group_start_time_ticks": 111})
    atomic_replace(path, attempt_data)
    manifest_path = cfg.runtime_root / "processes" / f"{attempt.attempt_id}.json"
    atomic_replace(
        manifest_path,
        {
            "process": {
                "task_id": task.task_id,
                "attempt_id": attempt.attempt_id,
                "fencing_token": attempt.current_fencing_token,
                "process_group_id": 4321,
                "process_group_start_time_ticks": 111,
                "observed_state": "running",
                "supervisor": "agent",
            }
        },
    )
    monkeypatch.setattr(
        process_evidence,
        "read_process_identity",
        lambda _pid: ProcessIdentityRead(state="present", start_time_ticks=222),
    )
    monkeypatch.setattr(
        process_evidence,
        "read_process_presence",
        lambda *_args, **_kwargs: pytest.fail("reused process group must not be probed or signalled"),
    )
    monkeypatch.setattr(
        "qqtools.plugins.qexp.scheduling.offline_authority.renew_attempt_lease",
        lambda *args: pytest.fail("reused process group must not be renewed"),
    )
    reconcile_running_tasks(cfg)
    assert load_task(cfg, task.task_id).state["projection"] == "running"


def test_mismatched_manifest_attempt_never_uses_current_attempt_process_evidence(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    attempt_data = read_json(path)
    attempt_data["attempt"]["process"].update({"process_group_id": 4321, "process_group_start_time_ticks": 111})
    atomic_replace(path, attempt_data)
    atomic_replace(
        cfg.runtime_root / "processes" / "stale-attempt.json",
        {
            "process": {
                "task_id": task.task_id,
                "attempt_id": "stale-attempt",
                "fencing_token": attempt.current_fencing_token,
                "process_group_id": 4321,
                "process_group_start_time_ticks": 111,
                "observed_state": "running",
                "supervisor": "agent",
            }
        },
    )
    monkeypatch.setattr(
        "qqtools.plugins.qexp.scheduling.offline_authority.inspect_group_identity",
        lambda *_args: pytest.fail("mismatched Attempt identity must stop before process inspection"),
    )
    monkeypatch.setattr(
        "qqtools.plugins.qexp.scheduling.offline_authority._terminate_process_group",
        lambda _pid: pytest.fail("mismatched Attempt identity must never authorize a signal"),
    )

    reconcile_running_tasks(cfg)

    assert load_task(cfg, task.task_id).state["projection"] == "running"
    assert reserved_gpu_ids(cfg.runtime_root) == {0}
