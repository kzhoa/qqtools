"""Integration tests for Wave 2 Card B2: Claim, PrelaunchRequeue & AttemptTerminal."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.fence import ExecutorEpochFenced, read_epoch
from qqtools.plugins.qexp.agent.project_io.protocol import ProjectIOEpoch
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.infrastructure.clock import ClockObservation
from qqtools.plugins.qexp.layout import load_machine_registration, save_machine_registration
from qqtools.plugins.qexp.prelaunch_recovery import reconcile_prelaunch
from qqtools.plugins.qexp.runtime import lease, store
from qqtools.plugins.qexp.runtime.authority_lock import authority_locks
from qqtools.plugins.qexp.runtime.execution_transitions import execute_attempt_terminal_transition
from qqtools.plugins.qexp.runtime.mutation_contracts import MutationFenceCapability, TruthOutcome
from qqtools.plugins.qexp.runtime.paths import (
    attempt_path,
    local_paths,
    machine_project_paths,
    machine_registration_path,
    shared_paths,
)
from qqtools.plugins.qexp.runtime.ready_v3 import (
    MAX_SUBSETS_PER_OWNER,
    ReadyIndex,
    bucket_address_for_task,
    list_dirty_markers,
    read_ready_v3_state,
)
from qqtools.plugins.qexp.runtime.records import AttemptRecord, TaskRecord, TaskSpec, utc_now
from qqtools.plugins.qexp.runtime.resources.reservations import ReservationIdentity, reserve
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.terminal_commit import TerminalTransition, commit_terminal_transition_locked
from qqtools.plugins.qexp.scheduling.project_io_transitions import (
    authorize_project_io_launch,
    claim_project_io_candidate,
)
from tests.integration.qexp.kernel_test_support import FileEventBarrier, run_with_crash_injection

_PROJECT_SRC = str(Path(__file__).resolve().parents[3] / "src")
_TESTS_ROOT = str(Path(__file__).resolve().parents[3])


def _setup_project_and_machine(tmp_path: Path, *, machine_name: str = "m0") -> tuple[RootConfig, MachineRuntime, str]:
    proj = tmp_path.resolve() / "proj"
    shared = proj / ".qexp"
    runtime_root = tmp_path.resolve() / "runtime"
    runtime = MachineRuntime(runtime_root)
    initialize_machine(runtime, machine_name)
    init_shared_root(shared, machine_name, runtime_root=runtime.root)
    binding = runtime.add_binding(shared, machine_name)
    project_id = binding.project_id
    proj_paths = runtime.project_paths(project_id)
    cfg = RootConfig.from_canonical_paths(
        shared,
        proj,
        machine_name,
        proj_paths["root"],
    )

    observation = ClockObservation(
        observation_id=uuid.uuid4().hex,
        provider="chrony",
        observed_at=utc_now(),
        monotonic_observed_at=time.monotonic(),
        boot_id=lease._boot_id(),
        lower_error_seconds=-0.01,
        upper_error_seconds=0.01,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.001,
    )
    store.atomic_replace(
        local_paths(proj_paths["root"])["clock_health"],
        {
            "clock_capability": {
                "status": "healthy",
                "reason": "healthy",
                "providers": ["chrony"],
                "checked_at": utc_now(),
                "observation": observation.to_dict(),
            }
        },
    )
    return cfg, runtime, project_id


def _build_claim_inputs(
    cfg: RootConfig,
    runtime: MachineRuntime,
    project_id: str,
    task: TaskRecord,
    *,
    gpu_ids: list[int],
    worker_tag: str = "a",
) -> tuple[dict[str, Any], dict[str, Any]]:
    reg = load_machine_registration(cfg)["registration"]
    reg_gen = reg["generation"]
    attempt_number = int(task.attempt_control["next_attempt_number"])
    attempt_id = f"{task.task_id}-attempt-{attempt_number}"
    fencing_token = int(task.claim_control["fencing_epoch"]) + 1
    res = reserve(
        runtime.project_paths(project_id)["root"],
        task.task_id,
        gpu_ids,
        project_id=project_id,
        shared_root=str(cfg.shared_root),
        machine_name=cfg.machine_name,
        attempt_id=attempt_id,
        fencing_token=fencing_token,
        executor_epoch=worker_tag * 32,
        executor_request_id=uuid.uuid4().hex,
        registration_generation=reg_gen,
    )["reservation"]
    candidate = {
        "kind": "ready_v3_bucket_entry",
        "scheduling_model": "ranked_queue_v1",
        "task_id": task.task_id,
        "group_name": task.group_name,
        "lane": "gpu",
        "requested_gpus": task.spec.requested_gpus,
        "requested_cpus": 0,
        "admission_role": "primary",
        "task_revision": task.meta["revision"],
        "ready_generation": task.ready_generation,
        "queue_rank": task.queue_rank,
        "bucket_key": bucket_address_for_task(task).bucket_key,
        "attempt_number": attempt_number,
        "attempt_id": attempt_id,
        "fencing_token": fencing_token,
    }
    offer = {
        "reservation_id": res["reservation_id"],
        "project_id": project_id,
        "shared_root": str(cfg.shared_root),
        "machine_name": cfg.machine_name,
        "registration_generation": reg_gen,
        "task_id": task.task_id,
        "lane": "gpu",
        "attempt_id": attempt_id,
        "attempt_number": attempt_number,
        "fencing_token": fencing_token,
        "group_name": None,
        "admitted_as_borrow": False,
        "group_dispatch_epoch": None,
        "group_worker_set_epoch": None,
        "worker_state_epoch": None,
        "worker_scheduling_role": None,
        "gpu_limit_gpus": None,
        "gpu_ids": list(res["gpu_ids"]),
        "cpu_slots": 0,
    }
    return candidate, offer


def test_two_participants_claim_race_only_one_wins(tmp_path: Path) -> None:
    cfg, runtime, project_id = _setup_project_and_machine(tmp_path)
    task = submit(cfg, ["echo", "race"], requested_gpus=1)
    stored = load_task(cfg, task.task_id)
    initial_ready_gen = stored.ready_generation
    bucket_key = bucket_address_for_task(stored).bucket_key

    cand_a, offer_a = _build_claim_inputs(cfg, runtime, project_id, stored, gpu_ids=[0], worker_tag="a")
    cand_b, offer_b = _build_claim_inputs(cfg, runtime, project_id, stored, gpu_ids=[1], worker_tag="b")

    reg_gen = load_machine_registration(cfg)["registration"]["generation"]
    barrier_dir = tmp_path / "barriers"
    ready_a = barrier_dir / "ready_a.json"
    ready_b = barrier_dir / "ready_b.json"
    go_file = barrier_dir / "go.json"
    out_a = barrier_dir / "out_a.json"
    out_b = barrier_dir / "out_b.json"

    worker_code = """
import json, os, sys
from pathlib import Path
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.scheduling.project_io_transitions import claim_project_io_candidate
from tests.integration.qexp.kernel_test_support import FileEventBarrier

payload = json.loads(os.environ["RACE_PAYLOAD"])
cfg = RootConfig(
    project_root=Path(payload["project_root"]),
    shared_root=Path(payload["shared_root"]),
    runtime_root=Path(payload["runtime_root"]),
    machine_name=payload["machine_name"],
)
FileEventBarrier(Path(payload["ready_path"])).signal({"pid": os.getpid()})
FileEventBarrier(Path(payload["go_path"])).wait(timeout=15.0)
result = claim_project_io_candidate(
    cfg,
    payload["candidate"],
    payload["offer"],
    project_id=payload["project_id"],
    registration_generation=payload["reg_gen"],
    admission_role="primary",
    source_revisions={},
    mutation_fence=lambda: None,
)
Path(payload["out_path"]).write_text(json.dumps(result), encoding="utf-8")
"""

    def spawn_worker(cand: dict[str, Any], offer: dict[str, Any], ready_p: Path, out_p: Path) -> subprocess.Popen[str]:
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{_PROJECT_SRC}{os.pathsep}{_TESTS_ROOT}"
        env["RACE_PAYLOAD"] = json.dumps(
            {
                "project_root": str(cfg.project_root),
                "shared_root": str(cfg.shared_root),
                "runtime_root": str(cfg.runtime_root),
                "machine_name": cfg.machine_name,
                "project_id": project_id,
                "reg_gen": reg_gen,
                "candidate": cand,
                "offer": offer,
                "ready_path": str(ready_p),
                "go_path": str(go_file),
                "out_path": str(out_p),
            }
        )
        return subprocess.Popen(
            [sys.executable, "-c", worker_code],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    proc_a = spawn_worker(cand_a, offer_a, ready_a, out_a)
    proc_b = spawn_worker(cand_b, offer_b, ready_b, out_b)
    try:
        FileEventBarrier(ready_a).wait(timeout=15.0)
        FileEventBarrier(ready_b).wait(timeout=15.0)
        FileEventBarrier(go_file).signal({"go": True})
        stdout_a, stderr_a = proc_a.communicate(timeout=20.0)
        stdout_b, stderr_b = proc_b.communicate(timeout=20.0)
        assert proc_a.returncode == 0, f"worker A failed: {stdout_a}\n{stderr_a}"
        assert proc_b.returncode == 0, f"worker B failed: {stdout_b}\n{stderr_b}"
    finally:
        for p in (proc_a, proc_b):
            if p.poll() is None:
                p.kill()

    res_a = json.loads(out_a.read_text(encoding="utf-8"))
    res_b = json.loads(out_b.read_text(encoding="utf-8"))
    outcomes = sorted([res_a["outcome"], res_b["outcome"]])
    assert outcomes == ["claimed", "no_claim"], (res_a, res_b)

    after = load_task(cfg, task.task_id)
    assert after.state["projection"] == "running"
    assert after.ready_generation == initial_ready_gen
    assert after.attempt_control["next_attempt_number"] == 2
    assert after.attempt_control["current_attempt_number"] == 1
    assert attempt_path(cfg.shared_root, task.task_id, 1).exists()
    assert not attempt_path(cfg.shared_root, task.task_id, 2).exists()
    assert list_dirty_markers(cfg) == []
    from qqtools.plugins.qexp.runtime.ready_v3.facade import _verify_task_absent_from_bucket

    assert _verify_task_absent_from_bucket(cfg, bucket_key, task.task_id)


def test_claim_task_written_without_attempt_crash_retains_marker_and_blocks_launch(tmp_path: Path) -> None:
    cfg, runtime, project_id = _setup_project_and_machine(tmp_path)
    task = submit(cfg, ["echo", "crash-claim"], requested_gpus=1)
    stored = load_task(cfg, task.task_id)
    cand, offer = _build_claim_inputs(cfg, runtime, project_id, stored, gpu_ids=[0], worker_tag="c")
    reg_gen = load_machine_registration(cfg)["registration"]["generation"]

    crash_code = """
import json, os
from pathlib import Path
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime import execution_transitions
from qqtools.plugins.qexp.scheduling.project_io_transitions import claim_project_io_candidate
from tests.integration.qexp.kernel_test_support import maybe_crash_at

payload = json.loads(os.environ["CRASH_PAYLOAD"])
cfg = RootConfig(
    project_root=Path(payload["project_root"]),
    shared_root=Path(payload["shared_root"]),
    runtime_root=Path(payload["runtime_root"]),
    machine_name=payload["machine_name"],
)
orig_replace = execution_transitions.atomic_replace

def crash_before_attempt(target, data, **kwargs):
    if "attempts" in str(target):
        maybe_crash_at("claim_before_attempt_write", mode="exit", exit_code=86)
    return orig_replace(target, data, **kwargs)

execution_transitions.atomic_replace = crash_before_attempt
claim_project_io_candidate(
    cfg,
    payload["candidate"],
    payload["offer"],
    project_id=payload["project_id"],
    registration_generation=payload["reg_gen"],
    admission_role="primary",
    source_revisions={},
    mutation_fence=lambda: None,
)
"""
    hit_marker = tmp_path / "hit_claim_crash.json"
    env = {
        "PYTHONPATH": f"{_PROJECT_SRC}{os.pathsep}{_TESTS_ROOT}",
        "CRASH_PAYLOAD": json.dumps(
            {
                "project_root": str(cfg.project_root),
                "shared_root": str(cfg.shared_root),
                "runtime_root": str(cfg.runtime_root),
                "machine_name": cfg.machine_name,
                "project_id": project_id,
                "reg_gen": reg_gen,
                "candidate": cand,
                "offer": offer,
            }
        ),
    }
    crash_res = run_with_crash_injection(
        [sys.executable, "-c", crash_code],
        target_point="claim_before_attempt_write",
        hit_marker_path=hit_marker,
        env=env,
    )
    assert crash_res.returncode == 86

    after = load_task(cfg, task.task_id)
    assert after.state["projection"] == "running"
    assert after.claim_control["active_claim"]["attempt_id"] == cand["attempt_id"]
    assert after.attempt_control["next_attempt_number"] == 2
    assert not attempt_path(cfg.shared_root, task.task_id, 1).exists()
    assert len(list_dirty_markers(cfg)) == 1
    res_file = local_paths(runtime.project_paths(project_id)["root"])["provisional"] / f"{offer['reservation_id']}.json"
    assert res_file.exists()

    launch_out = authorize_project_io_launch(
        cfg,
        {
            "task_id": task.task_id,
            "attempt_id": cand["attempt_id"],
            "attempt_number": cand["attempt_number"],
            "fencing_token": cand["fencing_token"],
            "reservation_id": offer["reservation_id"],
        },
        launch_handoff_timeout_seconds=10,
        mutation_fence=lambda: None,
    )
    assert launch_out["outcome"] == "denied"


def test_lost_result_claim_restart_replays_without_duplicate_attempt(tmp_path: Path) -> None:
    cfg, runtime, project_id = _setup_project_and_machine(tmp_path)
    task = submit(cfg, ["echo", "lost-result"], requested_gpus=1)
    stored = load_task(cfg, task.task_id)
    initial_ready_gen = stored.ready_generation
    cand, offer = _build_claim_inputs(cfg, runtime, project_id, stored, gpu_ids=[0], worker_tag="d")
    reg_gen = load_machine_registration(cfg)["registration"]["generation"]

    first = claim_project_io_candidate(
        cfg,
        cand,
        offer,
        project_id=project_id,
        registration_generation=reg_gen,
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    )
    assert first["outcome"] == "claimed"

    replayed = claim_project_io_candidate(
        cfg,
        cand,
        offer,
        project_id=project_id,
        registration_generation=reg_gen,
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
        checked_under_lock=False,
    )
    assert replayed["outcome"] == "claimed"
    assert replayed["attempt_id"] == cand["attempt_id"]
    assert replayed["attempt_number"] == 1

    after = load_task(cfg, task.task_id)
    assert after.ready_generation == initial_ready_gen
    assert after.attempt_control["next_attempt_number"] == 2
    assert attempt_path(cfg.shared_root, task.task_id, 1).exists()
    assert not attempt_path(cfg.shared_root, task.task_id, 2).exists()


def test_attempt_terminal_epoch_rotation_after_attempt_write_stops_stale_worker(tmp_path: Path) -> None:
    cfg, runtime, project_id = _setup_project_and_machine(tmp_path)
    task = submit(cfg, ["echo", "terminal-fence"], requested_gpus=1)
    stored = load_task(cfg, task.task_id)
    cand, offer = _build_claim_inputs(cfg, runtime, project_id, stored, gpu_ids=[0], worker_tag="e")
    reg_gen = load_machine_registration(cfg)["registration"]["generation"]

    claimed = claim_project_io_candidate(
        cfg,
        cand,
        offer,
        project_id=project_id,
        registration_generation=reg_gen,
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    )
    assert claimed["outcome"] == "claimed"

    proj_paths = runtime.paths
    epoch_path = proj_paths["project_io_epoch"]
    epoch_1 = ProjectIOEpoch(
        protocol_version=1,
        runtime_id=runtime.instance_id,
        executor_epoch="a" * 32,
        active=True,
        completion_sequence=0,
        created_at=utc_now(),
    )
    store.atomic_replace(epoch_path, epoch_1.to_dict())

    class _DiskEpochFence(MutationFenceCapability):
        def __init__(self, expected_epoch: str) -> None:
            self.expected_epoch = expected_epoch
            self.checks = 0

        def before_write(self) -> None:
            self.checks += 1
            current = read_epoch(proj_paths)
            if current.executor_epoch != self.expected_epoch:
                raise ExecutorEpochFenced(f"Epoch rotated from {self.expected_epoch!r} to {current.executor_epoch!r}")

    attempt_file = attempt_path(cfg.shared_root, task.task_id, 1)
    original_atomic_replace = store.atomic_replace

    def rotate_epoch_after_attempt_write(target: Path, data: Any, **kwargs: Any) -> Any:
        res = original_atomic_replace(target, data, **kwargs)
        if target == attempt_file:
            epoch_2 = ProjectIOEpoch(
                protocol_version=1,
                runtime_id=runtime.instance_id,
                executor_epoch="b" * 32,
                active=True,
                completion_sequence=1,
                created_at=utc_now(),
            )
            original_atomic_replace(epoch_path, epoch_2.to_dict())
        return res

    running_task = load_task(cfg, task.task_id)
    before_task = TaskRecord.from_dict(running_task.to_dict())
    after_task = TaskRecord.from_dict(running_task.to_dict())
    attempt = AttemptRecord.from_dict(store.read_json(attempt_file))
    attempt.phase = "succeeded"
    attempt.result.update({"exit_code": 0, "reason": "completed"})
    attempt.timestamps["finished_at"] = utc_now()

    active_claim = dict(running_task.claim_control["active_claim"])
    after_task.claim_control["active_claim"] = None
    after_task.attempt_control["current_attempt_id"] = None
    after_task.state.update({"projection": "succeeded", "reason": "completed"})
    after_task.meta["revision"] += 1
    after_task.meta["updated_at"] = utc_now()

    stale_fence = _DiskEpochFence("a" * 32)
    with authority_locks(cfg, running_task):
        tx = execute_attempt_terminal_transition(
            cfg,
            before_task=before_task,
            after_task=after_task,
            attempt=attempt,
            attempt_file=attempt_file,
            write_attempt=True,
            archive_claim_payload=active_claim,
            archive_reason="completed",
            fence=stale_fence,
            attempt_writer=rotate_epoch_after_attempt_write,
        )

    assert tx.truth_outcome is TruthOutcome.OUTCOME_UNKNOWN
    assert isinstance(tx.error, ExecutorEpochFenced)

    # Verify on disk: Attempt was written, but claim_archive and Task were NOT written.
    persisted_attempt = AttemptRecord.from_dict(store.read_json(attempt_file))
    assert persisted_attempt.phase == "succeeded"
    archive_file = shared_paths(cfg.shared_root)["claim_archive"] / task.task_id / "1.json"
    pending_archive = shared_paths(cfg.shared_root)["claim_pending"] / task.task_id / "1.json"
    assert not archive_file.exists()
    assert not pending_archive.exists()
    persisted_task = load_task(cfg, task.task_id)
    assert persisted_task.state["projection"] == "running"
    assert persisted_task.claim_control["active_claim"] is not None

    # Authorized fresh worker with epoch-2 replays and completes archive + Task projection.
    fresh_fence = _DiskEpochFence("b" * 32)
    transition = TerminalTransition(
        task_id=task.task_id,
        attempt_id=cand["attempt_id"],
        attempt_number=1,
        fencing_token=1,
        phase="succeeded",
        reason="completed",
        exit_code=0,
        allowed_task_phases=frozenset({"running"}),
        allowed_attempt_phases=frozenset({"claimed", "starting", "running"}),
        claim_mode="active",
    )
    with authority_locks(cfg, persisted_task):
        replay_res = commit_terminal_transition_locked(
            cfg,
            load_task(cfg, task.task_id),
            transition,
            mutation_fence=fresh_fence.before_write,
        )
    assert replay_res.outcome == "committed"
    assert archive_file.exists()
    final_task = load_task(cfg, task.task_id)
    assert final_task.state["projection"] == "succeeded"
    assert final_task.claim_control["active_claim"] is None


def test_prelaunch_requeue_releases_expired_claim_at_64_subset_cap_entering_degraded(tmp_path: Path) -> None:
    cfg, runtime, project_id = _setup_project_and_machine(tmp_path)
    from itertools import combinations

    extra_machines = [f"extra{i}" for i in range(1, 8)]
    for em in extra_machines:
        init_shared_root(cfg.shared_root, em, runtime_root=runtime.root)

    subsets: list[list[str]] = []
    for r in range(1, len(extra_machines) + 1):
        for comb in combinations(extra_machines, r):
            subsets.append(["m0", *comb])
            if len(subsets) >= MAX_SUBSETS_PER_OWNER + 1:
                break
        if len(subsets) >= MAX_SUBSETS_PER_OWNER + 1:
            break

    # Claim a 65th distinct subset Task first, then fill 64/64 other subsets in ready_v3.
    task65 = submit(
        cfg,
        ["echo", "sub-65"],
        requested_gpus=1,
        placement={"mode": "machines", "machines": subsets[MAX_SUBSETS_PER_OWNER]},
    )
    stored65 = load_task(cfg, task65.task_id)
    cand, offer = _build_claim_inputs(cfg, runtime, project_id, stored65, gpu_ids=[0], worker_tag="f")
    reg_gen = load_machine_registration(cfg)["registration"]["generation"]
    claimed = claim_project_io_candidate(
        cfg,
        cand,
        offer,
        project_id=project_id,
        registration_generation=reg_gen,
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    )
    assert claimed["outcome"] == "claimed"

    # Populate 64 distinct machine subsets under standalone owner so MAX_SUBSETS_PER_OWNER is full.
    for idx, subset in enumerate(subsets[:MAX_SUBSETS_PER_OWNER], start=1):
        submit(
            cfg,
            ["echo", f"sub-{idx}"],
            requested_gpus=1,
            placement={"mode": "machines", "machines": subset},
        )

    # Backdate the claim & attempt lease so prelaunch_recovery considers it expired past clock safety window.
    expired_at = (datetime.now(timezone.utc) - timedelta(seconds=300)).isoformat().replace("+00:00", "Z")
    task_now = load_task(cfg, task65.task_id)
    task_now.claim_control["active_claim"]["lease_expires_at"] = expired_at
    save_task(cfg, task_now)

    att_file = attempt_path(cfg.shared_root, task65.task_id, 1)
    att = AttemptRecord.from_dict(store.read_json(att_file))
    att.lease["expires_at"] = expired_at
    store.atomic_replace(att_file, att.to_dict())

    res_record = store.read_json(
        local_paths(runtime.project_paths(project_id)["root"])["provisional"] / f"{offer['reservation_id']}.json"
    )["reservation"]
    identity = ReservationIdentity.from_record(res_record)
    # Move reservation to active under runtime.root as reconcile_prelaunch expects.
    store.atomic_replace(
        local_paths(runtime.root)["active"] / f"{offer['reservation_id']}.json",
        {"reservation": {**res_record, "state": "active"}},
    )
    (local_paths(runtime.project_paths(project_id)["root"])["provisional"] / f"{offer['reservation_id']}.json").unlink()

    outcome = reconcile_prelaunch(
        cfg,
        identity,
        runtime_root=runtime.root,
        runtime_id=runtime.instance_id,
        apply=True,
    )
    assert outcome["project_outcome"] == "requeued", outcome
    requeued = load_task(cfg, task65.task_id)
    assert requeued.state["projection"] == "queued"
    assert requeued.claim_control["active_claim"] is None
    assert requeued.ready_generation == stored65.ready_generation + 1

    rv3_state = read_ready_v3_state(cfg)
    assert rv3_state is not None
    assert rv3_state["state"] == "degraded", rv3_state
    findings = ReadyIndex(cfg).inspect_health()
    codes = {f.code for f in findings}
    assert "ready_v3_unavailable" in codes or "ready_v3_subset_cap_exceeded" in codes
