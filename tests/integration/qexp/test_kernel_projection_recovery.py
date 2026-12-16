"""Integration tests for Wave 1 Card A2: 63->64 subset race & crash/fence recovery."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import ensure_shared_layout
from qqtools.plugins.qexp.runtime.admission_contexts import LockedMutationContext, WriteHandle
from qqtools.plugins.qexp.runtime.attempt_logs import initialize_empty_log_inventory
from qqtools.plugins.qexp.runtime.dependency_projection import initialize_empty_projection
from qqtools.plugins.qexp.runtime.group_discovery.activation import initialize_empty_group_service
from qqtools.plugins.qexp.runtime.group_namespace import initialize_group_authority
from qqtools.plugins.qexp.runtime.group_working_set import initialize_index
from qqtools.plugins.qexp.runtime.mutation_contracts import TaskTransitionKind
from qqtools.plugins.qexp.runtime.mutation_coordinator import MutationCoordinator, TruthWriteStep
from qqtools.plugins.qexp.runtime.paths import shared_paths, task_path
from qqtools.plugins.qexp.runtime.project_format import (
    PROJECT_FORMAT_VERSION,
    RANKED_QUEUE_CAPABILITY,
    schema_version_path,
)
from qqtools.plugins.qexp.runtime.rank_authority import initialize_rank_authority
from qqtools.plugins.qexp.runtime.ready_v3 import (
    MAX_SUBSETS_PER_OWNER,
    ensure_ready_v3_initialized,
    list_dirty_markers,
    read_owner_subsets,
    read_ready_v3_state,
    recover_dirty_markers,
    verify_ranked_bucket_membership,
)
from qqtools.plugins.qexp.runtime.ready_v3.layout import bucket_address_for_task
from qqtools.plugins.qexp.runtime.ready_v3.store import _read_all_bucket_entries, read_owner_manifest
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec, utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace
from tests.integration.qexp.kernel_test_support import FileEventBarrier, run_with_crash_injection

_PROJECT_SRC = str(Path(__file__).resolve().parents[3] / "src")
_TESTS_ROOT = str(Path(__file__).resolve().parents[3])


def _init_project(tmp_path: Path, *, project_id: str = "aabbccddeeff0022") -> RootConfig:
    proj = tmp_path.resolve() / "proj"
    shared = proj / ".qexp"
    runtime = tmp_path.resolve() / "runtime"
    cfg = RootConfig(project_root=proj, shared_root=shared, runtime_root=runtime, machine_name="m0")
    ensure_shared_layout(cfg)
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": ["task-events-v2", RANKED_QUEUE_CAPABILITY],
            }
        },
    )
    atomic_replace(
        shared_paths(shared)["project"] / "identity.json",
        {"project": {"project_id": project_id, "shared_root": str(shared)}},
    )
    initialize_empty_log_inventory(shared, project_id)
    initialize_empty_projection(cfg)
    initialize_group_authority(shared, project_id)
    initialize_empty_group_service(cfg)
    initialize_index(shared)
    initialize_rank_authority(cfg)
    ensure_ready_v3_initialized(cfg)
    return cfg


def _make_task(
    task_id: str,
    *,
    rank: int,
    machines: list[str],
    ready_generation: int = 1,
    state: str = "queued",
) -> TaskRecord:
    spec = TaskSpec(command=["echo", task_id], working_directory="/tmp", requested_gpus=1, lane="gpu")
    task = TaskRecord.new_ranked(
        task_id=task_id,
        machine="m0",
        spec=spec,
        queue_rank=rank,
        placement_mode="machines",
        placement_machines=list(machines),
    )
    task.ready_generation = ready_generation
    task.state["projection"] = state
    return task


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    parts = [_PROJECT_SRC, _TESTS_ROOT]
    if existing:
        parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _fresh_double_recovery_in_subprocess(cfg: RootConfig) -> tuple[int, int]:
    script = """
import json, sys
from pathlib import Path
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.ready_v3 import recover_dirty_markers

proj = Path(sys.argv[1])
cfg = RootConfig(
    project_root=proj,
    shared_root=proj / ".qexp",
    runtime_root=Path(sys.argv[2]),
    machine_name="m0",
)
r1 = recover_dirty_markers(cfg)
r2 = recover_dirty_markers(cfg)
print(json.dumps({"r1": r1, "r2": r2}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(cfg.project_root), str(cfg.runtime_root)],
        env=_subprocess_env(),
        text=True,
        capture_output=True,
        timeout=30.0,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    return int(payload["r1"]), int(payload["r2"])


def _count_task_occurrences_in_bucket(cfg: RootConfig, task: TaskRecord) -> int:
    addr = bucket_address_for_task(task)
    manifest = read_owner_manifest(cfg.shared_root, addr.owner_key, require_present=True)
    bmeta = manifest["buckets"].get(addr.bucket_name)
    if bmeta is None:
        return 0
    entries = _read_all_bucket_entries(
        cfg.shared_root,
        addr.owner_key,
        addr.bucket_name,
        int(bmeta["page_count"]),
        expected_revision=int(bmeta["revision"]),
        page_bounds=bmeta.get("page_bounds"),
    )
    return sum(1 for entry in entries if entry.task_id == task.task_id)


# ---------------------------------------------------------------------------
# 1. Real two-process 63 -> 64 subset contention race
# ---------------------------------------------------------------------------


def test_two_real_processes_race_from_63_to_64_subsets(tmp_path: Path) -> None:
    cfg = _init_project(tmp_path)
    coord = MutationCoordinator(cfg)
    handle = WriteHandle(config=cfg)
    locked_ctx = LockedMutationContext(config=cfg, lock_scope=("standalone",))

    # Seed 63 distinct subsets for owner 'standalone'.
    for i in range(MAX_SUBSETS_PER_OWNER - 1):
        tid = f"seed-{i:02d}"
        task = _make_task(tid, rank=i + 1, machines=["m0", f"w{i:03d}"])
        res = coord.execute_transition(
            handle,
            locked_ctx,
            TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
            current_tasks=[task],
            op_id=f"op-seed-{i:02d}",
            write_steps=[
                TruthWriteStep(
                    "save_task",
                    lambda t=task: atomic_replace(task_path(cfg.shared_root, t.task_id), t.to_dict()),
                )
            ],
        )
        assert res.marker_cleared is True

    assert len(read_owner_subsets(cfg.shared_root, "standalone")["entries"]) == 63

    worker_script = """
import json, sys
from pathlib import Path
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.admission_contexts import LockedMutationContext, WriteHandle
from qqtools.plugins.qexp.runtime.mutation_contracts import TaskTransitionKind
from qqtools.plugins.qexp.runtime.mutation_coordinator import MutationCoordinator, TruthWriteStep
from qqtools.plugins.qexp.runtime.paths import task_path
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec
from qqtools.plugins.qexp.runtime.store import atomic_replace
from tests.integration.qexp.kernel_test_support import FileEventBarrier

proj = Path(sys.argv[1])
runtime_dir = Path(sys.argv[2])
task_id = sys.argv[3]
rank = int(sys.argv[4])
peer_machine = sys.argv[5]
ready_barrier = FileEventBarrier(Path(sys.argv[6]))
go_barrier = FileEventBarrier(Path(sys.argv[7]))

cfg = RootConfig(project_root=proj, shared_root=proj / ".qexp", runtime_root=runtime_dir, machine_name="m0")
spec = TaskSpec(command=["echo", task_id], working_directory="/tmp", requested_gpus=1, lane="gpu")
task = TaskRecord.new_ranked(
    task_id=task_id,
    machine="m0",
    spec=spec,
    queue_rank=rank,
    placement_mode="machines",
    placement_machines=["m0", peer_machine],
)
task.ready_generation = 1
task.state["projection"] = "queued"
coord = MutationCoordinator(cfg)
handle = WriteHandle(config=cfg)
ctx = LockedMutationContext(config=cfg, lock_scope=(f"task:{task_id}",))

ready_barrier.signal({"task_id": task_id})
go_barrier.wait(timeout=15.0)

res = coord.execute_transition(
    handle,
    ctx,
    TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
    current_tasks=[task],
    op_id=f"op-{task_id}",
    write_steps=[TruthWriteStep("save_task", lambda: atomic_replace(task_path(cfg.shared_root, task_id), task.to_dict()))],
)
print(json.dumps({"task_id": task_id, "cleared": res.marker_cleared}))
"""

    ready_a = FileEventBarrier(tmp_path / "barriers" / "ready_a.json")
    ready_b = FileEventBarrier(tmp_path / "barriers" / "ready_b.json")
    go_barrier = FileEventBarrier(tmp_path / "barriers" / "go.json")

    proc_a = subprocess.Popen(
        [
            sys.executable,
            "-c",
            worker_script,
            str(cfg.project_root),
            str(cfg.runtime_root),
            "race-a",
            "100",
            "w-race-a",
            str(ready_a.path),
            str(go_barrier.path),
        ],
        env=_subprocess_env(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    proc_b = subprocess.Popen(
        [
            sys.executable,
            "-c",
            worker_script,
            str(cfg.project_root),
            str(cfg.runtime_root),
            "race-b",
            "101",
            "w-race-b",
            str(ready_b.path),
            str(go_barrier.path),
        ],
        env=_subprocess_env(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        ready_a.wait(timeout=15.0)
        ready_b.wait(timeout=15.0)
        go_barrier.signal({"go": True})
        out_a, err_a = proc_a.communicate(timeout=20.0)
        out_b, err_b = proc_b.communicate(timeout=20.0)
    finally:
        for p in (proc_a, proc_b):
            if p.poll() is None:
                p.kill()

    results = [("race-a", proc_a.returncode, out_a, err_a), ("race-b", proc_b.returncode, out_b, err_b)]
    winners = [r for r in results if r[1] == 0]
    losers = [r for r in results if r[1] != 0]

    assert len(winners) == 1, f"Expected exactly 1 winner, got {results}"
    assert len(losers) == 1, f"Expected exactly 1 loser, got {results}"
    assert "subset cap" in losers[0][3]

    winner_id = winners[0][0]
    loser_id = losers[0][0]
    assert task_path(cfg.shared_root, winner_id).exists()
    assert not task_path(cfg.shared_root, loser_id).exists()

    subsets = read_owner_subsets(cfg.shared_root, "standalone")["entries"]
    assert len(subsets) == MAX_SUBSETS_PER_OWNER
    assert list_dirty_markers(cfg) == []
    assert read_ready_v3_state(cfg)["state"] == "active"


# ---------------------------------------------------------------------------
# 2. Per-write crash injection & fresh-process idempotent double recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("crash_point", "expect_task_published"),
    [
        ("after_marker_before_truth", False),
        ("after_truth_before_publish", True),
        ("after_bucket_before_state_revision", True),
        ("after_publish_before_unlink", True),
    ],
)
def test_per_write_crash_injection_and_idempotent_double_recovery(
    tmp_path: Path,
    crash_point: str,
    expect_task_published: bool,
) -> None:
    cfg = _init_project(tmp_path)
    task = _make_task("crash-task-1", rank=1, machines=["m0", "m1"])

    crash_script = """
import os, sys
from pathlib import Path
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.admission_contexts import LockedMutationContext, WriteHandle
from qqtools.plugins.qexp.runtime.mutation_contracts import TaskTransitionKind
from qqtools.plugins.qexp.runtime.mutation_coordinator import MutationCoordinator, TruthWriteStep
from qqtools.plugins.qexp.runtime.paths import task_path
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec
from qqtools.plugins.qexp.runtime.store import atomic_replace
from tests.integration.qexp.kernel_test_support import CRASH_POINT_ENV, maybe_crash_at

proj = Path(sys.argv[1])
runtime_dir = Path(sys.argv[2])
cfg = RootConfig(project_root=proj, shared_root=proj / ".qexp", runtime_root=runtime_dir, machine_name="m0")

spec = TaskSpec(command=["echo", "crash-task-1"], working_directory="/tmp", requested_gpus=1, lane="gpu")
task = TaskRecord.new_ranked(
    task_id="crash-task-1",
    machine="m0",
    spec=spec,
    queue_rank=1,
    placement_mode="machines",
    placement_machines=["m0", "m1"],
)
task.ready_generation = 1
task.state["projection"] = "queued"

class _PublishCrashFence:
    def __init__(self, target_point: str) -> None:
        self.target_point = target_point
        self.publish_writes = 0
        self.in_publish = False

    def before_write(self) -> None:
        # In publish_locked for a new subset owner:
        # 1: publish_locked pre-check, 2: catalog_lock entry, 3: subsets.json,
        # 4: bucket page write, 5: manifest.json, 6: owners.json, 7: state.json (revision).
        if not self.in_publish:
            return
        self.publish_writes += 1
        if self.target_point == "after_bucket_before_state_revision" and self.publish_writes == 7:
            maybe_crash_at("after_bucket_before_state_revision", mode="exit")

fence = _PublishCrashFence(os.environ.get(CRASH_POINT_ENV, ""))
coord = MutationCoordinator(cfg)
handle = WriteHandle(config=cfg, fence=fence)
ctx = LockedMutationContext(config=cfg, lock_scope=("task:crash-task-1",), fence=fence)

plan = coord.plan_transition(handle, TaskTransitionKind.ORDINARY_QUEUE_CONTROL, current_tasks=[task], op_id="op-crash-1")
prepared = coord.prepare_locked(ctx, plan, planned_after_tasks=[task])
maybe_crash_at("after_marker_before_truth", mode="exit")

truth = coord.commit_truth(
    ctx,
    prepared,
    write_steps=[TruthWriteStep("save_task", lambda: atomic_replace(task_path(cfg.shared_root, task.task_id), task.to_dict()))],
)
maybe_crash_at("after_truth_before_publish", mode="exit")

fence.in_publish = True
pub = coord.publish_locked(ctx, prepared, truth)
fence.in_publish = False
maybe_crash_at("after_publish_before_unlink", mode="exit")

coord.clear_intent(ctx, prepared.op_id, truth.outcome, pub.outcome)
"""

    hit_marker = tmp_path / f"hit_{crash_point}.json"
    crash_res = run_with_crash_injection(
        [sys.executable, "-c", crash_script, str(cfg.project_root), str(cfg.runtime_root)],
        target_point=crash_point,
        hit_marker_path=hit_marker,
        env=_subprocess_env(),
    )
    assert crash_res.hit_record["point"] == crash_point
    assert len(list_dirty_markers(cfg)) == 1

    # Fresh subprocess runs recover_dirty_markers TWICE: 1st reconciles, 2nd is idempotent no-op.
    r1, r2 = _fresh_double_recovery_in_subprocess(cfg)
    assert r1 == 1
    assert r2 == 0
    assert list_dirty_markers(cfg) == []

    bkey = bucket_address_for_task(task).bucket_key
    if expect_task_published:
        assert task_path(cfg.shared_root, task.task_id).exists()
        assert (
            verify_ranked_bucket_membership(
                cfg,
                bkey,
                task_id=task.task_id,
                queue_rank=int(task.queue_rank),
                ready_gen=task.ready_generation,
            )
            is True
        )
        assert _count_task_occurrences_in_bucket(cfg, task) == 1
    else:
        assert not task_path(cfg.shared_root, task.task_id).exists()
        assert (
            verify_ranked_bucket_membership(
                cfg,
                bkey,
                task_id=task.task_id,
                queue_rank=int(task.queue_rank),
                ready_gen=task.ready_generation,
            )
            is False
        )


def test_fence_abort_after_partial_write_recovers_cleanly_in_fresh_process(tmp_path: Path) -> None:
    cfg = _init_project(tmp_path)
    task = _make_task("fenced-task-1", rank=1, machines=["m0", "m1"])

    class _AbortAfterTruthFence:
        def __init__(self) -> None:
            self.armed = False

        def before_write(self) -> None:
            if self.armed:
                raise RuntimeError("epoch rotated mid-commit")

    fence = _AbortAfterTruthFence()
    coord = MutationCoordinator(cfg)

    def _step1() -> None:
        atomic_replace(task_path(cfg.shared_root, task.task_id), task.to_dict())
        fence.armed = True

    result = coord.execute_transition(
        WriteHandle(config=cfg, fence=fence),
        LockedMutationContext(config=cfg, lock_scope=("task:fenced-task-1",), fence=fence),
        TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
        current_tasks=[task],
        op_id="op-fence-recover",
        write_steps=[
            TruthWriteStep("save_task", _step1),
            TruthWriteStep("secondary_write", lambda: None),
        ],
    )
    assert result.marker_cleared is False
    assert len(list_dirty_markers(cfg)) == 1

    r1, r2 = _fresh_double_recovery_in_subprocess(cfg)
    assert r1 == 1
    assert r2 == 0
    assert list_dirty_markers(cfg) == []
    assert (
        verify_ranked_bucket_membership(
            cfg,
            bucket_address_for_task(task).bucket_key,
            task_id=task.task_id,
            queue_rank=int(task.queue_rank),
            ready_gen=task.ready_generation,
        )
        is True
    )
    assert _count_task_occurrences_in_bucket(cfg, task) == 1
