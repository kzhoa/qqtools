"""Integration tests for Wave 2 Card B1: Submission write-ahead crash recovery & durable commit."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.doctor import repair_metadata, verify_integrity
from qqtools.plugins.qexp.layout import ensure_shared_layout
from qqtools.plugins.qexp.runtime import submission as submission_runtime
from qqtools.plugins.qexp.runtime import submission_transition as submission_transition_runtime
from qqtools.plugins.qexp.runtime.attempt_logs import initialize_empty_log_inventory
from qqtools.plugins.qexp.runtime.dependency_projection import initialize_empty_projection
from qqtools.plugins.qexp.runtime.group_discovery.activation import initialize_empty_group_service
from qqtools.plugins.qexp.runtime.group_namespace import initialize_group_authority
from qqtools.plugins.qexp.runtime.group_working_set import initialize_index
from qqtools.plugins.qexp.runtime.paths import (
    group_path,
    machine_path,
    machine_registration_path,
    shared_paths,
    submission_path,
    task_path,
)
from qqtools.plugins.qexp.runtime.project_format import (
    PROJECT_FORMAT_VERSION,
    RANKED_QUEUE_CAPABILITY,
    schema_version_path,
)
from qqtools.plugins.qexp.runtime.rank_authority import initialize_rank_authority
from qqtools.plugins.qexp.runtime.ready_v3 import (
    ReadyIndex,
    ensure_ready_v3_initialized,
    list_dirty_markers,
    ready_v3_dirty_marker_path,
    recover_dirty_markers,
)
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import SubmissionUnknown, reconcile_submission, submit_specs
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.scheduling.ranked_dispatch import observe_ranked_candidate
from tests.integration.qexp.kernel_test_support import run_with_crash_injection

pytestmark = pytest.mark.integration

_REPO_SRC = str(Path(__file__).resolve().parents[3] / "src")


def _init_project(root_dir: Path, *, machine: str = "g1", project_id: str = "b1b2b3b4c1c2c3c4") -> RootConfig:
    project_root = root_dir.resolve() / "proj"
    shared_root = project_root / ".qexp"
    runtime_root = root_dir.resolve() / f"runtime-{machine}"
    project_root.mkdir(parents=True, exist_ok=True)
    runtime = MachineRuntime(runtime_root)
    initialize_machine(runtime, machine)
    cfg = RootConfig(
        project_root=project_root,
        shared_root=shared_root,
        runtime_root=runtime_root,
        machine_name=machine,
    )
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
        shared_paths(shared_root)["project"] / "identity.json",
        {"project": {"project_id": project_id, "shared_root": str(shared_root)}},
    )
    initialize_empty_log_inventory(shared_root, project_id)
    initialize_empty_projection(cfg)
    initialize_group_authority(shared_root, project_id)
    initialize_empty_group_service(cfg)
    initialize_index(shared_root)
    initialize_rank_authority(cfg)
    ensure_ready_v3_initialized(cfg)
    atomic_replace(
        machine_path(shared_root, machine),
        {
            "machine": {
                "machine_name": machine,
                "project_id": project_id,
                "shared_root": str(shared_root),
                "agent_runtime": "machine",
                "runtime_root": str(runtime_root),
                "visible_gpu_ids": [0, 1],
            }
        },
    )
    rt_identity = read_json(runtime.root / "identity.json")
    runtime_instance_id = rt_identity["machine_runtime"]["runtime_id"]
    atomic_replace(
        machine_registration_path(shared_root, machine),
        {
            "registration": {
                "version": 1,
                "project_id": project_id,
                "shared_root": str(shared_root),
                "machine_name": machine,
                "generation": "gen-1",
                "runtime_instance_id": runtime_instance_id,
                "runtime_root": str(runtime_root),
                "state": "eligible",
                "eligibility_expires_at": "2099-01-01T00:00:00Z",
                "registered_at": utc_now(),
                "recovery_prepared": True,
            }
        },
    )
    atomic_replace(
        shared_paths(shared_root)["machines"] / machine / "state" / "agent.json",
        {
            "agent": {
                "machine_name": machine,
                "registration_generation": "gen-1",
                "observed_state": "active",
                "heartbeat_at": utc_now(),
                "heartbeat_interval_seconds": 10.0,
                "writer_capabilities": ["ready-v2", "group-ready-members-v1", RANKED_QUEUE_CAPABILITY],
            }
        },
    )
    return cfg


def _assert_doctor_clean(cfg: RootConfig) -> None:
    repair_metadata(cfg)
    report = verify_integrity(cfg)
    non_obs_issues = [item for item in report["issues"] if item.get("code") != "task_observation_unavailable"]
    assert non_obs_issues == [], report
    assert report["ready_v3"]["state"] == "active", report
    assert list_dirty_markers(cfg) == [], report


def _operations_for_key(cfg: RootConfig, idempotency_key: str) -> list[dict]:
    ops: list[dict] = []
    for path in sorted(shared_paths(cfg.shared_root)["submissions"].glob("*.json")):
        doc = read_json(path)
        sub = doc.get("submission") if isinstance(doc, dict) else None
        if isinstance(sub, dict) and sub.get("idempotency_key") == idempotency_key:
            ops.append(sub)
    return ops


def _run_crash_subprocess(
    cfg: RootConfig,
    *,
    specs: list[dict],
    group_name: str | None,
    idempotency_key: str,
    target_point: str,
    hit_marker_path: Path,
) -> None:
    child_script = """
import json
import os
import sys
from pathlib import Path

from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime import submission as sub_rt
from qqtools.plugins.qexp.runtime import submission_transition as st_rt
from qqtools.plugins.qexp.runtime.ready_v3 import ReadyIndex
from qqtools.plugins.qexp.runtime.submission import submit_specs
from tests.integration.qexp.kernel_test_support import maybe_crash_at

payload = json.loads(os.environ["QEXP_TEST_SUBMISSION_PAYLOAD"])
cfg = RootConfig(
    project_root=Path(payload["project_root"]),
    shared_root=Path(payload["shared_root"]),
    runtime_root=Path(payload["runtime_root"]),
    machine_name=payload["machine_name"],
)

orig_alloc = sub_rt.allocate_submission_ranks
def _hook_alloc(*args, **kwargs):
    res = orig_alloc(*args, **kwargs)
    maybe_crash_at("post_rank_allocation")
    return res
sub_rt.allocate_submission_ranks = _hook_alloc

orig_publish = sub_rt.publish_submission
def _hook_publish(c, op):
    orig_publish(c, op)
    state = (op.get("submission") or {}).get("state")
    if state == "committing":
        maybe_crash_at("post_committing_op")
sub_rt.publish_submission = _hook_publish

orig_write_group = sub_rt._write_group_record
def _hook_write_group(c, path, data):
    orig_write_group(c, path, data)
    maybe_crash_at("post_group_pending")
sub_rt._write_group_record = _hook_write_group

orig_save_task = sub_rt.save_task
save_count = 0
total_tasks = len(payload["specs"])
def _hook_save_task(c, task):
    global save_count
    orig_save_task(c, task)
    save_count += 1
    if save_count == 1:
        maybe_crash_at("after_first_staged_task")
    if save_count == total_tasks:
        maybe_crash_at("after_last_staged_task")
sub_rt.save_task = _hook_save_task

orig_ready_publish = ReadyIndex.publish_locked
def _hook_ready_publish(self, *args, **kwargs):
    res = orig_ready_publish(self, *args, **kwargs)
    maybe_crash_at("between_sidecar_publish_and_pending_clear")
    return res
ReadyIndex.publish_locked = _hook_ready_publish

submit_specs(
    cfg,
    payload["specs"],
    group_name=payload["group_name"],
    idempotency_key=payload["idempotency_key"],
    kind="batch" if len(payload["specs"]) > 1 else "single",
)
"""
    payload = {
        "project_root": str(cfg.project_root),
        "shared_root": str(cfg.shared_root),
        "runtime_root": str(cfg.runtime_root),
        "machine_name": cfg.machine_name,
        "specs": specs,
        "group_name": group_name,
        "idempotency_key": idempotency_key,
    }
    env = {
        "PYTHONPATH": os.pathsep.join([_REPO_SRC, str(Path(__file__).resolve().parents[3])]),
        "QEXP_TEST_SUBMISSION_PAYLOAD": json.dumps(payload),
    }
    run_with_crash_injection(
        [sys.executable, "-c", child_script],
        target_point=target_point,
        hit_marker_path=hit_marker_path,
        env=env,
        cwd=Path(__file__).resolve().parents[3],
        timeout=30.0,
    )


@pytest.mark.parametrize(
    ("grouped", "crash_point"),
    [
        pytest.param(False, "post_rank_allocation", id="post_rank_allocation-standalone"),
        pytest.param(False, "post_committing_op", id="post_committing_op-standalone"),
        pytest.param(False, "after_first_staged_task", id="after_first_staged_task-standalone"),
        pytest.param(False, "after_last_staged_task", id="after_last_staged_task-standalone"),
        pytest.param(
            False,
            "between_sidecar_publish_and_pending_clear",
            id="between_sidecar_publish_and_pending_clear-standalone",
        ),
        pytest.param(True, "post_rank_allocation", id="post_rank_allocation-grouped"),
        pytest.param(True, "post_committing_op", id="post_committing_op-grouped"),
        pytest.param(True, "post_group_pending", id="post_group_pending-grouped"),
        pytest.param(True, "after_first_staged_task", id="after_first_staged_task-grouped"),
        pytest.param(True, "after_last_staged_task", id="after_last_staged_task-grouped"),
        pytest.param(
            True,
            "between_sidecar_publish_and_pending_clear",
            id="between_sidecar_publish_and_pending_clear-grouped",
        ),
    ],
)
def test_submission_crash_boundaries_and_recovery(
    tmp_path: Path,
    grouped: bool,
    crash_point: str,
) -> None:
    """Real subprocess crashes across all submission boundaries preserve invariants on recovery and retry."""
    cfg = _init_project(tmp_path / f"proj_{grouped}_{crash_point}")
    group_name = "grp1" if grouped else None
    idem_key = f"crash-{grouped}-{crash_point}"
    specs = [
        {"command": ["echo", "t1"], "working_directory": str(tmp_path), "requested_gpus": 1},
        {"command": ["echo", "t2"], "working_directory": str(tmp_path), "requested_gpus": 1},
    ]

    _run_crash_subprocess(
        cfg,
        specs=specs,
        group_name=group_name,
        idempotency_key=idem_key,
        target_point=crash_point,
        hit_marker_path=tmp_path / f"hit_{crash_point}.json",
    )

    ops_after_crash = _operations_for_key(cfg, idem_key)
    assert len(ops_after_crash) == 1
    op_after_crash = ops_after_crash[0]
    op_id = op_after_crash["operation_id"]
    durable_ranks = op_after_crash["commit_plan"].get("allocated_ranks")

    if crash_point in {
        "post_committing_op",
        "post_group_pending",
        "after_first_staged_task",
        "after_last_staged_task",
        "between_sidecar_publish_and_pending_clear",
    }:
        assert isinstance(durable_ranks, list) and len(durable_ranks) == 2

    if crash_point in {
        "post_rank_allocation",
        "post_committing_op",
        "post_group_pending",
        "after_first_staged_task",
        "after_last_staged_task",
    }:
        assert op_after_crash["state"] in {"preparing", "committing"}
        # Uncommitted tasks MUST NOT be published by recover_dirty_markers and MUST NOT be claimable.
        recover_dirty_markers(cfg)
        obs = observe_ranked_candidate(
            cfg,
            machine_name=cfg.machine_name,
            lane="gpu",
            admission_role="private",
            free_capacity=2,
            recover_dirty=False,
            compact_stale=False,
        )
        assert obs["outcome"] == "none"
    else:
        assert op_after_crash["state"] == "committed"
        # Dirty marker retained between sidecar publish & clear_dirty.
        assert ready_v3_dirty_marker_path(cfg.shared_root, f"sub_{op_id}").exists()

    # Independent recovery on dirty markers (idempotent).
    recover_dirty_markers(cfg)
    if crash_point == "between_sidecar_publish_and_pending_clear":
        assert not ready_v3_dirty_marker_path(cfg.shared_root, f"sub_{op_id}").exists()
        assert reconcile_submission(cfg, op_id) == "committed"

    # Same-key retry finishes cleanly.
    res = submit_specs(
        cfg,
        specs,
        group_name=group_name,
        idempotency_key=idem_key,
        kind="batch",
    )
    assert res.state == "committed"
    assert len(res) == 2

    # Exactly 1 Operation per key and unchanged durable allocated_ranks.
    ops_final = _operations_for_key(cfg, idem_key)
    assert len(ops_final) == 1
    final_op = ops_final[0]
    assert final_op["operation_id"] == op_id
    assert final_op["state"] == "committed"
    if durable_ranks is not None:
        assert final_op["commit_plan"]["allocated_ranks"] == durable_ranks
    assert [t.queue_rank for t in res] == final_op["commit_plan"]["allocated_ranks"]

    # Both tasks are queued and visible, dirty markers cleared, and doctor passes.
    for task in res:
        loaded = load_task(cfg, task.task_id)
        assert loaded.state["projection"] == "queued"
    assert list_dirty_markers(cfg) == []
    if grouped:
        gdoc = read_json(group_path(cfg.shared_root, "grp1"))
        assert gdoc["group"]["pending_submission_commit"] is None

    _assert_doctor_clean(cfg)


@pytest.mark.parametrize("grouped", [False, True], ids=["standalone", "grouped"])
def test_post_commit_replace_outcome_unknown_never_aborts_or_deletes_tasks(
    tmp_path: Path,
    grouped: bool,
) -> None:
    """Exception after durable state='committed' replace yields OutcomeUnknown without abort_submission or Task deletion."""
    cfg = _init_project(tmp_path / f"unknown_{grouped}")
    group_name = "grp_unk" if grouped else None
    idem_key = f"unknown-{grouped}"
    specs = [
        {"command": ["echo", "u1"], "working_directory": str(tmp_path), "requested_gpus": 1},
        {"command": ["echo", "u2"], "working_directory": str(tmp_path), "requested_gpus": 1},
    ]

    real_publish = submission_runtime.publish_submission
    real_read_json = submission_runtime.read_json
    abort_calls: list[tuple] = []
    real_abort = ReadyIndex.abort_submission

    def _track_abort(self, *args, **kwargs):
        abort_calls.append((args, kwargs))
        return real_abort(self, *args, **kwargs)

    def _fail_after_commit_publish(c: object, op: dict) -> None:
        real_publish(c, op)
        if op["submission"]["state"] == "committed":
            raise OSError("simulated crash after committed replace")

    def _corrupt_reread(path: Path, *args, **kwargs):
        if "submissions" in path.parts:
            return {"submission": None}
        return real_read_json(path, *args, **kwargs)

    with (
        patch.object(submission_runtime, "publish_submission", side_effect=_fail_after_commit_publish),
        patch.object(submission_runtime, "read_json", side_effect=_corrupt_reread),
        patch.object(ReadyIndex, "abort_submission", side_effect=_track_abort),
    ):
        with pytest.raises(SubmissionUnknown):
            submit_specs(cfg, specs, group_name=group_name, idempotency_key=idem_key, kind="batch")

    assert abort_calls == []
    ops = _operations_for_key(cfg, idem_key)
    assert len(ops) == 1
    op_id = ops[0]["operation_id"]
    durable_ranks = ops[0]["commit_plan"]["allocated_ranks"]
    assert ops[0]["state"] == "committed"
    assert ready_v3_dirty_marker_path(cfg.shared_root, f"sub_{op_id}").exists()

    # Committed tasks MUST NEVER be deleted.
    for tid in ops[0]["resolved_context"]["task_ids"]:
        assert task_path(cfg.shared_root, tid).exists()

    # Independent recovery finishes publication and clears marker without deleting tasks.
    recover_dirty_markers(cfg)
    assert not ready_v3_dirty_marker_path(cfg.shared_root, f"sub_{op_id}").exists()
    assert reconcile_submission(cfg, op_id) == "committed"

    replayed = submit_specs(cfg, specs, group_name=group_name, idempotency_key=idem_key, kind="batch")
    assert replayed.is_replay is True
    assert replayed.state == "committed"
    assert [t.queue_rank for t in replayed] == durable_ranks
    _assert_doctor_clean(cfg)


def test_preexisting_committing_replay_never_classified_definitely_not_committed(
    tmp_path: Path,
) -> None:
    """Pre-existing committing Operation evidence during replay retains dirty marker and never calls abort_submission."""
    cfg = _init_project(tmp_path / "preexisting_committing")
    idem_key = "preexisting-committing-key"
    specs = [{"command": ["echo", "pc"], "working_directory": str(tmp_path), "requested_gpus": 1}]

    _run_crash_subprocess(
        cfg,
        specs=specs,
        group_name=None,
        idempotency_key=idem_key,
        target_point="after_last_staged_task",
        hit_marker_path=tmp_path / "hit_pc.json",
    )

    ops = _operations_for_key(cfg, idem_key)
    assert len(ops) == 1
    op_id = ops[0]["operation_id"]
    durable_ranks = ops[0]["commit_plan"]["allocated_ranks"]
    assert ops[0]["state"] == "committing"
    assert ready_v3_dirty_marker_path(cfg.shared_root, f"sub_{op_id}").exists()

    # Replay hits a publish failure during commit; must raise SubmissionUnknown (OutcomeUnknown),
    # retain dirty marker, and NEVER call ReadyIndex.abort_submission.
    real_publish = submission_runtime.publish_submission
    abort_calls: list[tuple] = []
    real_abort = ReadyIndex.abort_submission

    def _track_abort(self, *args, **kwargs):
        abort_calls.append((args, kwargs))
        return real_abort(self, *args, **kwargs)

    def _fail_commit_publish(c: object, op: dict) -> None:
        if op["submission"]["state"] == "committed":
            raise OSError("simulated fence/publish failure during committing replay")
        real_publish(c, op)

    with (
        patch.object(submission_runtime, "publish_submission", side_effect=_fail_commit_publish),
        patch.object(ReadyIndex, "abort_submission", side_effect=_track_abort),
    ):
        with pytest.raises(SubmissionUnknown):
            submit_specs(cfg, specs, idempotency_key=idem_key)

    assert abort_calls == []
    assert ready_v3_dirty_marker_path(cfg.shared_root, f"sub_{op_id}").exists()
    persisted = read_json(submission_path(cfg.shared_root, op_id))["submission"]
    assert persisted["state"] == "committing"
    assert persisted["commit_plan"]["allocated_ranks"] == durable_ranks

    # Subsequent clean retry commits and preserves durable_ranks.
    recovered = submit_specs(cfg, specs, idempotency_key=idem_key)
    assert recovered.state == "committed"
    assert [t.queue_rank for t in recovered] == durable_ranks
    assert list_dirty_markers(cfg) == []
    _assert_doctor_clean(cfg)
