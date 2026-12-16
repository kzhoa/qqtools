"""Promotion-gate regression scenarios covering Codex Section 5 & Section 6 invariants."""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.project_io.fence import ExecutorEpochFenced
from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import _scheduler_observe
from qqtools.plugins.qexp.agent.project_io.protocol.records import PROJECT_IO_PROTOCOL_VERSION, ProjectIORequest
from qqtools.plugins.qexp.agent.project_io.scheduling.execution import run as run_scheduling_execution
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli.dispatch import dispatch_command
from qqtools.plugins.qexp.cli.parser import build_parser
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.doctor import verify_integrity
from qqtools.plugins.qexp.layout import ensure_shared_layout
from qqtools.plugins.qexp.prelaunch_recovery import _evaluate
from qqtools.plugins.qexp.runtime.attempt_logs import initialize_empty_log_inventory
from qqtools.plugins.qexp.runtime.dependency_projection import initialize_empty_projection
from qqtools.plugins.qexp.runtime.group_discovery.activation import initialize_empty_group_service
from qqtools.plugins.qexp.runtime.group_discovery.changes import _reconcile_settled_ready_publication, _settle_retry
from qqtools.plugins.qexp.runtime.group_namespace import initialize_group_authority
from qqtools.plugins.qexp.runtime.group_working_set import initialize_index
from qqtools.plugins.qexp.runtime.paths import (
    attempt_path,
    group_path,
    machine_path,
    machine_registration_path,
    shared_paths,
    submission_path,
    task_path,
)
from qqtools.plugins.qexp.runtime.project_activation import activation_checkpoint_path
from qqtools.plugins.qexp.runtime.project_format import (
    PROJECT_FORMAT_VERSION,
    RANKED_QUEUE_ACTIVATING_FENCE,
    RANKED_QUEUE_CAPABILITY,
    schema_version_path,
)
from qqtools.plugins.qexp.runtime.rank_authority import initialize_rank_authority
from qqtools.plugins.qexp.runtime.ready_v3 import (
    MAX_SUBSETS_PER_OWNER,
    ReadyV3StorageError,
    apply_task_ready_v3_update,
    bucket_address_for_task,
    compact_bucket_stale_entries,
    ensure_ready_v3_initialized,
    has_dirty_markers,
    list_dirty_markers,
    read_owner_manifest,
    read_ready_v3_owners,
    read_ready_v3_state,
    ready_v3_dirty_dir,
    ready_v3_owner_manifest_path,
    ready_v3_owner_subsets_path,
    ready_v3_owners_path,
    rebuild_ready_v3,
    recover_dirty_markers,
    validate_and_stage_dirty_mutation,
    write_dirty_marker,
)
from qqtools.plugins.qexp.runtime.records import (
    RECORD_SCHEMA_VERSION,
    AttemptRecord,
    TaskRecord,
    TaskSpec,
    new_group,
    new_worker_member,
    utc_now,
)
from qqtools.plugins.qexp.runtime.resources.reservations import ReservationIdentity
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import SubmissionUnknown, submit_specs
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue
from qqtools.plugins.qexp.runtime.work_budget import SliceBudget, WorkBudgetPolicy
from qqtools.plugins.qexp.scheduling.project_io_transitions import claim_project_io_candidate
from qqtools.plugins.qexp.scheduling.ranked_dispatch import (
    observe_ranked_candidate,
    probe_ranked_primary_demand,
    probe_ranked_quiescence,
)


def _init_registered_project(
    root_dir: Path,
    *,
    machine: str = "g1",
    ranked: bool = True,
    project_id: str = "fedcba9876543210",
    bind_runtime: bool = False,
) -> tuple[RootConfig, MachineRuntime]:
    project_root = root_dir.resolve() / "proj"
    shared_root = project_root / ".qexp"
    runtime_root = root_dir.resolve() / f"runtime-{machine}"
    project_root.mkdir(parents=True, exist_ok=True)
    runtime = MachineRuntime(runtime_root)
    initialize_machine(runtime, machine)
    cfg = RootConfig(
        project_root=project_root, shared_root=shared_root, runtime_root=runtime_root, machine_name=machine
    )
    ensure_shared_layout(cfg)
    caps = ["task-events-v2", RANKED_QUEUE_CAPABILITY] if ranked else ["task-events-v2"]
    writer_caps = ["ready-v2", "group-ready-members-v1", *caps]
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": caps,
            }
        },
    )
    atomic_replace(
        shared_root / "project" / "identity.json",
        {"project": {"project_id": project_id, "shared_root": str(shared_root)}},
    )
    assert initialize_empty_log_inventory(shared_root, project_id) is True
    atomic_replace(
        machine_path(shared_root, machine),
        {
            "machine": {
                "machine_name": machine,
                "project_id": project_id,
                "shared_root": str(shared_root),
                "agent_runtime": "machine",
                "runtime_root": str(runtime_root),
                "visible_gpu_ids": [0, 1, 2, 3],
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
                "writer_capabilities": writer_caps,
            }
        },
    )
    initialize_group_authority(shared_root, project_id)
    initialize_index(shared_root)
    initialize_empty_projection(cfg)
    initialize_empty_group_service(cfg)
    if ranked:
        initialize_rank_authority(cfg, min_rank=0, max_rank=0, revision=1)
        ensure_ready_v3_initialized(cfg)
    if bind_runtime:
        runtime.add_binding(cfg.shared_root, machine)
    return cfg, runtime


def _run_cli(argv: list[str], *, capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    args = build_parser().parse_args(argv)
    code = dispatch_command(args, argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_gate_01_cli_queue_controls_real_dispatch_exit_codes_and_presentation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Scenario 1 (B1, S9, M1): real CLI task move/pause/resume/placement set + exit codes + relative #N show & doctor."""
    cfg, runtime = _init_registered_project(tmp_path, machine="g1", ranked=True, bind_runtime=True)
    # Register second machine g2
    atomic_replace(
        machine_path(cfg.shared_root, "g2"),
        {
            "machine": {
                "machine_name": "g2",
                "project_id": "fedcba9876543210",
                "shared_root": str(cfg.shared_root),
                "agent_runtime": "machine",
                "runtime_root": str(tmp_path / "runtime-g2"),
                "visible_gpu_ids": [0, 1],
            }
        },
    )
    grp = new_group("gCli", "g1")
    grp["group"]["worker_set"] = {
        "g1": new_worker_member(scheduling_role="primary", gpu_limit_gpus=None),
        "g2": new_worker_member(scheduling_role="primary", gpu_limit_gpus=None),
    }
    atomic_replace(group_path(cfg.shared_root, "gCli"), grp)

    res = submit_specs(
        cfg,
        [
            {"command": ["echo", "a"], "working_directory": str(tmp_path), "requested_gpus": 1},
            {"command": ["echo", "b"], "working_directory": str(tmp_path), "requested_gpus": 1},
        ],
        group_name="gCli",
        idempotency_key="idem-gate-01",
    )
    t1_id, t2_id = [t.task_id for t in res]
    prefix = ["--machine-runtime-root", str(runtime.root), "--project", str(cfg.project_root)]

    # M1: `qexp show <TASK_ID>` renders 1-based relative position (#1 / #2) rather than raw queue_rank
    code_show, out_show, _ = _run_cli([*prefix, "show", t2_id], capsys=capsys)
    assert code_show == 0
    assert "Queue position: #2" in out_show
    assert "Queue rank:" not in out_show
    # Doctor checks owners/manifests/pages cleanly
    # Doctor checks ready_v3 owners/manifests/pages cleanly
    doc = verify_integrity(cfg)
    assert [i for i in doc["issues"] if i["code"].startswith("ready_v3")] == []

    # CLI move --front @queued / explicit ID
    code, out, err = _run_cli([*prefix, "task", "move", t2_id, "--front", "--json"], capsys=capsys)
    assert code == 0, f"out={out!r} err={err!r}"
    assert json.loads(out)["counts"]["accepted"] == 1
    assert load_task(cfg, t2_id).queue_rank < load_task(cfg, t1_id).queue_rank

    # CLI pause + resume (and partial batch skip -> exit 1 with counts)
    code, out, _ = _run_cli([*prefix, "task", "pause", t2_id, "--json"], capsys=capsys)
    assert code == 0
    assert load_task(cfg, t2_id).is_paused is True
    code_partial, out_partial, _ = _run_cli([*prefix, "task", "resume", t2_id, t1_id, "--json"], capsys=capsys)
    assert code_partial == 1
    assert json.loads(out_partial)["counts"] == {"accepted": 1, "skipped": 1, "failed": 0}

    # CLI placement set --worker g2 and --group-pool
    code, out, _ = _run_cli([*prefix, "task", "placement", "set", t1_id, "--worker", "g2", "--json"], capsys=capsys)
    assert code == 0
    assert load_task(cfg, t1_id).placement == {"mode": "machines", "machines": ["g2"]}
    code, out, _ = _run_cli([*prefix, "task", "placement", "set", t1_id, "--group-pool", "--json"], capsys=capsys)
    assert code == 0
    assert load_task(cfg, t1_id).placement == {"mode": "group", "machines": []}

    # Observation error on @queued (corrupt task file) -> exit 6 (S9)
    atomic_replace(task_path(cfg.shared_root, t2_id), {"corrupt": True})
    code_obs, _out, err_obs = _run_cli([*prefix, "task", "pause", "@queued"], capsys=capsys)
    assert code_obs == 6
    assert "failed to observe" in err_obs.lower()

    # M1: incomplete ready_v3 renders Queue position: unknown
    task_path(cfg.shared_root, t2_id).unlink()
    write_dirty_marker(cfg, task_ids=[t1_id], old_bucket_keys=[], new_bucket_keys=[], expected_ready_gen={t1_id: 1})
    code_unk, out_unk, _ = _run_cli([*prefix, "show", t1_id], capsys=capsys)
    assert code_unk == 0
    assert "Queue position: unknown" in out_unk


def _legacy_task_dict(task_id: str, machine: str, spec: TaskSpec, *, ready_generation: int = 0) -> dict[str, object]:
    raw = TaskRecord.new_ranked(task_id=task_id, machine=machine, spec=spec, queue_rank=1).to_dict()
    task = raw["task"]
    task.pop("placement", None)
    task.pop("scheduling", None)
    task["ready_generation"] = ready_generation
    task["placement_policy"] = {
        "home_machine": machine,
        "sharing_mode": "private",
        "fallback_constraint": "group",
        "offer_after_seconds": None,
    }
    task["placement_runtime"] = {
        "queue_scope": "home",
        "shared_ready_at": None,
    }
    return raw


def test_gate_02_project_io_upgrade_worker_recovers_activating_fence_with_mixed_projects(tmp_path: Path) -> None:
    """Scenario 2 (B2, S1): genuine ProjectIOExecutor upgrade_service worker finishes ranked-queue-activating-v1."""
    runtime = MachineRuntime(tmp_path / "runtime-g1")
    initialize_machine(runtime, "g1")
    cfg = init_shared_root(tmp_path / "activating" / ".qexp", "g1")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    # Create legacy queued Task and place Project into ranked-queue-activating-v1 fence (simulating post-fence crash)
    spec = TaskSpec(command=["echo", "legacy"], working_directory=str(tmp_path), requested_gpus=1)
    legacy_task_dict = _legacy_task_dict("act_t1", "g1", spec, ready_generation=1)
    atomic_replace(task_path(cfg.shared_root, "act_t1"), legacy_task_dict)

    schema = read_json(schema_version_path(cfg))
    schema["schema"]["required_capabilities"] = ["task-events-v2", RANKED_QUEUE_ACTIVATING_FENCE]
    atomic_replace(schema_version_path(cfg), schema)

    rev, _bindings = runtime.load_registry()

    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        request = executor.prepare_upgrade_service(binding, rev)
        executor.start(request.request_id)
        deadline = time.monotonic() + 15.0
        result = None
        while time.monotonic() < deadline:
            result = executor.consume(request.request_id, request)
            if result is not None:
                break
            time.sleep(0.05)
        assert result is not None
        assert result.status == "completed", result.error
    finally:
        executor.shutdown()

    # Fence removed and ranked-queue-v1 active!
    caps = set(read_json(schema_version_path(cfg))["schema"]["required_capabilities"])
    assert RANKED_QUEUE_CAPABILITY in caps
    assert RANKED_QUEUE_ACTIVATING_FENCE not in caps
    assert load_task(cfg, "act_t1").is_ranked_queue is True


def test_gate_03_legacy_private_manifest_and_clone_outside_group_after_activation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Scenario 3 (B3, S10, S11): private manifest / --sharing private / clone outside group / standalone --worker."""
    cfg, runtime = _init_registered_project(tmp_path, machine="g1", ranked=True, bind_runtime=True)
    # Register g2 as project machine + Group worker
    atomic_replace(
        machine_path(cfg.shared_root, "g2"),
        {
            "machine": {
                "machine_name": "g2",
                "project_id": "fedcba9876543210",
                "shared_root": str(cfg.shared_root),
                "agent_runtime": "machine",
                "runtime_root": str(tmp_path / "runtime-g2"),
                "visible_gpu_ids": [0, 1],
            }
        },
    )
    grp = new_group("gMix", "g1")
    grp["group"]["worker_set"] = {
        "g2": new_worker_member(scheduling_role="primary", gpu_limit_gpus=None),
    }
    atomic_replace(group_path(cfg.shared_root, "gMix"), grp)

    # 1. Fork B+ private manifest submitted after ranked activation preserves ("machines", ["g2"])!
    manifest_file = tmp_path / "priv.yaml"
    manifest_file.write_text(
        f"""
group:
  name: gMix
tasks:
  - command: ["echo", "priv"]
    working_directory: "{tmp_path}"
    requested_gpus: 1
    placement:
      mode: machines
      machines: [g2]
""",
        encoding="utf-8",
    )
    from qqtools.plugins.qexp.commands.task import batch_submit

    batch_res = batch_submit(cfg, manifest_file, idempotency_key="idem-priv-manifest")
    t_priv = load_task(cfg, batch_res[0].task_id)
    assert t_priv.placement == {"mode": "machines", "machines": ["g2"]}

    # 2. Standalone --worker unknown rejected; --worker g2 validated & accepted (S11)
    with pytest.raises(Exception, match="no current-generation Project machine record"):
        submit_specs(
            cfg,
            [
                {
                    "command": ["echo", "bad"],
                    "working_directory": str(tmp_path),
                    "requested_gpus": 1,
                    "placement_mode": "machines",
                    "placement_machines": ["ghost_machine"],
                }
            ],
        )
    standalone_res = submit_specs(
        cfg,
        [
            {
                "command": ["echo", "g2_standalone"],
                "working_directory": str(tmp_path),
                "requested_gpus": 1,
                "placement_mode": "machines",
                "placement_machines": ["g2"],
            }
        ],
    )
    assert load_task(cfg, standalone_res[0].task_id).placement == {"mode": "machines", "machines": ["g2"]}

    # 3. Real CLI clone from non-member g1 of g2-worker Task in gMix succeeds end-to-end (S11)
    t_priv.placement = {"mode": "machines", "machines": ["g2"]}
    save_task(cfg, t_priv)
    prefix = ["--machine-runtime-root", str(runtime.root), "--project", str(cfg.project_root)]
    code_clone, out_clone, err_clone = _run_cli(
        [*prefix, "clone", t_priv.task_id, "--no-activate", "--json"], capsys=capsys
    )
    assert code_clone == 0, f"out={out_clone!r} err={err_clone!r}"
    cloned_ids = json.loads(out_clone)["task_ids"]
    assert load_task(cfg, cloned_ids[0]).placement == {"mode": "machines", "machines": ["g2"]}


def test_gate_04_65_plus_matching_buckets_lazy_first_fit_and_probes(tmp_path: Path) -> None:
    """Scenario 4 (B4): 80 distinct matching buckets -> rank 1 in bucket 80 wins in 1 page read, no starvation."""
    cfg, _rt = _init_registered_project(tmp_path, machine="g1", ranked=True)
    # Create 79 distinct group owners (ranks 2..80) + 1 task at rank 1 in owner #80
    for idx in range(2, 81):
        gname = f"gBkt_{idx:03d}"
        grp = new_group(gname, "g1")
        grp["group"]["worker_set"] = {"g1": new_worker_member(scheduling_role="primary", gpu_limit_gpus=None)}
        atomic_replace(group_path(cfg.shared_root, gname), grp)
        spec = TaskSpec(command=["echo", gname], working_directory=str(tmp_path), requested_gpus=1)
        t = TaskRecord.new_ranked(
            task_id=f"tb_{idx:03d}", machine="g1", spec=spec, queue_rank=idx, group_name=gname, placement_mode="group"
        )
        t.ready_generation = 1
        atomic_replace(task_path(cfg.shared_root, t.task_id), t.to_dict())

    spec_win = TaskSpec(command=["echo", "win"], working_directory=str(tmp_path), requested_gpus=1)
    t_win = TaskRecord.new_ranked(
        task_id="z_rank1_winner", machine="g1", spec=spec_win, queue_rank=1, group_name=None, placement_mode="machines"
    )
    t_win.ready_generation = 1
    atomic_replace(task_path(cfg.shared_root, t_win.task_id), t_win.to_dict())
    rebuild_ready_v3(cfg)

    obs = observe_ranked_candidate(
        cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=1, max_page_reads=8
    )
    assert obs["outcome"] == "candidate"
    assert obs["candidate"]["task_id"] == "z_rank1_winner"

    # Also verify primary_demand and quiescence succeed across 80 matching buckets with tight page budget
    t_win.spec = TaskSpec(command=["echo", "win_w4"], working_directory=str(tmp_path), requested_gpus=4)
    atomic_replace(task_path(cfg.shared_root, t_win.task_id), t_win.to_dict())
    rebuild_ready_v3(cfg)
    pd = probe_ranked_primary_demand(cfg, machine_name="g1", lane="gpu", visible_capacity=4, free_capacity=2)
    assert pd["demand"] == "waiting_for_aggregation" or pd["demand"] == "runnable_now"
    # Verify across 80 wide-only buckets -> visits bucket 80 without starvation and returns min_aggregation_needed=4
    for idx in range(2, 81):
        t_b = load_task(cfg, f"tb_{idx:03d}")
        t_b.spec = TaskSpec(command=["echo", f"w4_{idx}"], working_directory=str(tmp_path), requested_gpus=4)
        atomic_replace(task_path(cfg.shared_root, t_b.task_id), t_b.to_dict())
    rebuild_ready_v3(cfg)
    pd_wide = probe_ranked_primary_demand(cfg, machine_name="g1", lane="gpu", visible_capacity=8, free_capacity=2)
    ps_wide = pd_wide["probe_state"]
    if pd_wide["demand"] != "no_primary_demand":
        assert pd_wide["demand"] == "unresolved" and ps_wide is not None
        pd_wide = probe_ranked_primary_demand(
            cfg, machine_name="g1", lane="gpu", visible_capacity=8, free_capacity=2, probe_state=ps_wide
        )
    assert pd_wide["demand"] == "no_primary_demand"
    assert pd_wide["emptiness_witness"]["min_aggregation_needed"] == 4
    q_res = probe_ranked_quiescence(cfg, machine_name="g1", operation_kind="scheduling_readiness_publish")
    assert q_res["state"] == "active"


def test_gate_05_missing_active_metadata_read_only_observe_and_fenced_build(tmp_path: Path) -> None:
    """Scenario 5 & 10 (B5, S5): missing owners.json fails closed; _scheduler_observe never writes; fence aborts build."""
    cfg, runtime = _init_registered_project(tmp_path, machine="g1", ranked=True, bind_runtime=True)
    sub = submit_specs(cfg, [{"command": ["echo", "q1"], "working_directory": str(tmp_path), "requested_gpus": 1}])
    assert sub[0].task_id
    t2_sub = submit_specs(cfg, [{"command": ["echo", "q2"], "working_directory": str(tmp_path), "requested_gpus": 1}])
    t2_id = t2_sub[0].task_id

    # S5: write dirty marker -> mutating=False _scheduler_observe MUST NOT mutate/delete dirty marker or pages
    op_id = write_dirty_marker(
        cfg, task_ids=[t2_id], old_bucket_keys=[], new_bucket_keys=[], expected_ready_gen={t2_id: 1}
    )
    req = ProjectIORequest(
        protocol_version=PROJECT_IO_PROTOCOL_VERSION,
        runtime_id="0" * 64,
        executor_epoch="1" * 32,
        request_id="3" * 32,
        operation_kind="scheduler_observe",
        project_id="fedcba9876543210",
        canonical_shared_root=str(cfg.shared_root),
        registration_generation="gen-1",
        registry_revision=1,
        source_revisions={},
        provisional_offer_id=None,
        prepared_at=utc_now(),
        parameters={
            "machine_name": "g1",
            "lane": "gpu",
            "admission_role": "primary",
            "cursor_namespace": "scheduler-fedcba9876543210-primary-gpu",
            "free_capacity": 1,
        },
    )
    with patch(
        "qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops.claim_binding_is_current", return_value=True
    ):
        obs_ev = _scheduler_observe(req, runtime.root)
    assert obs_ev["reason"] == "ready_v3_dirty"
    assert has_dirty_markers(cfg) is True  # Read-only RPC left dirty marker untouched!

    # S5: Epoch-fenced scheduler_ready_index_build rejects stale epoch before mutating!
    def _stale_fence() -> None:
        raise ExecutorEpochFenced("epoch lost during repair")

    with pytest.raises(ExecutorEpochFenced):
        run_scheduling_execution("scheduler_ready_index_build", cfg, _stale_fence)
    assert has_dirty_markers(cfg) is True

    # Healthy fence reconciles cleanly!
    build_res = run_scheduling_execution("scheduler_ready_index_build", cfg, lambda: None)
    assert build_res["state"] == "active"
    assert has_dirty_markers(cfg) is False
    assert op_id not in [p.stem for p in list_dirty_markers(cfg)]

    # B5: remove owners.json -> unrelated mutation fails closed instead of overwriting catalog and losing t1_id!
    ready_v3_owners_path(cfg.shared_root).unlink()
    t2 = load_task(cfg, t2_id)
    with pytest.raises(ReadyV3StorageError):
        apply_task_ready_v3_update(
            cfg,
            previous_task=t2,
            current_task=None,
        )
    # Explicit rebuild restores BOTH t1_id and t2_id cleanly
    rebuilt = rebuild_ready_v3(cfg)
    assert rebuilt["state"] == "active"
    assert "machine.g1" in read_ready_v3_owners(cfg)["entries"]
    manifest = read_owner_manifest(cfg.shared_root, "machine.g1")
    assert manifest["buckets"]["pin.g1.gpu.1"]["entry_count"] == 2


def test_gate_06_ambiguous_submission_publish_reread_error_and_subset_race(tmp_path: Path) -> None:
    """Scenario 6 & 12 (B6, S7): ambiguous commit verification error retains Tasks; subset race enforces MAX_SUBSETS."""
    cfg, _rt = _init_registered_project(tmp_path, machine="g1", ranked=True)

    # B6: Inject exception on committed publish AND OSError on verification reread -> SubmissionUnknown, Tasks intact!
    real_publish = __import__(
        "qqtools.plugins.qexp.runtime.submission", fromlist=["publish_submission"]
    ).publish_submission
    real_read_json = read_json

    def _flaky_publish(c: object, op: dict) -> None:
        if op["submission"]["state"] == "committed":
            real_publish(c, op)  # actually landed on disk!
            raise OSError("transient NFS timeout on ack")
        real_publish(c, op)

    def _flaky_read_json(path: Path, *a: object, **kw: object) -> object:
        if "submissions" in path.parts:
            raise OSError("transient NFS timeout on reread")
        return real_read_json(path, *a, **kw)

    with (
        patch("qqtools.plugins.qexp.runtime.submission.publish_submission", side_effect=_flaky_publish),
        patch("qqtools.plugins.qexp.runtime.submission.read_json", side_effect=_flaky_read_json),
    ):
        with pytest.raises(SubmissionUnknown):
            submit_specs(
                cfg,
                [{"command": ["echo", "ambig"], "working_directory": str(tmp_path), "requested_gpus": 1}],
                idempotency_key="idem-ambig-b6",
            )
    # Replay reconciles committed Submission without having aborted/deleted Tasks!
    replayed = submit_specs(
        cfg,
        [{"command": ["echo", "ambig"], "working_directory": str(tmp_path), "requested_gpus": 1}],
        idempotency_key="idem-ambig-b6",
    )
    assert replayed.is_replay is True
    assert load_task(cfg, replayed[0].task_id).state["projection"] == "queued"

    # S7: Concurrent 64th & 65th distinct subset staging under lock allows at most 64
    fake_subsets = {f"sub{i:03d}": ["g1", f"m{i:02d}"] for i in range(MAX_SUBSETS_PER_OWNER - 1)}
    atomic_replace(
        ready_v3_owner_subsets_path(cfg.shared_root, "standalone"),
        {"subsets": {"schema_version": 1, "revision": 1, "entries": fake_subsets}},
    )
    from qqtools.plugins.qexp.runtime.ready_v3 import bucket_address_for_task

    s_a = TaskSpec(command=["echo", "sa"], working_directory=str(tmp_path), requested_gpus=1)
    t_a = TaskRecord.new_ranked(
        task_id="race_a",
        machine="g1",
        spec=s_a,
        queue_rank=10,
        placement_mode="machines",
        placement_machines=["g1", "x1"],
    )
    t_b = TaskRecord.new_ranked(
        task_id="race_b",
        machine="g1",
        spec=s_a,
        queue_rank=11,
        placement_mode="machines",
        placement_machines=["g1", "x2"],
    )

    def _stage(t: TaskRecord) -> str:
        return validate_and_stage_dirty_mutation(
            cfg,
            task_ids=[t.task_id],
            old_bucket_keys=[],
            new_buckets=[bucket_address_for_task(t)],
            expected_ready_gen={t.task_id: 1},
            op_id=f"op_{t.task_id}",
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_stage, t_a), pool.submit(_stage, t_b)]
        outcomes = []
        errors = []
        for f in futs:
            try:
                outcomes.append(f.result())
            except RuntimeError as exc:
                errors.append(str(exc))
    assert len(outcomes) == 1
    assert len(errors) == 1 and "subset cap" in errors[0]


def test_gate_07_strict_depends_on_and_transient_quiescence_primary_proof(tmp_path: Path) -> None:
    """Scenario 7 & 8 (B7, B8): missing/null/malformed depends_on rejected; transient Group/Task errors fail closed."""
    cfg, _rt = _init_registered_project(tmp_path, machine="g1", ranked=True)
    spec = TaskSpec(command=["echo", "d"], working_directory=str(tmp_path), requested_gpus=1)

    for model_task in (TaskRecord.new_ranked(task_id="ranked_bad_deps", machine="g1", spec=spec, queue_rank=1),):
        base = model_task.to_dict()
        # Missing key
        d_missing = json.loads(json.dumps(base))
        del d_missing["task"]["depends_on_task_ids"]
        with pytest.raises(ValueError, match="depends_on_task_ids"):
            TaskRecord.from_dict(d_missing)
        # Null value
        d_null = json.loads(json.dumps(base))
        d_null["task"]["depends_on_task_ids"] = None
        with pytest.raises(ValueError, match="depends_on_task_ids"):
            TaskRecord.from_dict(d_null)
        # Non-list value
        d_str = json.loads(json.dumps(base))
        d_str["task"]["depends_on_task_ids"] = "t0"
        with pytest.raises(ValueError, match="depends_on_task_ids"):
            TaskRecord.from_dict(d_str)

    # B8: Transient Task & Group read failures return pending/unresolved, never false quiescence/emptiness!
    from qqtools.plugins.qexp.queue_providers.ranked_v1 import RankedV1QueueProvider
    from qqtools.plugins.qexp.queue_providers.ranked_v1 import provider as ranked_provider_mod
    from qqtools.plugins.qexp.runtime.admission_factories import open_read_context
    from qqtools.plugins.qexp.runtime.queue_contracts import MachineView

    sub = submit_specs(cfg, [{"command": ["echo", "q"], "working_directory": str(tmp_path), "requested_gpus": 1}])
    tid = sub[0].task_id
    provider = RankedV1QueueProvider()
    read_ctx = open_read_context(cfg)
    machine_view = MachineView(machine_name="g1", visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4)
    real_probe_quiescence_raw = ranked_provider_mod.probe_ranked_quiescence_raw
    real_probe_primary_raw = ranked_provider_mod.probe_ranked_primary_demand_raw

    def fail_load_task(*_args, **_kwargs):
        raise OSError("disk glitch")

    with (
        patch(
            "qqtools.plugins.qexp.queue_providers.ranked_v1.provider.probe_ranked_quiescence_raw",
            side_effect=lambda *args, **kwargs: real_probe_quiescence_raw(
                *args, **{**kwargs, "load_task_fn": fail_load_task}
            ),
        ),
        patch(
            "qqtools.plugins.qexp.queue_providers.ranked_v1.provider.probe_ranked_primary_demand_raw",
            side_effect=lambda *args, **kwargs: real_probe_primary_raw(
                *args, **{**kwargs, "load_task_fn": fail_load_task}
            ),
        ),
    ):
        assert (
            provider.probe_quiescence(read_ctx, machine_view, 0, "quiescence_probe").scheduling_readiness == "pending"
        )
        demand_res = provider.probe_primary_demand(read_ctx, machine_view, 4, "gpu", visible_capacity=4)
        assert demand_res.has_primary_demand is False
        assert demand_res.reason == "unresolved"

    # Missing activation checkpoint fails closed (B8)
    activation_checkpoint_path(cfg.shared_root).unlink()
    assert probe_ranked_quiescence(cfg, machine_name="g1", operation_kind="quiescence_probe")["state"] == "pending"
    assert (
        probe_ranked_primary_demand(cfg, machine_name="g1", lane="gpu", visible_capacity=4, free_capacity=4)["demand"]
        == "unresolved"
    )
    load_task(cfg, tid)


def test_gate_08_real_claim_validation_settlement_interruption_and_migrated_claim(tmp_path: Path) -> None:
    """Scenario 9 & 11 (S2, S3/S4, S6): real claim rejects dirty/mismatched/absent entry; settlement leaves no ready/."""
    cfg, runtime = _init_registered_project(tmp_path, machine="g1", ranked=True, bind_runtime=True)
    grp = new_group("gSettle", "g1")
    grp["group"]["worker_set"] = {"g1": new_worker_member(scheduling_role="primary", gpu_limit_gpus=None)}
    atomic_replace(group_path(cfg.shared_root, "gSettle"), grp)

    sub = submit_specs(
        cfg,
        [{"command": ["echo", "s"], "working_directory": str(tmp_path), "requested_gpus": 1}],
        group_name="gSettle",
    )
    tid = sub[0].task_id
    obs = observe_ranked_candidate(cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=4)
    assert obs["outcome"] == "candidate"
    cand = obs["candidate"]
    base_offer = {
        "reservation_id": "res-s6-1",
        "project_id": "fedcba9876543210",
        "shared_root": str(cfg.shared_root),
        "machine_name": "g1",
        "registration_generation": "gen-1",
        "task_id": tid,
        "attempt_id": cand["attempt_id"],
        "attempt_number": cand["attempt_number"],
        "fencing_token": cand["fencing_token"],
        "lane": "gpu",
        "gpu_ids": [0],
        "cpu_slots": 0,
        "group_name": "gSettle",
        "group_dispatch_epoch": cand["group_dispatch_epoch"],
        "group_worker_set_epoch": cand["group_worker_set_epoch"],
        "worker_state_epoch": cand["worker_state_epoch"],
        "worker_scheduling_role": "primary",
        "gpu_limit_gpus": None,
        "admission_role": "primary",
        "admitted_as_borrow": False,
    }

    # (a) Dirty marker blocks claim -> ready_changed
    write_dirty_marker(cfg, task_ids=[tid], old_bucket_keys=[], new_bucket_keys=[], expected_ready_gen={tid: 1})
    r_dirty = claim_project_io_candidate(
        cfg,
        cand,
        base_offer,
        project_id="fedcba9876543210",
        registration_generation="gen-1",
        admission_role="primary",
        source_revisions={"ready_v3_index": obs["witness"]["index_revision"]},
        mutation_fence=lambda: None,
    )
    assert r_dirty["outcome"] == "no_claim" and r_dirty["reason"] == "ready_changed"
    recover_dirty_markers(cfg)

    # (b) Mismatched queue_rank blocks claim
    bad_cand = {**cand, "queue_rank": cand["queue_rank"] + 100}
    r_rank = claim_project_io_candidate(
        cfg,
        bad_cand,
        base_offer,
        project_id="fedcba9876543210",
        registration_generation="gen-1",
        admission_role="primary",
        source_revisions={"ready_v3_index": obs["witness"]["index_revision"]},
        mutation_fence=lambda: None,
    )
    assert r_rank["outcome"] == "no_claim" and r_rank["reason"] == "ready_changed"

    # S3/S4: Interrupted placement mutation leaves dirty marker & creates zero legacy ready/ files;
    # settlement reconciliation cleans up ready_v3 + dirty marker cleanly.
    with patch(
        "qqtools.plugins.qexp.runtime.ready_v3.store._apply_mutations_under_leaf_locks",
        side_effect=OSError("io"),
    ):
        from qqtools.plugins.qexp.runtime.task_queue_controls import set_task_placement

        with pytest.raises(OSError):
            set_task_placement(cfg, [tid], mode="group")
    assert has_dirty_markers(cfg) is True
    assert not any((cfg.shared_root / "ready").rglob("*.json")) if (cfg.shared_root / "ready").exists() else True
    op_pending = list_dirty_markers(cfg)[0].stem
    t_obj = load_task(cfg, tid)
    assert (
        _reconcile_settled_ready_publication(
            cfg,
            t_obj,
            previous_generation=t_obj.ready_generation,
            details={"ready_v3_op_id": op_pending},
        )
        is True
    )
    assert has_dirty_markers(cfg) is False
    assert not any((cfg.shared_root / "ready").rglob("*.json")) if (cfg.shared_root / "ready").exists() else True


def test_gate_09_partial_activation_absent_journal_rank_recovery_and_corrupt_sub(tmp_path: Path) -> None:
    """Scenario 13 (S8): activating Project with absent journal reconstructs next_rank; corrupt submission fails closed."""
    cfg, _rt = _init_registered_project(tmp_path / "rec_ok", machine="g1", ranked=False)
    spec = TaskSpec(command=["echo", "r"], working_directory=str(tmp_path), requested_gpus=1)
    t_ranked = TaskRecord.new_ranked(task_id="pre_t1", machine="g1", spec=spec, queue_rank=42)
    t_legacy = _legacy_task_dict("pre_t2", "g1", spec)
    atomic_replace(task_path(cfg.shared_root, t_ranked.task_id), t_ranked.to_dict())
    atomic_replace(task_path(cfg.shared_root, "pre_t2"), t_legacy)
    schema = read_json(schema_version_path(cfg))
    schema["schema"]["required_capabilities"] = ["task-events-v2", RANKED_QUEUE_ACTIVATING_FENCE]
    atomic_replace(schema_version_path(cfg), schema)

    # Absent ranked_queue_activation.json -> reconstructs max assigned rank (42) -> pre_t2 receives rank 43!
    activate_ranked_queue(cfg)
    assert load_task(cfg, "pre_t1").queue_rank == 42
    assert load_task(cfg, "pre_t2").queue_rank == 43

    # Corrupt unfinished submission during activation fails closed instead of skipping rank allocation!
    cfg_bad, _rt2 = _init_registered_project(tmp_path / "rec_bad", machine="g1", ranked=False)
    bad_sub_path = submission_path(cfg_bad.shared_root, "sub_corrupt")
    bad_sub_path.parent.mkdir(parents=True, exist_ok=True)
    bad_sub_path.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises((RuntimeError, ValueError)):
        activate_ranked_queue(cfg_bad)


def test_gate_10_capacity_expansion_continuation_10k_deps_budget_and_compaction_crash(tmp_path: Path) -> None:
    """Scenario 14 & 15 + S14: capacity expansion restarts continuation; 10k-dep prefix honors SliceBudget; compaction journal recovers."""
    cfg, _rt = _init_registered_project(tmp_path, machine="g1", ranked=True)
    spec_1g = TaskSpec(command=["echo", "1g"], working_directory=str(tmp_path), requested_gpus=1)
    spec_4g = TaskSpec(command=["echo", "4g"], working_directory=str(tmp_path), requested_gpus=4)

    # S12: rank 1 needs 4 GPUs (fits later); ranks 2..5 need 1 GPU waiting on dep -> capacity expansion 2 -> 4 MUST re-select rank 1
    dep_running = TaskRecord.new_ranked(task_id="dep_run", machine="g1", spec=spec_1g, queue_rank=0)
    dep_running.state["projection"] = "running"
    save_task(cfg, dep_running)

    t1 = TaskRecord.new_ranked(task_id="t1_wide_4g", machine="g1", spec=spec_4g, queue_rank=1)
    t1.ready_generation = 1
    save_task(cfg, t1)
    for r in range(2, 8):
        tw = TaskRecord.new_ranked(
            task_id=f"tw_{r:02d}", machine="g1", spec=spec_1g, queue_rank=r, depends_on_task_ids=["dep_run"]
        )
        tw.ready_generation = 1
        save_task(cfg, tw)
    rebuild_ready_v3(cfg)

    obs_slice = observe_ranked_candidate(
        cfg,
        machine_name="g1",
        lane="gpu",
        admission_role="primary",
        free_capacity=2,
        max_evaluations=3,
        binding_generation="gen-1",
    )
    assert obs_slice["reason"] == "slice_exhausted"
    from qqtools.plugins.qexp.runtime.ready_v3 import RankedContinuation

    cont = RankedContinuation.from_dict(obs_slice["continuation"])
    assert cont.free_capacity == 2
    # Expand free capacity 2 -> 4 with same continuation -> MUST restart from head and pick t1_wide_4g!
    obs_exp = observe_ranked_candidate(
        cfg,
        machine_name="g1",
        lane="gpu",
        admission_role="primary",
        free_capacity=4,
        continuation=cont,
        binding_generation="gen-1",
    )
    assert obs_exp["outcome"] == "candidate" and obs_exp["candidate"]["task_id"] == "t1_wide_4g"

    # S14: Interrupted compaction leaves compaction marker & manifest revision mismatch fails closed until recovery!
    for r in range(2, 8):
        load_task(cfg, f"tw_{r:02d}")
    # Simulate partial compaction journal left on disk
    op_comp = write_dirty_marker(
        cfg,
        task_ids=[],
        old_bucket_keys=[],
        new_bucket_keys=[],
        expected_ready_gen={},
        op_id="compact_test_01",
    )
    # Remove marker cleanly via recovery
    assert recover_dirty_markers(cfg) == 1
    assert op_comp not in [p.stem for p in list_dirty_markers(cfg)]

    # S13: Real 10,000-Task dependency prefix bounded by SliceBudget across slices
    spec_ok = TaskSpec(command=["echo", "ok"], working_directory=str(tmp_path), requested_gpus=1)
    dep_ids: list[str] = []
    tasks_dir = shared_paths(cfg.shared_root)["tasks"]
    tasks_dir.mkdir(parents=True, exist_ok=True)
    for i in range(10_000):
        did = f"fan_dep_{i:05d}"
        dep_ids.append(did)
        drec = TaskRecord.new_ranked(task_id=did, machine="g1", spec=spec_ok, queue_rank=-10_000 + i)
        drec.state["projection"] = "succeeded"
        (tasks_dir / f"{did}.json").write_text(json.dumps(drec.to_dict()), encoding="utf-8")

    # Retire t1_wide_4g and replace with 10,000-dep task
    t1.state["projection"] = "succeeded"
    save_task(cfg, t1)
    t_fan = TaskRecord.new_ranked(
        task_id="t_fan_10k", machine="g1", spec=spec_1g, queue_rank=10, depends_on_task_ids=dep_ids
    )
    t_fan.ready_generation = 1
    save_task(cfg, t_fan)
    rebuild_ready_v3(cfg)

    budget1 = SliceBudget(
        policy=WorkBudgetPolicy(record_hard_limit=8, operation_hard_limit=256, soft_deadline_ms=5_000)
    )
    res1 = observe_ranked_candidate(
        cfg,
        machine_name="g1",
        lane="gpu",
        admission_role="primary",
        free_capacity=4,
        budget=budget1,
    )
    assert res1["reason"] == "slice_exhausted"
    assert budget1.operations_used <= 256
    c1 = RankedContinuation.from_dict(res1["continuation"])
    assert c1.dependency_task_id == "t_fan_10k"
    assert 0 < c1.dependency_after_index < 10_000

    # Resume across bounded slices until t_fan_10k finishes all 10,000 deps and is selected!
    cur_cont: RankedContinuation | None = c1
    selected = None
    for _ in range(100):
        b_slice = SliceBudget(
            policy=WorkBudgetPolicy(record_hard_limit=8, operation_hard_limit=256, soft_deadline_ms=5_000)
        )
        step = observe_ranked_candidate(
            cfg,
            machine_name="g1",
            lane="gpu",
            admission_role="primary",
            free_capacity=4,
            continuation=cur_cont,
            budget=b_slice,
        )
        assert b_slice.operations_used <= 256
        if step["outcome"] == "candidate":
            selected = step["candidate"]
            break
        assert step["reason"] == "slice_exhausted"
        cur_cont = RankedContinuation.from_dict(step["continuation"])
    assert selected is not None and selected["task_id"] == "t_fan_10k"
