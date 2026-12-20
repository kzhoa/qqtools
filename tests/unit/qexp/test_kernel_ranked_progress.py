"""Unit tests for RankedV1QueueProvider bounded traversal, oracle equivalence, and continuation invalidation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.domain.policies import group_worker_allows
from qqtools.plugins.qexp.queue_providers.ranked_v1.provider import RankedV1QueueProvider
from qqtools.plugins.qexp.runtime.admission_contexts import ProjectReadContext
from qqtools.plugins.qexp.runtime.dependencies import dependency_gate
from qqtools.plugins.qexp.runtime.group_namespace import read_group
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.placement import task_gather_blocks_machine, task_machine_matches
from qqtools.plugins.qexp.runtime.project_activation import publish_project_activation
from qqtools.plugins.qexp.runtime.queue_contracts import (
    BudgetExhausted,
    Exhausted,
    MachineView,
    NoFreeCapacity,
    QueueProviderProtocol,
    RepairRequired,
    RepairScope,
    Selected,
    SelectionContext,
    SliceBudget,
    Unresolved,
)
from qqtools.plugins.qexp.runtime.ready_v3 import (
    BucketAddress,
    BucketEntry,
    BucketMutation,
    MatchedBucket,
    RankedContinuation,
    apply_batch_ready_v3_mutations,
    ready_v3_state_path,
)
from qqtools.plugins.qexp.runtime.ready_v3.layout import COMPACTION_DEAD_THRESHOLD
from qqtools.plugins.qexp.runtime.ready_v3.traversal import _trim_continuation_to_budget
from qqtools.plugins.qexp.runtime.records import TaskRecord
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import submit_specs


def _make_project(tmp_path: Path, machine: str = "g1") -> RootConfig:
    project_root = (tmp_path / "proj").resolve()
    project_root.mkdir(parents=True, exist_ok=True)
    return init_shared_root(project_root / ".qexp", machine, runtime_root=(tmp_path / "rt").resolve())


def _full_scan_oracle_select(
    cfg: RootConfig,
    *,
    machine_name: str,
    lane: str,
    admission_role: str,
    free_capacity: int,
    group_gpu_usage: dict[str, int] | None = None,
) -> str | None:
    """Independent full-scan oracle reading tasks/*.json directly."""
    usage = group_gpu_usage or {}
    tasks_dir = shared_paths(cfg.shared_root)["tasks"]
    candidates: list[tuple[int, str]] = []
    for path in sorted(tasks_dir.glob("*.json")):
        task = TaskRecord.from_dict(read_json(path))
        if not task.is_ranked_queue:
            continue
        if task.state.get("projection") != "queued" or task.claim_control.get("active_claim") is not None:
            continue
        if task.control.get("cancellation_requested_at") is not None or task.is_paused:
            continue
        if (lane == "cpu") != task.spec.is_cpu_only:
            continue
        req = (task.spec.requested_cpus or 0) if lane == "cpu" else task.spec.requested_gpus
        if req > free_capacity:
            continue
        if task_gather_blocks_machine(task, machine_name) or not task_machine_matches(task, machine_name):
            continue
        if task.group_name is None:
            if admission_role != "primary":
                continue
        else:
            gdoc = read_group(cfg.shared_root, task.group_name)
            group = gdoc["group"]
            if group.get("dispatch_state") != "active":
                continue
            if not group_worker_allows(group, task, machine_name):
                continue
            worker = group["worker_set"].get(machine_name)
            if worker is None or worker.get("state") != "active" or worker.get("scheduling_role") != admission_role:
                continue
            if lane == "gpu" and worker.get("gpu_limit_gpus") is not None:
                if req > int(worker["gpu_limit_gpus"]) - usage.get(task.group_name, 0):
                    continue
        if not dependency_gate(cfg, task).is_ready:
            continue
        candidates.append((int(task.queue_rank or 0), task.task_id))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][1]


def test_ranked_v1_provider_implements_protocol() -> None:
    provider = RankedV1QueueProvider()
    assert provider.provider_name == "ranked_v1"
    assert isinstance(provider, QueueProviderProtocol)


def test_bounded_slice_selection_matches_full_scan_oracle_across_wide_and_dep_queues(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path, machine="g1")
    provider = RankedV1QueueProvider()
    read_ctx = ProjectReadContext(config=cfg)
    machine_view = MachineView(machine_name="g1", visible_gpus=(0, 1), unreserved_gpu_capacity=2)

    # 1. Wide task (4 GPUs) that does not fit free_capacity=2, acting as dependency blocker.
    blocker = submit_specs(
        cfg,
        [{"command": ["echo", "blocker"], "working_directory": str(cfg.project_root), "requested_gpus": 4}],
    )[0]

    # 2. Multi-owner dependency-waiting tasks across >1 page in primary group + second group.
    submit_specs(
        cfg,
        [
            {
                "command": ["echo", f"dep-{i}"],
                "working_directory": str(cfg.project_root),
                "requested_gpus": 1,
                "depends_on_task_ids": [blocker.task_id],
            }
            for i in range(60)
        ],
        group_name="grp-alpha",
        worker_set={"g1": {"scheduling_role": "primary", "gpu_limit_gpus": 2}},
    )
    submit_specs(
        cfg,
        [
            {
                "command": ["echo", f"beta-{i}"],
                "working_directory": str(cfg.project_root),
                "requested_gpus": 2,
                "depends_on_task_ids": [blocker.task_id],
            }
            for i in range(15)
        ],
        group_name="grp-beta",
        worker_set={"g1": {"scheduling_role": "primary", "gpu_limit_gpus": 4}},
    )

    # 3. Runnable task at the back.
    winner = submit_specs(
        cfg,
        [{"command": ["echo", "winner"], "working_directory": str(cfg.project_root), "requested_gpus": 2}],
    )[0]

    expected_task_id = _full_scan_oracle_select(
        cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=2
    )
    assert expected_task_id == winner.task_id

    sel_ctx = SelectionContext(
        machine_name="g1",
        lane="gpu",
        admission_role="primary",
        binding_generation="gen-1",
        free_capacity=2,
        slice_budget=SliceBudget(max_buckets=8, max_pages=4, max_entries=12, max_bytes=8192),
    )

    continuation = None
    seen_cursors: list[tuple[int, str]] = []
    saw_budget_exhausted = False
    selected_task_id: str | None = None

    for _ in range(32):
        res = provider.select_next(read_ctx, sel_ctx, machine_view, continuation=continuation)
        if isinstance(res.outcome, BudgetExhausted):
            saw_budget_exhausted = True
            cont = res.outcome.next_continuation
            encoded_len = len(json.dumps(dict(cont), sort_keys=True, separators=(",", ":")).encode("utf-8"))
            assert encoded_len < 65536
            assert encoded_len <= 8192
            cursor = (int(cont["after_rank"]), str(cont["after_task_id"]))
            if seen_cursors:
                assert cursor > seen_cursors[-1]
            seen_cursors.append(cursor)
            continuation = cont
            continue
        if isinstance(res.outcome, Selected):
            selected_task_id = res.outcome.candidate.task_id
            assert res.outcome.queue_evidence["kind"] == "ready_v3_bucket_entry"
            break
        raise AssertionError(f"Unexpected outcome: {res.outcome!r}")

    assert saw_budget_exhausted is True
    assert selected_task_id == expected_task_id


def test_continuation_invalidated_on_group_activation_binding_and_capacity_changes(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path, machine="g1")
    provider = RankedV1QueueProvider()
    read_ctx = ProjectReadContext(config=cfg)
    machine_view = MachineView(machine_name="g1", visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=2)

    blocker = submit_specs(
        cfg,
        [{"command": ["echo", "blocker"], "working_directory": str(cfg.project_root), "requested_gpus": 4}],
    )[0]
    grp_tasks = submit_specs(
        cfg,
        [
            {
                "command": ["echo", f"g-{i}"],
                "working_directory": str(cfg.project_root),
                "requested_gpus": 1,
                "depends_on_task_ids": [blocker.task_id],
            }
            for i in range(10)
        ],
        group_name="grp-inv",
        worker_set={"g1": {"scheduling_role": "primary", "gpu_limit_gpus": 4}},
    )
    standalone_tail = submit_specs(
        cfg,
        [{"command": ["echo", "tail"], "working_directory": str(cfg.project_root), "requested_gpus": 1}],
    )[0]

    sel_ctx = SelectionContext(
        machine_name="g1",
        lane="gpu",
        admission_role="primary",
        binding_generation="gen-1",
        free_capacity=2,
        slice_budget=SliceBudget(max_buckets=8, max_pages=4, max_entries=3, max_bytes=8192),
    )

    first = provider.select_next(read_ctx, sel_ctx, machine_view)
    assert isinstance(first.outcome, BudgetExhausted)
    cont = first.outcome.next_continuation

    # 1. Binding generation change invalidates continuation -> restarts from rank 1.
    res_binding = provider.select_next(
        read_ctx,
        SelectionContext(
            machine_name="g1",
            lane="gpu",
            admission_role="primary",
            binding_generation="gen-2",
            free_capacity=2,
            slice_budget=SliceBudget(max_entries=3),
        ),
        machine_view,
        continuation=cont,
    )
    assert isinstance(res_binding.outcome, BudgetExhausted)
    assert int(res_binding.outcome.next_continuation["after_rank"]) <= int(cont["after_rank"])

    # 2. Free capacity increase invalidates continuation (wider task might now fit).
    res_cap = provider.select_next(
        read_ctx,
        SelectionContext(
            machine_name="g1",
            lane="gpu",
            admission_role="primary",
            binding_generation="gen-1",
            free_capacity=4,
            slice_budget=SliceBudget(max_entries=3),
        ),
        MachineView(machine_name="g1", visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4),
        continuation=cont,
    )
    assert isinstance(res_cap.outcome, Selected)
    assert res_cap.outcome.candidate.task_id == blocker.task_id

    # 3. Activation sequence bump invalidates continuation.
    publish_project_activation(cfg, "test_invalidation")
    res_act = provider.select_next(read_ctx, sel_ctx, machine_view, continuation=cont)
    assert isinstance(res_act.outcome, BudgetExhausted)
    assert int(res_act.outcome.next_continuation["after_rank"]) <= int(cont["after_rank"])

    # 4. Group dispatch_state change invalidates continuation & witness.
    gdoc = read_group(cfg.shared_root, "grp-inv")
    gdoc["group"]["dispatch_state"] = "paused"
    gdoc["group"]["dispatch_epoch"] = int(gdoc["group"]["dispatch_epoch"]) + 1
    gdoc["meta"]["revision"] = int(gdoc["meta"]["revision"]) + 1
    atomic_replace(shared_paths(cfg.shared_root)["groups"] / "grp-inv.json", gdoc)
    res_grp = provider.select_next(
        read_ctx,
        SelectionContext(
            machine_name="g1",
            lane="gpu",
            admission_role="primary",
            binding_generation="gen-1",
            free_capacity=2,
            slice_budget=SliceBudget(max_entries=64),
        ),
        machine_view,
        continuation=res_act.outcome.next_continuation,
    )
    assert isinstance(res_grp.outcome, Selected)
    assert res_grp.outcome.candidate.task_id == standalone_tail.task_id
    assert grp_tasks[0].task_id != standalone_tail.task_id


def test_unresolved_and_budget_exhausted_never_collapse_and_compaction_hint_is_orthogonal(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path, machine="g1")
    provider = RankedV1QueueProvider()
    read_ctx = ProjectReadContext(config=cfg)
    machine_view = MachineView(machine_name="g1", visible_gpus=(0,), unreserved_gpu_capacity=1)

    # Stale machine_view returns Unresolved with witness=None (never Exhausted).
    stale_res = provider.select_next(
        read_ctx,
        SelectionContext(
            machine_name="g1", lane="gpu", admission_role="primary", binding_generation="g1", free_capacity=1
        ),
        MachineView(machine_name="g1", is_stale=True),
    )
    assert isinstance(stale_res.outcome, Unresolved)
    assert stale_res.witness is None

    # Zero free capacity returns NoFreeCapacity.
    no_cap = provider.select_next(
        read_ctx,
        SelectionContext(
            machine_name="g1", lane="gpu", admission_role="primary", binding_generation="g1", free_capacity=0
        ),
        machine_view,
    )
    assert isinstance(no_cap.outcome, NoFreeCapacity)

    # Inject > COMPACTION_DEAD_THRESHOLD stale entries ahead of a runnable task.
    addr = BucketAddress(owner_key="machine.g1", eligibility_key="pin.g1", lane="gpu", width=1)
    stale_count = COMPACTION_DEAD_THRESHOLD + 2
    apply_batch_ready_v3_mutations(
        cfg,
        [
            BucketMutation(
                task_id=f"ghost_{i:03d}",
                old_bucket_key=None,
                new_bucket=addr,
                new_entry=BucketEntry(queue_rank=-stale_count + i - 1, task_id=f"ghost_{i:03d}", ready_gen=1),
            )
            for i in range(1, stale_count + 1)
        ],
    )
    live_task = submit_specs(
        cfg,
        [{"command": ["echo", "live"], "working_directory": str(cfg.project_root), "requested_gpus": 1}],
    )[0]

    # Small slice hits BudgetExhausted with orthogonal compaction_needed hint once threshold is crossed.
    budget_res = provider.select_next(
        read_ctx,
        SelectionContext(
            machine_name="g1",
            lane="gpu",
            admission_role="primary",
            binding_generation="g1",
            free_capacity=1,
            slice_budget=SliceBudget(max_entries=stale_count),
        ),
        machine_view,
    )
    assert isinstance(budget_res.outcome, BudgetExhausted)
    assert not isinstance(budget_res.outcome, Exhausted)
    assert budget_res.maintenance_hint == {"compaction_needed": True}
    assert budget_res.witness is not None and budget_res.witness.get("compaction_needed") is True

    # Full slice selects live_task AND preserves orthogonal compaction_needed hint.
    sel_res = provider.select_next(
        read_ctx,
        SelectionContext(
            machine_name="g1",
            lane="gpu",
            admission_role="primary",
            binding_generation="g1",
            free_capacity=1,
            slice_budget=SliceBudget(max_entries=64),
        ),
        machine_view,
    )
    assert isinstance(sel_res.outcome, Selected)
    assert sel_res.outcome.candidate.task_id == live_task.task_id
    assert sel_res.maintenance_hint == {"compaction_needed": True}
    assert sel_res.witness is not None and sel_res.witness.get("compaction_needed") is True

    # Missing ready_v3 state returns RepairRequired(INDEX_REBUILD).
    ready_v3_state_path(cfg.shared_root).unlink()
    rep_res = provider.select_next(
        read_ctx,
        SelectionContext(
            machine_name="g1", lane="gpu", admission_role="primary", binding_generation="g1", free_capacity=1
        ),
        machine_view,
    )
    assert isinstance(rep_res.outcome, RepairRequired)
    assert rep_res.outcome.scope == RepairScope.INDEX_REBUILD


def test_trim_continuation_to_budget_preserves_cursor_under_byte_limit() -> None:
    buckets = tuple(
        MatchedBucket(
            owner_key=f"group.grp-{i:03d}",
            bucket_name="pool.gpu.1",
            bucket_key=f"group.grp-{i:03d}/pool.gpu.1",
            eligibility_key="pool",
            lane="gpu",
            width=1,
            revision=1,
            page_count=2,
            entry_count=100,
            group_name=f"grp-{i:03d}",
            page_bounds=((1, "t1", 50, "t50", 50), (51, "t51", 100, "t100", 50)),
        )
        for i in range(40)
    )
    cont = RankedContinuation(
        index_revision=10,
        rebuild_generation=1,
        activation_epoch="ep-1",
        activation_sequence=2,
        after_rank=42,
        after_task_id="task-42",
        groups_digest="abcd1234",
        discovery_done=True,
        discovered_buckets=buckets,
        resolved_heads={b.bucket_key: (0, 10, 43, "task-43") for b in buckets},
        cursor_active=True,
    )
    trimmed = _trim_continuation_to_budget(cont, max_bytes=2048)
    encoded = json.dumps(trimmed.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert len(encoded) <= 2048
    assert trimmed.after_rank == 42
    assert trimmed.after_task_id == "task-42"
    assert trimmed.cursor_active is True
    assert trimmed.discovery_done is True
    assert 0 < len(trimmed.discovered_buckets) < len(buckets)
    assert trimmed.discovery_truncated_rank is not None


def test_trim_continuation_to_budget_bounds_mid_discovery_continuation() -> None:
    from qqtools.plugins.qexp.runtime.ready_v3.traversal import _continuation_encoded_size

    buckets = tuple(
        MatchedBucket(
            owner_key=f"group.grp-{i:03d}",
            bucket_name="pool.gpu.1",
            bucket_key=f"group.grp-{i:03d}/pool.gpu.1",
            eligibility_key="pool",
            lane="gpu",
            width=1,
            revision=1,
            page_count=2,
            entry_count=100,
            group_name=f"grp-{i:03d}",
            page_bounds=((1, "t1", 50, "t50", 50),),
        )
        for i in range(40)
    )
    cont = RankedContinuation(
        index_revision=10,
        rebuild_generation=1,
        activation_epoch="ep-1",
        activation_sequence=2,
        after_rank=42,
        after_task_id="task-42",
        groups_digest="abcd1234",
        discovery_done=False,
        discovery_after_owner="group.grp-039",
        discovered_buckets=buckets,
        resolved_heads={b.bucket_key: (0, 10, 43, "task-43") for b in buckets},
        cursor_active=True,
    )
    trimmed = _trim_continuation_to_budget(cont, max_bytes=2048)
    assert _continuation_encoded_size(trimmed) <= 2048
    assert trimmed.after_rank == 42
    assert trimmed.after_task_id == "task-42"
    assert trimmed.cursor_active is True
    assert trimmed.discovery_done is False
    assert trimmed.discovery_after_owner == "group.grp-039"
    assert 0 < len(trimmed.discovered_buckets) < len(buckets)
    assert trimmed.discovery_truncated_rank is not None


def test_scheduler_ops_forward_work_budget_and_64_entry_observe_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp.agent.project_io.handlers import scheduler_ops
    from qqtools.plugins.qexp.agent.project_io.protocol import PROJECT_IO_PROTOCOL_VERSION, ProjectIORequest
    from qqtools.plugins.qexp.queue_providers.ranked_v1 import provider as provider_mod
    from qqtools.plugins.qexp.runtime.work_budget import SliceBudget as WorkSliceBudget

    cfg = _make_project(tmp_path, machine="g1")
    read_ctx = ProjectReadContext(config=cfg)
    provider = RankedV1QueueProvider()
    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()

    def _make_req(op_kind: str, params: dict[str, object], req_id: str) -> ProjectIORequest:
        return ProjectIORequest(
            protocol_version=PROJECT_IO_PROTOCOL_VERSION,
            runtime_id="a" * 64,
            executor_epoch="b" * 32,
            request_id=req_id,
            operation_kind=op_kind,
            project_id="proj-1",
            canonical_shared_root=str(cfg.shared_root),
            registration_generation="gen-1",
            registry_revision=0,
            source_revisions={},
            provisional_offer_id=None,
            prepared_at="2026-12-14T00:00:00Z",
            parameters=params,
        )

    seen_select_budgets: list[tuple[int, WorkSliceBudget | None]] = []
    orig_observe_raw = provider_mod.observe_ranked_candidate_raw

    def _spy_observe_raw(*args, **kwargs):
        seen_select_budgets.append((kwargs["max_evaluations"], kwargs.get("budget")))
        return orig_observe_raw(*args, **kwargs)

    monkeypatch.setattr(provider_mod, "observe_ranked_candidate_raw", _spy_observe_raw)

    obs_req = _make_req(
        "scheduler_observe",
        {"machine_name": "g1", "lane": "gpu", "admission_role": "primary", "free_capacity": 1},
        "1" * 32,
    )
    scheduler_ops._scheduler_observe(obs_req, runtime_root)
    assert len(seen_select_budgets) == 1
    max_evals, forwarded_obs_budget = seen_select_budgets[0]
    assert max_evals == 64
    assert isinstance(forwarded_obs_budget, WorkSliceBudget)
    assert forwarded_obs_budget.policy.soft_deadline_ms == 50
    assert forwarded_obs_budget.policy.operation_hard_limit == 256

    seen_probe_budgets: list[WorkSliceBudget | None] = []
    orig_primary_raw = provider_mod.probe_ranked_primary_demand_raw
    orig_quiescence_raw = provider_mod.probe_ranked_quiescence_raw

    def _spy_primary_raw(*args, **kwargs):
        seen_probe_budgets.append(kwargs.get("budget"))
        return orig_primary_raw(*args, **kwargs)

    def _spy_quiescence_raw(*args, **kwargs):
        seen_probe_budgets.append(kwargs.get("budget"))
        return orig_quiescence_raw(*args, **kwargs)

    monkeypatch.setattr(provider_mod, "probe_ranked_primary_demand_raw", _spy_primary_raw)
    monkeypatch.setattr(provider_mod, "probe_ranked_quiescence_raw", _spy_quiescence_raw)

    primary_req = _make_req(
        "scheduler_primary_probe",
        {
            "machine_name": "g1",
            "lane": "gpu",
            "round_id": "c" * 32,
            "phase": "scan",
            "capacity_digest": "d" * 64,
            "visible_capacity": 1,
            "free_capacity": 1,
            "group_gpu_usage": {},
            "probe_state": None,
        },
        "2" * 32,
    )
    scheduler_ops._scheduler_primary_probe(primary_req, runtime_root)

    quiescence_req = _make_req(
        "scheduler_quiescence_probe",
        {"machine_name": "g1", "probe_state": {"scheduling_model": "ranked_queue_v1", "continuation": None}},
        "3" * 32,
    )
    scheduler_ops._scheduler_quiescence_probe(quiescence_req, runtime_root)

    assert len(seen_probe_budgets) == 2
    for b in seen_probe_budgets:
        assert isinstance(b, WorkSliceBudget)
        assert b.policy.soft_deadline_ms == 500
        assert b.policy.operation_hard_limit == 256

    # Verify exhausted WorkSliceBudget is actually enforced in all three provider methods.
    exhausted_budget = WorkSliceBudget()
    exhausted_budget.operations_used = exhausted_budget.policy.operation_hard_limit
    machine_view = MachineView(machine_name="g1", visible_gpus=(0,), unreserved_gpu_capacity=1)

    sel_res = provider.select_next(
        read_ctx,
        SelectionContext(
            machine_name="g1",
            lane="gpu",
            admission_role="primary",
            binding_generation="gen-1",
            free_capacity=1,
            work_budget=exhausted_budget,
        ),
        machine_view,
    )
    assert isinstance(sel_res.outcome, BudgetExhausted)

    prim_res = provider.probe_primary_demand(read_ctx, machine_view, 1, "gpu", work_budget=exhausted_budget)
    assert prim_res.has_primary_demand is False
    assert prim_res.reason == "slice_exhausted"

    quiesc_res = provider.probe_quiescence(
        read_ctx, machine_view, 1, "scheduler_quiescence_probe", work_budget=exhausted_budget
    )
    assert quiesc_res.scheduling_readiness == "pending"


def test_bounded_first_fit_scan_reuses_owners_and_phase1_group_cache_per_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase 1 populates group_cache and owners_doc is reused by Phase 2; Phase 4 still re-reads disk."""
    from qqtools.plugins.qexp.queue_providers.ranked_v1 import provider as provider_mod
    from qqtools.plugins.qexp.runtime import group_namespace
    from qqtools.plugins.qexp.runtime.ready_v3 import traversal

    cfg = _make_project(tmp_path, machine="g1")
    blocker = submit_specs(
        cfg,
        [{"command": ["echo", "block"], "working_directory": str(cfg.project_root), "requested_gpus": 4}],
    )[0]
    group_names = [f"grp-cache-{i}" for i in range(5)]
    for gname in group_names:
        submit_specs(
            cfg,
            [
                {
                    "command": ["echo", gname],
                    "working_directory": str(cfg.project_root),
                    "requested_gpus": 1,
                    "depends_on_task_ids": [blocker.task_id],
                }
            ],
            group_name=gname,
            worker_set={"g1": {"scheduling_role": "primary", "gpu_limit_gpus": 4}},
        )

    owners_reads = 0
    group_reads: list[str] = []
    real_read_owners = traversal.read_ready_v3_owners
    real_read_group = group_namespace.read_group

    def counting_read_owners(*args, **kwargs):
        nonlocal owners_reads
        owners_reads += 1
        return real_read_owners(*args, **kwargs)

    def counting_read_group(shared_root, group_name, **kwargs):
        group_reads.append(group_name)
        return real_read_group(shared_root, group_name, **kwargs)

    monkeypatch.setattr(traversal, "read_ready_v3_owners", counting_read_owners)
    monkeypatch.setattr(group_namespace, "read_group", counting_read_group)
    monkeypatch.setattr(provider_mod, "read_group", counting_read_group)

    # Slice that stops before exhaustion (max_evaluations=2): only Phase 1 reads groups (once each),
    # Phase 2 & Phase 3 reuse group_cache and owners_doc without re-reading disk.
    sliced = provider_mod.observe_ranked_candidate_raw(
        cfg,
        machine_name="g1",
        lane="gpu",
        admission_role="primary",
        free_capacity=1,
        max_evaluations=2,
        read_group_fn=counting_read_group,
    )
    assert sliced["reason"] == "slice_exhausted"
    assert owners_reads == 1
    assert sorted(group_reads) == sorted(group_names)

    # Full scan reaching exhaustion: Phase 1 reads owners+groups once, Phase 2/3 reuse cache,
    # and Phase 4 post-witness re-reads owners+groups once from disk (2x total, never 3x).
    owners_reads = 0
    group_reads.clear()
    exhausted = provider_mod.observe_ranked_candidate_raw(
        cfg,
        machine_name="g1",
        lane="gpu",
        admission_role="primary",
        free_capacity=1,
        max_evaluations=64,
        read_group_fn=counting_read_group,
    )
    assert exhausted["reason"] == "no_candidate"
    assert owners_reads == 2
    assert len(group_reads) == 2 * len(group_names)

    # Pre-populated stale group_cache (e.g. from pre-scan gather resolution) must never
    # bypass Phase 1 fresh disk reads; Phase 1 overwrites stale entries with current state.
    stale_cache = {
        group_names[0]: {
            "meta": {"revision": 999},
            "group": {
                "name": group_names[0],
                "dispatch_state": "paused",
                "dispatch_epoch": 999,
                "worker_set_epoch": 999,
                "worker_set": {},
            },
        }
    }
    group_reads.clear()
    fresh_scan = traversal.bounded_first_fit_scan(
        cfg,
        machine_name="g1",
        lane="gpu",
        max_width=1,
        evaluator=lambda _b, _e: "skip",
        max_evaluations=1,
        group_cache=stale_cache,
    )
    assert fresh_scan["status"] in {"budget_reached", "exhausted"}
    assert group_names[0] in group_reads
    assert stale_cache[group_names[0]]["group"]["dispatch_state"] == "active"
