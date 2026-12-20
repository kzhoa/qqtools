"""Foundation Card F0: 64 KiB full-envelope serialized round-trip feasibility proof."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.project_io.handlers import scheduler_ops
from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import _scheduler_observe
from qqtools.plugins.qexp.agent.project_io.protocol.records import (
    PROJECT_IO_MAX_RECORD_BYTES,
    PROJECT_IO_PROTOCOL_VERSION,
    ProjectIORequest,
    ProjectIOResult,
)
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import shared_paths
from qqtools.plugins.qexp.runtime.attempt_logs import initialize_empty_log_inventory
from qqtools.plugins.qexp.runtime.project_format import project_id as compute_project_id
from qqtools.plugins.qexp.runtime.ready_v3 import read_owner_manifest
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.runtime.work_budget import SliceBudget, WorkBudgetPolicy


def _setup_ranked_project_and_executor(
    tmp_path: Path, machine: str = "g1"
) -> tuple[RootConfig, MachineRuntime, ProjectIOExecutor, object, str]:
    project_root = (tmp_path / "proj").resolve()
    shared_root = project_root / ".qexp"
    runtime_root = (tmp_path / f"runtime-{machine}").resolve()
    runtime = MachineRuntime(runtime_root)
    initialize_machine(runtime, machine)
    cfg = init_shared_root(shared_root, machine, runtime_root=runtime_root)
    proj_id = compute_project_id(cfg.shared_root)
    initialize_empty_log_inventory(cfg.shared_root, proj_id)
    atomic_replace(
        shared_paths(cfg.shared_root)["machines"] / f"{machine}.json",
        {
            "machine": {
                "machine_name": machine,
                "project_id": proj_id,
                "shared_root": str(cfg.shared_root),
                "agent_runtime": "machine",
                "runtime_root": str(runtime_root),
                "visible_gpu_ids": [0, 1, 2, 3],
            }
        },
    )
    binding = runtime.add_binding(cfg.shared_root, machine)
    executor = ProjectIOExecutor(runtime)
    epoch = executor.begin_epoch()
    return cfg, runtime, executor, binding, epoch


def _populate_multi_owner_multi_page_project(cfg: RootConfig) -> str:
    # Submit a blocker task (4 GPUs, unschedulable when free_capacity=1) so dependent
    # 1-GPU tasks remain in ready_v3 buckets and must be evaluated slice-by-slice.
    blocker = submit_specs(
        cfg,
        [
            {
                "command": ["echo", "blocker"],
                "working_directory": str(cfg.project_root),
                "requested_gpus": 4,
            }
        ],
    )[0]

    # Build a realistic multi-owner, multi-page ranked-queue-v1 project with long IDs.
    # Primary owner group has >512 tasks (530) -> multi-page bucket; all depend on blocker.
    long_primary_group = "grp-primary-multipage-" + ("a" * 24)
    primary_specs = [
        {
            "command": ["echo", f"mp-{i}"],
            "working_directory": str(cfg.project_root),
            "requested_gpus": 1,
            "depends_on_task_ids": [blocker.task_id],
        }
        for i in range(530)
    ]
    submit_specs(
        cfg,
        primary_specs,
        group_name=long_primary_group,
        worker_set={"g1": {"scheduling_role": "primary", "gpu_limit_gpus": 4}},
    )

    # Verify the primary owner bucket actually spans multiple pages (>1 page).
    primary_manifest = read_owner_manifest(cfg.shared_root, f"group.{long_primary_group}")
    bucket_meta = next(iter(primary_manifest["buckets"].values()))
    assert bucket_meta["page_count"] >= 2

    # Add 12 additional owners (groups) with long group IDs, also 1-GPU & dependency-waiting.
    for g_idx in range(12):
        g_name = f"grp-owner-{g_idx:02d}-" + ("b" * 24)
        g_specs = [
            {
                "command": ["echo", f"g{g_idx}-{t_idx}"],
                "working_directory": str(cfg.project_root),
                "requested_gpus": 1,
                "depends_on_task_ids": [blocker.task_id],
            }
            for t_idx in range(8)
        ]
        submit_specs(
            cfg,
            g_specs,
            group_name=g_name,
            worker_set={"g1": {"scheduling_role": "primary", "gpu_limit_gpus": 4}},
        )

    # Add one final schedulable 1-GPU task at the back so traversal terminates with candidate_ready.
    tail_res = submit_specs(
        cfg,
        [
            {
                "command": ["echo", "ready"],
                "working_directory": str(cfg.project_root),
                "requested_gpus": 1,
            }
        ],
    )
    return tail_res[0].task_id


def _continuation_fingerprint(cont: object) -> str:
    def _thaw(value: object) -> object:
        if isinstance(value, (dict, type(cont))):
            return {str(k): _thaw(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_thaw(v) for v in value]
        return value

    return json.dumps(_thaw(cont), sort_keys=True, separators=(",", ":"))


def _assert_continuation_advances(
    prev_cont: dict[str, object],
    next_cont: dict[str, object],
    *,
    seen_fingerprints: set[str],
    step: int,
) -> bool:
    """Assert monotonic cursor/sub-phase progress; return True when sub-phase advanced at equal cursor."""
    fingerprint = _continuation_fingerprint(next_cont)
    assert fingerprint not in seen_fingerprints, f"repeated continuation state at step={step}: {next_cont}"
    seen_fingerprints.add(fingerprint)

    prev_cursor = (int(prev_cont["after_rank"]), str(prev_cont["after_task_id"]))
    next_cursor = (int(next_cont["after_rank"]), str(next_cont["after_task_id"]))
    assert next_cursor >= prev_cursor, f"regressed cursor at step={step}: {prev_cursor} -> {next_cursor}"
    if next_cursor > prev_cursor:
        return False

    # Same (after_rank, after_task_id) is valid when a resumable sub-phase advances
    # (pre/post witness, owner discovery, dependency scan, or bucket head resolution).
    phase_advanced = (
        (next_cont.get("witness_phase"), next_cont.get("witness_after_owner"))
        != (prev_cont.get("witness_phase"), prev_cont.get("witness_after_owner"))
        or (bool(next_cont.get("discovery_done")), next_cont.get("discovery_after_owner"))
        != (bool(prev_cont.get("discovery_done")), prev_cont.get("discovery_after_owner"))
        or (next_cont.get("dependency_task_id"), int(next_cont.get("dependency_after_index") or 0))
        != (prev_cont.get("dependency_task_id"), int(prev_cont.get("dependency_after_index") or 0))
        or next_cont.get("resolved_heads") != prev_cont.get("resolved_heads")
    )
    assert phase_advanced, (
        f"stalled continuation without cursor or sub-phase progress at step={step}: {prev_cont} -> {next_cont}"
    )
    return True


def _run_observe_slices(
    *,
    runtime: MachineRuntime,
    executor: ProjectIOExecutor,
    binding: object,
    epoch: str,
    tail_task_id: str,
    max_steps: int,
) -> tuple[list[str], list[int], int]:
    continuation: dict[str, object] | None = None
    seen_fingerprints: set[str] = set()
    frame_sizes: list[int] = []
    slice_reasons: list[str] = []
    subphase_only_steps = 0

    for step in range(max_steps):
        params: dict[str, object] = {
            "machine_name": "g1",
            "lane": "gpu",
            "admission_role": "primary",
            "free_capacity": 1,
        }
        if continuation is not None:
            params["ranked_continuation"] = continuation

        req = ProjectIORequest(
            protocol_version=PROJECT_IO_PROTOCOL_VERSION,
            runtime_id=executor.runtime_id,
            executor_epoch=epoch,
            request_id=uuid.uuid4().hex,
            operation_kind="scheduler_observe",
            project_id=binding.project_id,
            canonical_shared_root=str(binding.shared_root),
            registration_generation=binding.registration_generation,
            registry_revision=0,
            source_revisions={},
            provisional_offer_id=None,
            prepared_at=utc_now(),
            parameters=params,
        )
        evidence = _scheduler_observe(req, runtime.root)
        result = ProjectIOResult(
            request=req,
            status="completed",
            reason_code=None,
            completed_at=utc_now(),
            evidence=evidence,
        )
        encoded_bytes = json.dumps(
            result.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        frame_bytes = len(encoded_bytes)
        frame_sizes.append(frame_bytes)
        assert frame_bytes < PROJECT_IO_MAX_RECORD_BYTES, (
            f"step={step} full ProjectIOResult envelope exceeded 64 KiB: {frame_bytes} bytes"
        )

        decoded = ProjectIOResult.from_dict(json.loads(encoded_bytes.decode("utf-8")))
        reason = decoded.evidence["reason"]
        slice_reasons.append(reason)

        if reason == "candidate_ready":
            assert decoded.evidence["candidate"]["task_id"] == tail_task_id
            break
        assert reason == "slice_exhausted", f"unexpected observation reason={reason!r} at step={step}"
        next_cont = decoded.evidence["continuation"]
        assert next_cont is not None
        if continuation is not None:
            if _assert_continuation_advances(continuation, next_cont, seen_fingerprints=seen_fingerprints, step=step):
                subphase_only_steps += 1
        else:
            seen_fingerprints.add(_continuation_fingerprint(next_cont))
        continuation = next_cont
    else:
        raise AssertionError(f"scheduler_observe did not finish within {max_steps} slices: reasons={slice_reasons}")

    return slice_reasons, frame_sizes, subphase_only_steps


def test_multi_owner_multi_page_scheduler_observe_full_envelope_under_64kib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, runtime, executor, binding, epoch = _setup_ranked_project_and_executor(tmp_path)
    # Decouple deterministic record/op-limit pagination from host wall-clock jitter.
    deterministic_policy = WorkBudgetPolicy(soft_deadline_ms=10_000)
    monkeypatch.setattr(scheduler_ops, "SliceBudget", lambda *a, **kw: SliceBudget(deterministic_policy))
    try:
        tail_task_id = _populate_multi_owner_multi_page_project(cfg)
        slice_reasons, frame_sizes, _ = _run_observe_slices(
            runtime=runtime,
            executor=executor,
            binding=binding,
            epoch=epoch,
            tail_task_id=tail_task_id,
            max_steps=64,
        )
        assert "slice_exhausted" in slice_reasons, "expected multi-slice traversal across >530 queued tasks"
        assert slice_reasons[-1] == "candidate_ready"
        assert max(frame_sizes) < PROJECT_IO_MAX_RECORD_BYTES
    finally:
        executor.shutdown()


def test_multi_owner_scheduler_observe_resumes_subphase_progress_under_tight_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify multi-phase continuation progresses cleanly without cursor stall when budget splits Phase 2."""
    cfg, runtime, executor, binding, epoch = _setup_ranked_project_and_executor(tmp_path)
    tight_policy = WorkBudgetPolicy(
        soft_deadline_ms=10_000,
        operation_hard_limit=20,
        record_hard_limit=32,
    )
    monkeypatch.setattr(scheduler_ops, "SliceBudget", lambda *a, **kw: SliceBudget(tight_policy))
    try:
        tail_task_id = _populate_multi_owner_multi_page_project(cfg)
        slice_reasons, frame_sizes, subphase_only_steps = _run_observe_slices(
            runtime=runtime,
            executor=executor,
            binding=binding,
            epoch=epoch,
            tail_task_id=tail_task_id,
            max_steps=160,
        )
        assert subphase_only_steps >= 1, "expected tight operation budget to exercise sub-phase resumption"
        assert slice_reasons[-1] == "candidate_ready"
        assert max(frame_sizes) < PROJECT_IO_MAX_RECORD_BYTES
    finally:
        executor.shutdown()
