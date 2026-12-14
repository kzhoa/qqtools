"""Foundation Card F0: 64 KiB full-envelope serialized round-trip feasibility proof."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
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


def test_multi_owner_multi_page_scheduler_observe_full_envelope_under_64kib(tmp_path: Path) -> None:
    cfg, runtime, executor, binding, epoch = _setup_ranked_project_and_executor(tmp_path)
    try:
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
        tail_task_id = tail_res[0].task_id

        continuation = None
        seen_cursors: list[tuple[int, str]] = []
        frame_sizes: list[int] = []
        slice_reasons: list[str] = []

        for step in range(64):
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
            cursor = (int(next_cont["after_rank"]), str(next_cont["after_task_id"]))
            if seen_cursors:
                assert cursor > seen_cursors[-1], (
                    f"non-monotonic cursor progress at step={step}: {seen_cursors[-1]} -> {cursor}"
                )
            seen_cursors.append(cursor)
            continuation = next_cont
        else:
            raise AssertionError(f"scheduler_observe did not finish within 64 slices: reasons={slice_reasons}")

        assert "slice_exhausted" in slice_reasons, "expected multi-slice traversal across >530 queued tasks"
        assert slice_reasons[-1] == "candidate_ready"
        assert max(frame_sizes) < PROJECT_IO_MAX_RECORD_BYTES
    finally:
        executor.shutdown()
