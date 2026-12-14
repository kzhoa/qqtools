"""Foundation Card F0 baseline contract tests for qexp core kernel extraction."""

from __future__ import annotations

import json
import tomllib
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.protocol.records import (
    _OBSERVATION_REASONS,
    PROJECT_IO_MAX_RECORD_BYTES,
    PROJECT_IO_PROTOCOL_VERSION,
    ProjectIORequest,
    ProjectIOResult,
)
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.commands.task import _commit_ranked_retry_state, _stage_ranked_retry
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.infrastructure.clock import ClockCapability, ClockObservation
from qqtools.plugins.qexp.layout import shared_paths
from qqtools.plugins.qexp.prelaunch_recovery import reconcile_prelaunch
from qqtools.plugins.qexp.runtime.attempt_logs import initialize_empty_log_inventory
from qqtools.plugins.qexp.runtime.authority_lock import authority_locks
from qqtools.plugins.qexp.runtime.paths import attempt_path, machine_registration_path
from qqtools.plugins.qexp.runtime.project_format import project_id as compute_project_id
from qqtools.plugins.qexp.runtime.rank_authority import read_rank_authority
from qqtools.plugins.qexp.runtime.ready_v3 import (
    MatchedBucket,
    RankedContinuation,
    bucket_address_for_task,
    read_bucket_page,
    read_owner_manifest,
)
from qqtools.plugins.qexp.runtime.records import AttemptRecord, TaskRecord, TaskSpec, utc_now
from qqtools.plugins.qexp.runtime.resources.reservations import ReservationIdentity, attach, reserve
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.runtime.task_queue_controls import pause_tasks, resume_tasks
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.terminal_commit import TerminalTransition, commit_terminal_transition_locked
from qqtools.plugins.qexp.scheduling.offline_authority import cancel_task
from qqtools.plugins.qexp.scheduling.project_io_transitions import claim_project_io_candidate


def _freeze_mapping(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze_mapping(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_mapping(item) for item in value)
    return value


def _make_observe_request(
    *,
    shared_root: str = "/tmp/f0-proj/.qexp",
    ranked_continuation: dict[str, Any] | MappingProxyType | None = None,
) -> ProjectIORequest:
    params: dict[str, Any] = {
        "machine_name": "g1",
        "lane": "gpu",
        "admission_role": "primary",
        "free_capacity": 4,
    }
    if ranked_continuation is not None:
        params["ranked_continuation"] = ranked_continuation
    return ProjectIORequest(
        protocol_version=PROJECT_IO_PROTOCOL_VERSION,
        runtime_id="a" * 64,
        executor_epoch="b" * 32,
        request_id=uuid.uuid4().hex,
        operation_kind="scheduler_observe",
        project_id="0123456789abcdef",
        canonical_shared_root=shared_root,
        registration_generation="gen-1",
        registry_revision=0,
        source_revisions={},
        provisional_offer_id=None,
        prepared_at=utc_now(),
        parameters=params,
    )


def _sample_candidate(*, task_id: str = "task-f0-1", bucket_key: str = "__ungrouped__/all.gpu.1") -> dict[str, Any]:
    return {
        "scheduling_model": "ranked_queue_v1",
        "kind": "ready_v3_bucket_entry",
        "task_id": task_id,
        "task_revision": 1,
        "ready_generation": 1,
        "queue_rank": 100,
        "group_name": None,
        "admission_role": "primary",
        "lane": "gpu",
        "requested_gpus": 1,
        "requested_cpus": 0,
        "attempt_number": 1,
        "attempt_id": f"{task_id}-attempt-1",
        "fencing_token": 1,
        "bucket_key": bucket_key,
        "bucket_revision": 1,
    }


def _sample_continuation() -> dict[str, Any]:
    return RankedContinuation(
        index_revision=3,
        rebuild_generation=1,
        activation_epoch="act-1",
        activation_sequence=1,
        after_rank=100,
        after_task_id="task-f0-1",
        groups_digest="g" * 16,
        binding_generation="gen-1",
        lane="gpu",
        admission_role="primary",
        free_capacity=4,
        discovered_buckets=(
            MatchedBucket(
                owner_key="__ungrouped__",
                bucket_name="all.gpu.1",
                bucket_key="__ungrouped__/all.gpu.1",
                eligibility_key="all",
                lane="gpu",
                width=1,
                revision=1,
                page_count=1,
                entry_count=1,
                group_name=None,
                page_bounds=((100, "task-f0-1", 100, "task-f0-1", 1),),
            ),
        ),
        resolved_heads={"__ungrouped__/all.gpu.1": (0, 0, 100, "task-f0-1")},
        witness_parts=("__ungrouped__:rev=1",),
    ).to_dict()


def _make_ranked_project(tmp_path: Path, machine: str = "g1") -> tuple[RootConfig, str]:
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
    return cfg, binding.registration_generation


def test_observation_reasons_exact_enum_and_round_trip() -> None:
    expected_reasons = frozenset(
        {
            "candidate_ready",
            "slice_exhausted",
            "no_candidate",
            "no_free_capacity",
            "ready_index_inactive",
            "ready_v3_dirty",
            "candidate_unresolved",
        }
    )
    assert _OBSERVATION_REASONS == expected_reasons

    req = _make_observe_request()
    for reason in sorted(expected_reasons):
        is_candidate = reason == "candidate_ready"
        evidence = {
            "scheduling_model": "ranked_queue_v1",
            "outcome": "candidate" if is_candidate else "none",
            "reason": reason,
            "source_revisions": {"ready_v3_index": 3},
            "candidate": _sample_candidate() if is_candidate else None,
            "cursor": None,
            "continuation": _sample_continuation() if reason == "slice_exhausted" else None,
            "witness": {"index_revision": 3, "compaction_needed": False},
        }
        result = ProjectIOResult(
            request=req,
            status="completed",
            reason_code=None,
            completed_at=utc_now(),
            evidence=evidence,
        )
        encoded = json.dumps(result.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        assert len(encoded.encode("utf-8")) < PROJECT_IO_MAX_RECORD_BYTES
        decoded = ProjectIOResult.from_dict(json.loads(encoded))
        assert decoded.evidence["reason"] == reason
        assert decoded.evidence["outcome"] == ("candidate" if is_candidate else "none")
        assert decoded.evidence["cursor"] is None


@pytest.mark.parametrize("bad_reason", ["empty", "dirty_recovery_required", "gather_auto_release", "unknown_reason"])
def test_unknown_observation_reasons_rejected(bad_reason: str) -> None:
    req = _make_observe_request()
    evidence = {
        "scheduling_model": "ranked_queue_v1",
        "outcome": "none",
        "reason": bad_reason,
        "source_revisions": {"ready_v3_index": 1},
        "candidate": None,
        "cursor": None,
        "continuation": None,
        "witness": None,
    }
    with pytest.raises(ValueError, match="reason is invalid"):
        ProjectIOResult(
            request=req,
            status="completed",
            reason_code=None,
            completed_at=utc_now(),
            evidence=evidence,
        )


def test_observation_reason_outcome_consistency_enforced() -> None:
    req = _make_observe_request()
    with pytest.raises(ValueError, match="empty observation cannot use candidate_ready"):
        ProjectIOResult(
            request=req,
            status="completed",
            reason_code=None,
            completed_at=utc_now(),
            evidence={
                "scheduling_model": "ranked_queue_v1",
                "outcome": "none",
                "reason": "candidate_ready",
                "source_revisions": {"ready_v3_index": 1},
                "candidate": None,
                "cursor": None,
                "continuation": None,
                "witness": None,
            },
        )
    with pytest.raises(ValueError, match="candidate observation must use candidate_ready"):
        ProjectIOResult(
            request=req,
            status="completed",
            reason_code=None,
            completed_at=utc_now(),
            evidence={
                "scheduling_model": "ranked_queue_v1",
                "outcome": "candidate",
                "reason": "slice_exhausted",
                "source_revisions": {"ready_v3_index": 1},
                "candidate": _sample_candidate(),
                "cursor": None,
                "continuation": None,
                "witness": None,
            },
        )


def test_compaction_needed_coexists_with_candidate_ready_and_slice_exhausted() -> None:
    req = _make_observe_request()
    for reason, outcome, cand, cont in (
        ("candidate_ready", "candidate", _sample_candidate(), None),
        ("slice_exhausted", "none", None, _sample_continuation()),
    ):
        res = ProjectIOResult(
            request=req,
            status="completed",
            reason_code=None,
            completed_at=utc_now(),
            evidence={
                "scheduling_model": "ranked_queue_v1",
                "outcome": outcome,
                "reason": reason,
                "source_revisions": {"ready_v3_index": 5},
                "candidate": cand,
                "cursor": None,
                "continuation": cont,
                "witness": {"index_revision": 5, "compaction_needed": True, "stale_entries": 20},
            },
        )
        round_tripped = ProjectIOResult.from_dict(json.loads(json.dumps(res.to_dict())))
        assert round_tripped.evidence["reason"] == reason
        assert round_tripped.evidence["witness"]["compaction_needed"] is True


def test_recursive_mapping_proxy_type_accepted_at_protocol_boundaries() -> None:
    frozen_cont = _freeze_mapping(_sample_continuation())
    req = ProjectIORequest(
        protocol_version=PROJECT_IO_PROTOCOL_VERSION,
        runtime_id="a" * 64,
        executor_epoch="b" * 32,
        request_id=uuid.uuid4().hex,
        operation_kind="scheduler_observe",
        project_id="0123456789abcdef",
        canonical_shared_root="/tmp/f0-proj/.qexp",
        registration_generation="gen-1",
        registry_revision=0,
        source_revisions=MappingProxyType({"ready_v3_index": 3}),
        provisional_offer_id=None,
        prepared_at=utc_now(),
        parameters=_freeze_mapping(
            {
                "machine_name": "g1",
                "lane": "gpu",
                "admission_role": "primary",
                "free_capacity": 4,
                "ranked_continuation": frozen_cont,
            }
        ),
    )
    assert isinstance(req.parameters, MappingProxyType)
    assert isinstance(req.parameters["ranked_continuation"], MappingProxyType)

    parsed_cont = RankedContinuation.from_dict(frozen_cont)
    assert parsed_cont.index_revision == 3
    parsed_bucket = MatchedBucket.from_dict(frozen_cont["discovered_buckets"][0])
    assert parsed_bucket.bucket_key == "__ungrouped__/all.gpu.1"

    frozen_evidence = _freeze_mapping(
        {
            "scheduling_model": "ranked_queue_v1",
            "outcome": "candidate",
            "reason": "candidate_ready",
            "source_revisions": {"ready_v3_index": 3},
            "candidate": _sample_candidate(),
            "cursor": None,
            "continuation": None,
            "witness": {"index_revision": 3, "compaction_needed": True},
        }
    )
    res = ProjectIOResult(
        request=req,
        status="completed",
        reason_code=None,
        completed_at=utc_now(),
        evidence=frozen_evidence,
    )
    assert isinstance(res.evidence, MappingProxyType)
    assert isinstance(res.evidence["candidate"], MappingProxyType)
    assert isinstance(res.evidence["witness"], MappingProxyType)
    decoded = ProjectIOResult.from_dict(json.loads(json.dumps(res.to_dict())))
    assert decoded.evidence["candidate"]["task_id"] == "task-f0-1"
    assert decoded.evidence["witness"]["compaction_needed"] is True


def test_compat_0037_registry_metadata_frozen_baseline() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    registry = tomllib.loads((repo_root / "docs/spec/compatibility-registry.toml").read_text(encoding="utf-8"))
    items = {item["id"]: item for item in registry["items"]}
    entry = items["QQTOOLS-COMPAT-0037"]
    assert entry["component"] == "qexp.ranked-queue-v1"
    assert entry["kind"] == "persisted_schema"
    assert entry["status"] == "legacy_removed"
    assert entry["introduced_in"] == "1.4.6"
    assert entry["legacy_removed_in"] == "1.5.0"
    assert entry["transition_purged_in"] == "1.6.0"
    assert entry["normal_level"] == "L1"
    assert entry["recovery_level"] == "L1"
    assert entry["source_versions"] == ["1.4.6"]
    assert entry["target_version"] == "1.5.0"
    assert "tests/unit/qexp/test_ranked_queue_l1_wire_shim.py" in entry["verification"]


def test_six_transition_kinds_generation_revision_and_retry_rank_baseline(tmp_path: Path) -> None:
    cfg, reg_gen = _make_ranked_project(tmp_path)
    proj_id = compute_project_id(cfg.shared_root)

    # 1. Submission: allocates rank, sets ready_generation=1, commits Operation state="committed".
    submitted = submit_specs(
        cfg,
        [
            {"command": ["echo", "sub-1"], "working_directory": str(cfg.project_root), "requested_gpus": 1},
            {"command": ["echo", "sub-2"], "working_directory": str(cfg.project_root), "requested_gpus": 1},
            {"command": ["echo", "sub-3"], "working_directory": str(cfg.project_root), "requested_gpus": 1},
        ],
    )
    t_ctrl, t_cancel, t_exec = [load_task(cfg, t.task_id) for t in submitted]
    assert t_ctrl.ready_generation == 1
    assert t_ctrl.queue_rank > 0
    op_doc = read_json(shared_paths(cfg.shared_root)["submissions"] / f"{t_ctrl.submission_operation_id}.json")
    assert op_doc["submission"]["state"] == "committed"
    assert len(op_doc["submission"]["commit_plan"]["allocated_ranks"]) == 3

    # 2. Ordinary queue control (pause/resume): bumps ready_generation and meta.revision.
    gen_before = t_ctrl.ready_generation
    rev_before = t_ctrl.meta["revision"]
    assert pause_tasks(cfg, [t_ctrl.task_id])["counts"]["accepted"] == 1
    t_paused = load_task(cfg, t_ctrl.task_id)
    assert t_paused.ready_generation == gen_before + 1
    assert t_paused.meta["revision"] == rev_before + 1

    assert resume_tasks(cfg, [t_ctrl.task_id])["counts"]["accepted"] == 1
    t_resumed = load_task(cfg, t_ctrl.task_id)
    assert t_resumed.ready_generation == gen_before + 2
    assert t_resumed.meta["revision"] == rev_before + 2

    # 3. Queued cancellation: retires index under existing ready_generation; increments revision.
    cancel_gen_before = t_cancel.ready_generation
    cancel_rev_before = t_cancel.meta["revision"]
    cancel_task(cfg, t_cancel.task_id)
    t_cancelled = load_task(cfg, t_cancel.task_id)
    assert t_cancelled.state["projection"] == "cancelled"
    assert t_cancelled.ready_generation == cancel_gen_before
    assert t_cancelled.meta["revision"] == cancel_rev_before + 1

    # 4. Claim: increments revision without bumping ready_generation.
    b_addr = bucket_address_for_task(t_exec)
    manifest = read_owner_manifest(cfg.shared_root, b_addr.owner_key)
    b_info = manifest["buckets"][b_addr.bucket_name]
    bucket_rev = int(b_info["revision"])
    entries = read_bucket_page(
        cfg.shared_root,
        b_addr.owner_key,
        b_addr.bucket_name,
        0,
        expected_revision=bucket_rev,
    )
    b_rev = next(e.ready_gen for e in entries if e.task_id == t_exec.task_id)
    assert b_rev == t_exec.ready_generation
    res_rec = reserve(
        cfg.runtime_root,
        t_exec.task_id,
        [0],
        attempt_id=f"{t_exec.task_id}-attempt-1",
        fencing_token=1,
        project_id=proj_id,
        shared_root=str(cfg.shared_root),
        machine_name="g1",
    )
    ident = ReservationIdentity.from_record(res_rec["reservation"])
    claim_candidate = {
        "scheduling_model": "ranked_queue_v1",
        "kind": "ready_v3_bucket_entry",
        "task_id": t_exec.task_id,
        "task_revision": int(t_exec.meta["revision"]),
        "ready_generation": int(t_exec.ready_generation),
        "queue_rank": int(t_exec.queue_rank),
        "group_name": None,
        "admission_role": "primary",
        "lane": "gpu",
        "requested_gpus": 1,
        "requested_cpus": 0,
        "attempt_number": 1,
        "attempt_id": f"{t_exec.task_id}-attempt-1",
        "fencing_token": 1,
        "bucket_key": b_addr.bucket_key,
        "bucket_revision": bucket_rev,
    }
    offer = {
        "offer_id": ident.reservation_id,
        "acquisition_id": ident.acquisition_id,
        "reservation_id": ident.reservation_id,
        "executor_epoch": "e" * 32,
        "request_id": "f" * 32,
        "project_id": proj_id,
        "shared_root": str(cfg.shared_root),
        "registration_generation": reg_gen,
        "task_id": t_exec.task_id,
        "attempt_id": f"{t_exec.task_id}-attempt-1",
        "attempt_number": 1,
        "fencing_token": 1,
        "lane": "gpu",
        "gpu_ids": [0],
        "cpu_slots": 0,
        "group_name": None,
        "group_dispatch_epoch": None,
        "group_worker_set_epoch": None,
        "worker_state_epoch": None,
        "worker_scheduling_role": None,
        "gpu_limit_gpus": None,
        "admitted_as_borrow": False,
    }
    claim_gen_before = t_exec.ready_generation
    claim_rev_before = t_exec.meta["revision"]
    claim_res = claim_project_io_candidate(
        cfg,
        claim_candidate,
        offer,
        project_id=proj_id,
        registration_generation=reg_gen,
        admission_role="primary",
        source_revisions={"ready_v3_index": 0},
        mutation_fence=lambda: None,
    )
    assert claim_res["outcome"] == "claimed", claim_res
    attach(cfg.runtime_root, ident.reservation_id, f"{t_exec.task_id}-attempt-1", 1)
    t_claimed = load_task(cfg, t_exec.task_id)
    assert t_claimed.ready_generation == claim_gen_before
    assert t_claimed.meta["revision"] == claim_rev_before + 1

    # 5. PrelaunchRequeue: expired Claim release bumps ready_generation and revision.
    past = (
        (datetime.now(timezone.utc) - timedelta(seconds=600)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )
    atomic_replace(
        shared_paths(cfg.shared_root)["clock_observations"] / "g1" / "obs_reclaim.json",
        {
            "clock_observation": {
                "observation_id": "obs_reclaim",
                "provider": "test",
                "observed_at": past,
                "monotonic_observed_at": 1.0,
                "boot_id": "boot1",
                "lower_error_seconds": 0.0,
                "upper_error_seconds": 0.0,
                "max_drift_rate": 0.0,
                "provider_margin_seconds": 0.0,
            }
        },
    )
    att1_path = attempt_path(cfg.shared_root, t_claimed.task_id, 1)
    att1 = AttemptRecord.claimed(
        t_exec,
        "g1",
        [0],
        ident.reservation_id,
        1,
        authority_mode="bounded_lease",
        clock_evidence={
            "clock_error_bound_seconds": 0.0,
            "provider": "test",
            "observation_id": "obs_reclaim",
        },
        lease_seconds=-600,
        attempt_id=f"{t_claimed.task_id}-attempt-1",
    )
    atomic_replace(att1_path, att1.to_dict())
    t_claimed.claim_control["active_claim"]["authority_mode"] = "bounded_lease"
    t_claimed.claim_control["active_claim"]["lease_expires_at"] = att1.lease["expires_at"]
    t_claimed.claim_control["active_claim"]["clock_observation_id"] = "obs_reclaim"
    t_claimed.claim_control["active_claim"]["clock_provider"] = "test"
    t_claimed.claim_control["active_claim"]["clock_error_bound_seconds"] = 0.0
    save_task(cfg, t_claimed)
    healthy_clock = lambda _cfg, _policy: ClockCapability(
        status="healthy",
        observation=ClockObservation(
            observation_id="obs_reclaim",
            provider="test",
            observed_at=utc_now(),
            monotonic_observed_at=10.0,
            boot_id="boot1",
            lower_error_seconds=0.0,
            upper_error_seconds=0.0,
            max_drift_rate=0.0,
            provider_margin_seconds=0.0,
        ),
        reason=None,
    )
    prelaunch_gen_before = t_claimed.ready_generation
    prelaunch_rev_before = t_claimed.meta["revision"]
    prelaunch_outcome = reconcile_prelaunch(
        cfg,
        ident,
        runtime_root=cfg.runtime_root,
        runtime_id="",
        apply=True,
        _acquire_clock=healthy_clock,
    )
    assert prelaunch_outcome["project_outcome"] == "requeued", prelaunch_outcome
    t_requeued = load_task(cfg, t_exec.task_id)
    assert t_requeued.state["projection"] == "queued"
    assert t_requeued.ready_generation == prelaunch_gen_before + 1
    assert t_requeued.meta["revision"] == prelaunch_rev_before + 1

    # 6. AttemptTerminal: updates revision without rewriting ready_generation.
    attempt2 = AttemptRecord.claimed(
        t_requeued,
        "g1",
        [0],
        "res_term_1",
        2,
        authority_mode="holder_bound",
        clock_evidence=None,
    )
    atomic_replace(attempt_path(cfg.shared_root, t_requeued.task_id, 2), attempt2.to_dict())
    t_requeued.state.update({"projection": "running", "reason": "running"})
    t_requeued.attempt_control.update(
        {"current_attempt_id": attempt2.attempt_id, "current_attempt_number": 2, "next_attempt_number": 3}
    )
    t_requeued.claim_control["active_claim"] = {
        "attempt_id": attempt2.attempt_id,
        "fencing_token": 2,
        "machine_name": "g1",
        "reservation_id": "res_term_1",
        "authority_mode": "holder_bound",
    }
    save_task(cfg, t_requeued)
    term_gen_before = t_requeued.ready_generation
    term_rev_before = t_requeued.meta["revision"]
    with authority_locks(cfg, t_requeued):
        term_res = commit_terminal_transition_locked(
            cfg,
            load_task(cfg, t_requeued.task_id),
            TerminalTransition(
                t_requeued.task_id,
                attempt2.attempt_id,
                2,
                2,
                "failed",
                "nonzero_exit",
                1,
                frozenset({"running"}),
                frozenset({"claimed", "running"}),
                "active",
            ),
        )
    assert term_res.outcome == "committed"
    t_failed = load_task(cfg, t_requeued.task_id)
    assert t_failed.state["projection"] == "failed"
    assert t_failed.ready_generation == term_gen_before
    assert t_failed.meta["revision"] == term_rev_before + 1

    # Retry baseline: unconditionally calls allocate_back and increments ready_generation + revision.
    rank_before = read_rank_authority(cfg)["max_rank"]
    retry_rank_before = t_failed.queue_rank
    retry_gen_before = t_failed.ready_generation
    retry_rev_before = t_failed.meta["revision"]
    target_placement, dirty_op = _stage_ranked_retry(cfg, t_failed)
    t_failed.state.update({"projection": "queued", "reason": None})
    t_failed.claim_control["active_claim"] = None
    _commit_ranked_retry_state(cfg, t_failed, target_placement, dirty_op)
    t_retried = load_task(cfg, t_failed.task_id)
    assert t_retried.queue_rank > retry_rank_before
    assert read_rank_authority(cfg)["max_rank"] > rank_before
    assert t_retried.ready_generation == retry_gen_before + 1
    assert t_retried.meta["revision"] == retry_rev_before + 1
