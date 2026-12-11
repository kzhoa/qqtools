"""Unit and regression tests for Project I/O MutationFence and OperationSpec contracts."""

from __future__ import annotations

import ast
import os
import socket
import uuid
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp.agent.group_service_transport import initial_group_service_continuation
from qqtools.plugins.qexp.agent.project_io import executor as executor_module
from qqtools.plugins.qexp.agent.project_io import fence as fence_module
from qqtools.plugins.qexp.agent.project_io import operations as operations_module
from qqtools.plugins.qexp.agent.project_io import worker as worker_module
from qqtools.plugins.qexp.agent.project_io.fence import BindingAuthorityChanged, ExecutorEpochFenced, MutationFence
from qqtools.plugins.qexp.agent.project_io.operations import OPERATION_SPECS
from qqtools.plugins.qexp.agent.project_io.protocol import (
    IDLE_DECISION_GUARD_PROJECT_ID,
    PROJECT_IO_OPERATIONS,
    PROJECT_IO_PROTOCOL_VERSION,
    ProjectIOEpoch,
    ProjectIOProcess,
    ProjectIORequest,
    ProjectIOResult,
    authority_terminal_transition_digest,
)
from qqtools.plugins.qexp.runtime.group_discovery.probe import initial_group_service_probe_state
from qqtools.plugins.qexp.runtime.paths import machine_runtime_paths
from qqtools.plugins.qexp.runtime.store import atomic_replace, check_mutation_fence

_PROJECT_ROOT = Path(__file__).parents[3]
_PROJECT_IO_DIR = _PROJECT_ROOT / "src/qqtools/plugins/qexp/agent/project_io"
_VALID_EPOCH = "e" * 32
_ROTATED_EPOCH = "f" * 32
_RUNTIME_ID = "0" * 64


def _make_request(tmp_path: Path, operation_kind: str) -> ProjectIORequest:
    shared_root = tmp_path / "shared"
    shared_root.mkdir(parents=True, exist_ok=True)
    request_id = uuid.uuid4().hex
    common = {
        "protocol_version": PROJECT_IO_PROTOCOL_VERSION,
        "runtime_id": _RUNTIME_ID,
        "executor_epoch": _VALID_EPOCH,
        "request_id": request_id,
        "operation_kind": operation_kind,
        "project_id": IDLE_DECISION_GUARD_PROJECT_ID if operation_kind == "idle_decision_guard" else "project-a",
        "canonical_shared_root": str(tmp_path / "machine" if operation_kind == "idle_decision_guard" else shared_root),
        "registration_generation": _RUNTIME_ID if operation_kind == "idle_decision_guard" else "gen-1",
        "registry_revision": 1,
        "source_revisions": {},
        "provisional_offer_id": None,
        "prepared_at": "2026-09-28T00:00:00Z",
    }
    process_identity = {
        "wrapper_pid": 11,
        "wrapper_start_time_ticks": 12,
        "process_group_id": 13,
        "process_group_start_time_ticks": 14,
    }
    unchanged = {"catalog_page": None, "partition": None, "after_name": None, "revision": 0}
    advanced = {"catalog_page": 0, "partition": "00", "after_name": "task-a.1.json", "revision": 1}
    probe_state = {
        "routes": {
            "shared": {
                "cursor": None,
                "revision": None,
                "is_complete": False,
                "recheck": None,
            },
            "home": {
                "cursor": None,
                "revision": None,
                "is_complete": False,
                "recheck": None,
            },
        },
        "pending_scopes": ["shared", "home"],
        "next_recheck_scope": None,
    }
    claim_identity = {
        "task_id": "task-a",
        "attempt_id": "task-a-attempt-1",
        "attempt_number": 1,
        "fencing_token": 2,
        "reservation_id": "a" * 16,
    }
    cursor = {
        "namespace": "scheduler-primary-gpu",
        "routes": {
            "home": {"observed": unchanged, "next": advanced},
            "shared": {"observed": unchanged, "next": unchanged},
        },
    }

    if operation_kind == "idle_decision_guard":
        return ProjectIORequest(**common, parameters={})
    if operation_kind == "validate_binding":
        return ProjectIORequest(**common, parameters={"machine_name": "gpu-1"})
    if operation_kind == "activation_observe":
        return ProjectIORequest(
            **common,
            parameters={"machine_name": "gpu-1", "replay_epoch": None, "replay_sequence": 0},
        )
    if operation_kind in {
        "upgrade_service",
        "observation_service",
        "scheduler_due_offer",
        "scheduler_ready_index_build",
        "maintenance_descriptor_advance",
        "recovery_admission",
    }:
        return ProjectIORequest(**common, parameters={"machine_name": "gpu-1"})
    if operation_kind == "submission_control_service":
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                "continuation": {
                    "pending_lane": True,
                    "pending_offset": 0,
                    "pending_inode": None,
                    "pending_had_work": False,
                },
            },
        )
    if operation_kind == "group_service_probe":
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                "probe_state": initial_group_service_probe_state(),
            },
        )
    if operation_kind == "group_service_advance":
        candidate = {"group": "exp", "lane": "membership", "generation": 1}
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                "candidate": candidate,
                "continuation": initial_group_service_continuation(candidate),
                "probe_state": initial_group_service_probe_state(),
            },
        )
    if operation_kind == "progress_projection":
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                "context": {
                    "protocol_version": 3,
                    "interval_seconds": 30,
                    "task_id": "task-a",
                    "attempt_id": "task-a-attempt-1",
                    "attempt_number": 1,
                    "machine_name": "gpu-1",
                    "launch_id": None,
                    "wrapper_pid": 11,
                    "wrapper_start_time_ticks": 12,
                },
                "projection": None,
            },
        )
    if operation_kind == "legacy_capture_read":
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                "capture_id": "c" * 32,
                "backfill_id": "b" * 32,
                "backfill_revision": 1,
                "lane": "processes",
                "relative": "task-a-attempt-1.json",
            },
        )
    if operation_kind == "legacy_capture_scan":
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                "capture_id": "c" * 32,
                "backfill_id": "b" * 32,
                "backfill_revision": 1,
                "lane": "processes",
                "cursor": {
                    "directory_identity": None,
                    "offset": 0,
                    "child": None,
                    "child_identity": None,
                    "child_offset": 0,
                },
            },
        )
    if operation_kind == "recovery_source_hold":
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                "capture_id": "c" * 32,
            },
        )
    if operation_kind in {"recovery_source_release", "recovery_group_authority"}:
        return ProjectIORequest(
            **common,
            parameters={"machine_name": "gpu-1", "completion_digest": "a" * 64},
        )
    if operation_kind == "recovery_capture_transition":
        return ProjectIORequest(
            **common,
            parameters={"machine_name": "gpu-1", "completion_digest": "a" * 64, "phase": "retain"},
        )
    if operation_kind == "scheduler_observe":
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                "lane": "gpu",
                "admission_role": "primary",
                "cursor_namespace": "scheduler-primary-gpu",
            },
        )
    if operation_kind == "scheduler_primary_probe":
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                "lane": "gpu",
                "phase": "scan",
                "round_id": "a" * 32,
                "capacity_digest": "b" * 64,
                "probe_state": probe_state,
                "visible_capacity": 4,
                "free_capacity": 2,
                "group_gpu_usage": {},
            },
        )
    if operation_kind == "scheduler_verify_primary_emptiness":
        return ProjectIORequest(
            **common,
            parameters={
                "lane": "gpu",
                "round_id": "a" * 32,
                "targets": [
                    {
                        "project_id": "project-a",
                        "shared_root": str(shared_root),
                        "machine_name": "gpu-1",
                        "activation_epoch": "a" * 32,
                        "activation_sequence": 1,
                        "shared_revision": 0,
                        "home_revision": 0,
                    }
                ],
            },
        )
    if operation_kind == "scheduler_quiescence_probe":
        return ProjectIORequest(
            **common,
            parameters={"machine_name": "gpu-1", "probe_state": probe_state},
        )
    if operation_kind == "idle_job_probe":
        return ProjectIORequest(
            **common,
            parameters={"machine_name": "gpu-1", "probe_state": probe_state, "gpu_capacity": 4, "cpu_capacity": 2},
        )
    if operation_kind == "scheduler_claim":
        common["source_revisions"] = {
            "ready_index": 1,
            "task": 1,
            "ready_catalog": 1,
            "ready_partition": 1,
        }
        common["provisional_offer_id"] = "a" * 16
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                "lane": "gpu",
                "admission_role": "primary",
                "candidate": {
                    "task_id": "task-a",
                    "task_revision": 1,
                    "ready_identity": "task-a.1",
                    "ready_generation": 1,
                    "ready_scope": "home",
                    "ready_revision": 1,
                    "catalog_revision": 1,
                    "catalog_page": 0,
                    "partition": "00",
                    "marker_name": "task-a.1.json",
                    "home_machine": "gpu-1",
                    "attempt_number": 1,
                    "attempt_id": "task-a-attempt-1",
                    "fencing_token": 1,
                    "lane": "gpu",
                    "requested_gpus": 1,
                    "requested_cpus": 0,
                    "admission_role": "primary",
                    "group_name": None,
                    "group_revision": None,
                    "group_dispatch_epoch": None,
                    "group_worker_set_epoch": None,
                    "worker_state_epoch": None,
                    "worker_scheduling_role": None,
                    "gpu_limit_gpus": None,
                },
                "offer": {
                    "offer_id": "a" * 16,
                    "acquisition_id": "b" * 16,
                    "reservation_id": "a" * 16,
                    "executor_epoch": _VALID_EPOCH,
                    "request_id": request_id,
                    "project_id": "project-a",
                    "shared_root": str(shared_root),
                    "registration_generation": "gen-1",
                    "task_id": "task-a",
                    "attempt_id": "task-a-attempt-1",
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
                },
                "cursor": cursor,
            },
        )
    if operation_kind == "scheduler_cursor_commit":
        return ProjectIORequest(**common, parameters={"machine_name": "gpu-1", "cursor": cursor})
    if operation_kind == "scheduler_launch_authorize":
        common["provisional_offer_id"] = "a" * 16
        return ProjectIORequest(
            **common,
            parameters={"machine_name": "gpu-1", "claim_identity": claim_identity},
        )
    if operation_kind == "scheduler_reservation_reconcile":
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                "reservation_identity": {
                    "reservation_id": "a" * 16,
                    "acquisition_id": "b" * 16,
                    "project_id": "project-a",
                    "task_id": "task-a",
                    "attempt_id": "task-a-attempt-1",
                    "fencing_token": 1,
                    "gpu_ids": [0],
                    "cpu_slots": None,
                    "shared_root": str(shared_root),
                    "registration_generation": "gen-1",
                    "executor_epoch": _VALID_EPOCH,
                    "executor_request_id": request_id,
                },
            },
        )
    if operation_kind == "maintenance_flush_event":
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                "bucket": "machine",
                "filename": f"{'a' * 32}.json",
                "event_id": "a" * 32,
                "sha256": "b" * 64,
            },
        )
    if operation_kind == "machine_snapshot_publish":
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                "instance_id": "inst-1",
                "pid": 123,
                "visible_gpu_ids": [0],
                "reserved_gpu_ids": [],
                "reservation_summaries": [],
                "heartbeat_interval_seconds": 5.0,
                "started_at": "2026-09-28T00:00:00Z",
                "snapshot_at": "2026-09-28T00:00:00Z",
                "gpu_policy": {},
                "stop_reason": None,
            },
        )
    if operation_kind == "registration_renew":
        return ProjectIORequest(
            **common,
            parameters={"machine_name": "gpu-1", "renewal_horizon_seconds": 30.0},
        )
    if operation_kind == "activation_consumer_register":
        return ProjectIORequest(
            **common,
            parameters={"machine_name": "gpu-1", "process_fence": "fence-1"},
        )
    if operation_kind == "activation_consumer_ack":
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                "process_fence": "fence-1",
                "epoch": "a" * 32,
                "sequence": 1,
                "reconstructed_floor": 1,
                "require_current": True,
            },
        )
    if operation_kind == "activation_consumer_retire":
        return ProjectIORequest(**common, parameters={"machine_name": "gpu-1"})
    if operation_kind == "scheduling_readiness_publish":
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                "process_fence": "fence-1",
                "activation": None,
                "retired_at": None,
                "recovery_reason": None,
                "probe_state": None,
            },
        )
    if operation_kind == "authority_service":
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                "service_action": "observe_current_attempt",
                **claim_identity,
                "process_identity": process_identity,
            },
        )
    if operation_kind in {"authority_renewal", "authority_termination_commit"}:
        common["source_revisions"] = {"task": 1, "attempt_digest": "a" * 64}
        extra = (
            {
                "decision_id": "dec-1",
                "decision_token": 2,
                "authority_outcome": "cancellation_requested",
                "reason": "cancellation_requested",
            }
            if operation_kind == "authority_termination_commit"
            else {}
        )
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                **claim_identity,
                "process_identity": process_identity,
                **extra,
            },
        )
    if operation_kind == "authority_orphan_recovery":
        common["source_revisions"] = {"task": None, "attempt_digest": None}
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                **claim_identity,
                "process_identity": process_identity,
                "binding_signature": ["project-a", str(shared_root), "gpu-1", "gen-1", _RUNTIME_ID, str(tmp_path)],
                "replay_only": False,
            },
        )
    if operation_kind == "authority_terminal_observe":
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                **claim_identity,
                "process_identity": process_identity,
                "mode": "active",
            },
        )
    if operation_kind == "authority_terminal_publish":
        common["source_revisions"] = {"task": 1, "attempt_digest": "a" * 64}
        digest = authority_terminal_transition_digest(
            mode="active",
            **claim_identity,
            machine_name="gpu-1",
            process_identity=process_identity,
            phase="succeeded",
            reason="completed",
            exit_code=0,
            termination_result=None,
        )
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                **claim_identity,
                "process_identity": process_identity,
                "mode": "active",
                "phase": "succeeded",
                "reason": "completed",
                "exit_code": 0,
                "termination_result": None,
                "transition_digest": digest,
            },
        )
    if operation_kind == "authority_running_publish":
        return ProjectIORequest(
            **common,
            parameters={
                "machine_name": "gpu-1",
                **claim_identity,
                "process_identity": process_identity,
                "process_created_at": "2026-09-28T00:00:00Z",
            },
        )
    raise AssertionError(f"unhandled operation kind {operation_kind!r}")


def _completed_evidence(operation_kind: str, request: ProjectIORequest) -> dict[str, object]:
    if operation_kind == "validate_binding":
        return {
            "project_id": request.project_id,
            "shared_root": request.canonical_shared_root,
            "schema_version": 7,
            "required_capabilities": [],
            "upgrade_idle": True,
        }
    if operation_kind == "upgrade_service":
        return {
            "state": "idle",
            "pending": False,
            "can_run": False,
            "admission_blocked": False,
            "idle_blocking": False,
            "next_probe_at": None,
        }
    if operation_kind == "submission_control_service":
        return {
            "state": "active",
            "quiescent": True,
            "reason_code": "idle",
            "continuation": {
                "pending_lane": True,
                "pending_offset": 0,
                "pending_inode": None,
                "pending_had_work": False,
            },
        }
    if operation_kind == "observation_service":
        return {"state": "active", "quiescent": True, "reason_code": "idle"}
    if operation_kind == "group_service_probe":
        return {"state": "quiescent", "candidate": None, "probe_state": request.parameters["probe_state"]}
    if operation_kind == "group_service_advance":
        return {
            "state": "quiescent",
            "continuation": request.parameters["continuation"],
            "probe": None,
        }
    if operation_kind == "progress_projection":
        return {"state": "retired", "binding": None, "snapshot": None}
    if operation_kind == "legacy_capture_read":
        return {"state": "stale", "locator": None}
    if operation_kind == "legacy_capture_scan":
        return {"state": "stale", "scan": None}
    if operation_kind == "recovery_source_hold":
        return {"state": "stale", "hold": None}
    if operation_kind == "recovery_admission":
        return {"state": "waiting", "registration_prepared": False, "admission_fenced": False}
    if operation_kind in {"recovery_source_release", "recovery_group_authority", "recovery_capture_transition"}:
        return {"state": "stale"}
    if operation_kind == "scheduler_observe":
        return {
            "outcome": "none",
            "reason": "no_candidate",
            "source_revisions": {"ready_index": 1},
            "candidate": None,
            "cursor": {
                "namespace": "scheduler-primary-gpu",
                "routes": {
                    "home": {
                        "observed": {"catalog_page": None, "partition": None, "after_name": None, "revision": 0},
                        "next": {"catalog_page": None, "partition": None, "after_name": None, "revision": 0},
                    },
                    "shared": {
                        "observed": {"catalog_page": None, "partition": None, "after_name": None, "revision": 0},
                        "next": {"catalog_page": None, "partition": None, "after_name": None, "revision": 0},
                    },
                },
            },
        }
    if operation_kind == "scheduler_primary_probe":
        return {
            "demand": "unresolved",
            "probe_state": request.parameters["probe_state"],
            "route_revisions": None,
        }
    if operation_kind == "scheduler_verify_primary_emptiness":
        return {"verified_project_ids": ["project-a"], "stale_project_ids": []}
    if operation_kind in {"scheduler_quiescence_probe", "idle_job_probe"}:
        return {"state": "pending", "probe_state": request.parameters["probe_state"]}
    if operation_kind == "idle_decision_guard":
        return {"closed": True}
    if operation_kind == "scheduler_claim":
        return {
            "outcome": "claimed",
            "attempt_id": "task-a-attempt-1",
            "attempt_number": 1,
            "fencing_token": 1,
            "reservation_id": "a" * 16,
            "gpu_ids": [0],
            "cpu_slots": 0,
            "cursor_routes": None,
        }
    if operation_kind == "scheduler_cursor_commit":
        return {"routes": {"home": "committed", "shared": "already_applied"}}
    if operation_kind == "scheduler_launch_authorize":
        return {
            "outcome": "denied",
            "claim_identity": dict(request.parameters["claim_identity"]),
            "reason": "claim_not_current",
        }
    if operation_kind == "scheduler_reservation_reconcile":
        return {
            "outcome": "retained",
            "reservation_identity": dict(request.parameters["reservation_identity"]),
            "reason": None,
            "target_attempt_id": None,
            "target_fencing_token": None,
        }
    if operation_kind == "scheduler_due_offer":
        return {"outcome": "noop", "reason": "no_due_deadline", "task_id": None}
    if operation_kind == "scheduler_ready_index_build":
        return {"state": "active", "revision": 1, "build_id": None, "phase": None}
    if operation_kind == "maintenance_descriptor_advance":
        return {"maintenance_state": "idle", "next_due_at": None, "more": False, "idle_blocking": False}
    if operation_kind == "maintenance_flush_event":
        return {
            "outcome": "missing",
            "event_id": request.parameters["event_id"],
            "sha256": request.parameters["sha256"],
            "reason": "source_missing",
        }
    if operation_kind == "machine_snapshot_publish":
        return {"outcome": "published", "snapshot_at": request.parameters["snapshot_at"], "reason": None}
    if operation_kind == "registration_renew":
        return {
            "outcome": "stale",
            "renewed": False,
            "eligibility_expires_at": None,
            "renew_after_seconds": None,
            "reason": "binding_fence",
        }
    if operation_kind == "activation_observe":
        return {"outcome": "observed", "checkpoint": None, "replay": None}
    if operation_kind in {"activation_consumer_register", "activation_consumer_ack"}:
        return {"outcome": "stale", "acknowledgement": None, "reason": "binding_fence"}
    if operation_kind == "activation_consumer_retire":
        return {"outcome": "stale", "consumer_existed": False}
    if operation_kind == "scheduling_readiness_publish":
        return {"retired_at": None, "probe_state": None}
    if operation_kind == "authority_service":
        return {
            "outcome": "observed_stale",
            "reason": "binding_fence",
            "runtime_id": request.runtime_id,
            "executor_epoch": request.executor_epoch,
            "project_id": request.project_id,
            "canonical_shared_root": request.canonical_shared_root,
            "registration_generation": request.registration_generation,
            "registry_revision": request.registry_revision,
            "machine_name": "gpu-1",
            "service_action": "observe_current_attempt",
            "task_id": request.parameters["task_id"],
            "attempt_id": request.parameters["attempt_id"],
            "attempt_number": request.parameters["attempt_number"],
            "fencing_token": request.parameters["fencing_token"],
            "reservation_id": request.parameters["reservation_id"],
            "process_identity": dict(request.parameters["process_identity"]),
            "source_revisions": {"task": None, "attempt_digest": None},
            "attempt_phase": None,
            "authority_granted": False,
            "local_effects": [],
        }
    if operation_kind == "authority_renewal":
        return {
            "outcome": "observed_stale",
            "reason": "binding_fence",
            "machine_name": "gpu-1",
            "task_id": request.parameters["task_id"],
            "attempt_id": request.parameters["attempt_id"],
            "attempt_number": request.parameters["attempt_number"],
            "fencing_token": request.parameters["fencing_token"],
            "reservation_id": request.parameters["reservation_id"],
            "process_identity": dict(request.parameters["process_identity"]),
            "source_revisions": dict(request.source_revisions),
            "committed_revisions": {"task": None, "attempt_digest": None},
            "lease_expires_at": None,
            "renew_after_seconds": None,
            "authority_granted": False,
            "local_effects": [],
        }
    if operation_kind == "authority_orphan_recovery":
        return {
            "outcome": "stale",
            "reason": "task_missing",
            "machine_name": "gpu-1",
            "task_id": request.parameters["task_id"],
            "attempt_id": request.parameters["attempt_id"],
            "attempt_number": request.parameters["attempt_number"],
            "fencing_token": request.parameters["fencing_token"],
            "reservation_id": request.parameters["reservation_id"],
            "process_identity": dict(request.parameters["process_identity"]),
            "binding_signature": list(request.parameters["binding_signature"]),
            "source_revisions": dict(request.source_revisions),
            "committed_revisions": {"task": None, "attempt_digest": None},
            "recovered_fencing_token": None,
            "lease_expires_at": None,
            "authority_granted": False,
            "local_effects": [],
        }
    if operation_kind == "authority_termination_commit":
        return {
            "outcome": "stale",
            "reason": "task_missing",
            "machine_name": "gpu-1",
            "task_id": request.parameters["task_id"],
            "attempt_id": request.parameters["attempt_id"],
            "attempt_number": request.parameters["attempt_number"],
            "fencing_token": request.parameters["fencing_token"],
            "reservation_id": request.parameters["reservation_id"],
            "decision_id": request.parameters["decision_id"],
            "decision_token": request.parameters["decision_token"],
            "authority_outcome": request.parameters["authority_outcome"],
            "decision_reason": request.parameters["reason"],
            "process_identity": dict(request.parameters["process_identity"]),
            "source_revisions": dict(request.source_revisions),
            "committed_revisions": {"task": None, "attempt_digest": None},
            "shared_commitment": None,
            "authority_granted": False,
            "local_effects": [],
        }
    if operation_kind == "authority_terminal_observe":
        return {
            "outcome": "stale",
            "reason": "task_missing",
            "machine_name": "gpu-1",
            "task_id": request.parameters["task_id"],
            "attempt_id": request.parameters["attempt_id"],
            "attempt_number": request.parameters["attempt_number"],
            "fencing_token": request.parameters["fencing_token"],
            "reservation_id": request.parameters["reservation_id"],
            "process_identity": dict(request.parameters["process_identity"]),
            "mode": "active",
            "task_phase": None,
            "attempt_phase": None,
            "attempt_result_reason": None,
            "attempt_exit_code": None,
            "execution_machine_name": None,
            "reservation_machine_name": None,
            "termination_result": None,
            "cancel_requested": False,
            "source_revisions": {"task": None, "attempt_digest": None},
            "authority_granted": False,
            "local_effects": [],
        }
    if operation_kind == "authority_terminal_publish":
        return {
            "outcome": "stale",
            "reason": "task_missing",
            "machine_name": "gpu-1",
            "task_id": request.parameters["task_id"],
            "attempt_id": request.parameters["attempt_id"],
            "attempt_number": request.parameters["attempt_number"],
            "fencing_token": request.parameters["fencing_token"],
            "reservation_id": request.parameters["reservation_id"],
            "reservation_machine_name": None,
            "process_identity": dict(request.parameters["process_identity"]),
            "mode": "active",
            "phase": "succeeded",
            "transition_reason": "completed",
            "exit_code": 0,
            "termination_result": None,
            "source_revisions": dict(request.source_revisions),
            "committed_revisions": {"task": None, "attempt_digest": None},
            "lifecycle_event": None,
            "transition_digest": request.parameters["transition_digest"],
            "authority_granted": False,
            "local_effects": [],
        }
    if operation_kind == "authority_running_publish":
        return {
            "machine_name": "gpu-1",
            "task_id": request.parameters["task_id"],
            "attempt_id": request.parameters["attempt_id"],
            "attempt_number": request.parameters["attempt_number"],
            "fencing_token": request.parameters["fencing_token"],
            "reservation_id": request.parameters["reservation_id"],
            "process_identity": dict(request.parameters["process_identity"]),
            "process_created_at": request.parameters["process_created_at"],
            "outcome": "processed",
            "reason": None,
            "transitioned_to_running": True,
            "authority_granted": False,
            "local_effects": [],
        }
    raise AssertionError(f"unhandled evidence for {operation_kind!r}")


def _setup_worker_runtime(
    tmp_path: Path, request: ProjectIORequest, *, active: bool = True
) -> tuple[Path, dict[str, Path], ProjectIOProcess]:
    runtime_root = tmp_path / "machine"
    paths = machine_runtime_paths(runtime_root)
    for key in ("project_io_root", "project_io_requests", "project_io_processes", "project_io_results", "locks"):
        paths[key].mkdir(parents=True, exist_ok=True)
    atomic_replace(paths["identity"], {"machine_runtime": {"instance_id": "inst-1", "runtime_id": _RUNTIME_ID}})
    pid = os.getpid()
    ticks = worker_module._process_start_time_ticks(pid)
    assert ticks is not None
    process = ProjectIOProcess(
        request=request,
        pid=pid,
        start_time_ticks=ticks,
        started_at="2026-09-28T00:00:00Z",
        state="running",
    )
    epoch = ProjectIOEpoch(
        protocol_version=PROJECT_IO_PROTOCOL_VERSION,
        runtime_id=_RUNTIME_ID,
        executor_epoch=_VALID_EPOCH,
        active=active,
        created_at="2026-09-28T00:00:00Z",
        completion_sequence=0,
    )
    atomic_replace(paths["project_io_requests"] / f"{request.request_id}.json", request.to_dict())
    atomic_replace(paths["project_io_processes"] / f"{request.request_id}.json", process.to_dict())
    atomic_replace(paths["project_io_epoch"], epoch.to_dict())
    return runtime_root, paths, process


def _rotate_epoch(paths: dict[str, Path], new_epoch: str = _ROTATED_EPOCH) -> None:
    epoch = ProjectIOEpoch(
        protocol_version=PROJECT_IO_PROTOCOL_VERSION,
        runtime_id=_RUNTIME_ID,
        executor_epoch=new_epoch,
        active=True,
        created_at="2026-09-28T00:00:02Z",
        completion_sequence=1,
    )
    atomic_replace(paths["project_io_epoch"], epoch.to_dict())


def test_worker_has_zero_mutable_false_flag_lists() -> None:
    targets = [
        _PROJECT_IO_DIR / "worker.py",
        _PROJECT_IO_DIR / "fence.py",
        _PROJECT_IO_DIR / "operations.py",
        *_PROJECT_IO_DIR.joinpath("handlers").glob("*.py"),
        _PROJECT_ROOT / "src/qqtools/plugins/qexp/agent/recovery_worker.py",
    ]
    found: list[str] = []
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.List)
                and len(node.elts) == 1
                and isinstance(node.elts[0], ast.Constant)
                and node.elts[0].value is False
            ):
                found.append(f"{path.name}:{node.lineno}")
    assert found == []


def test_operation_specs_partition_and_preserve_non_uniform_contracts() -> None:
    assert frozenset(OPERATION_SPECS) == PROJECT_IO_OPERATIONS
    mutating = {kind for kind, spec in OPERATION_SPECS.items() if spec.mutating}
    non_mutating = {kind for kind, spec in OPERATION_SPECS.items() if not spec.mutating}
    assert mutating == executor_module._OUTCOME_UNKNOWN_ON_WORKER_EXIT
    assert non_mutating == executor_module._RETRYABLE_ON_WORKER_EXIT

    idle_spec = OPERATION_SPECS["idle_decision_guard"]
    assert idle_spec.is_idle_decision_guard is True
    assert idle_spec.validate_binding is False
    assert idle_spec.idle_guard_runner is not None

    claim_spec = OPERATION_SPECS["scheduler_claim"]
    assert claim_spec.epoch_fence_policy == "reconcile_completed_claim"
    assert claim_spec.reconcile_flag == "reconcile_fenced_claim"
    assert claim_spec.replay_reconciler is not None
    assert claim_spec.error_status == "outcome_unknown"

    for kind, flag in (
        ("authority_orphan_recovery", "reconcile_authority_orphan_recovery"),
        ("authority_termination_commit", "reconcile_authority_termination_commit"),
        ("authority_terminal_publish", "reconcile_authority_terminal_publish"),
    ):
        spec = OPERATION_SPECS[kind]
        assert spec.supersedes_outcome_unknown is True
        assert spec.reconcile_flag == flag
        assert spec.replay_reconciler is not None

    cursor_spec = OPERATION_SPECS["scheduler_cursor_commit"]
    assert cursor_spec.outcome_unknown_reason == "project_io_scheduler_cursor_commit_failed"


def test_mutation_fence_sets_write_possible_via_fenced_mutations(tmp_path: Path) -> None:
    request = _make_request(tmp_path, "scheduler_cursor_commit")
    runtime_root, paths, _process = _setup_worker_runtime(tmp_path, request)
    shared_root = Path(request.canonical_shared_root)
    binding_ok = True
    fence = MutationFence(
        request=request,
        runtime_root=runtime_root,
        paths=paths,
        binding_checker=lambda: binding_ok,
    )

    assert fence.write_possible is False
    with fence.scope(shared_root):
        check_mutation_fence(shared_root / "ready" / "marker.json")
        assert fence.write_possible is True
        atomic_replace(shared_root / "ready" / "cursor.json", {"ok": True})

    fence_fenced = MutationFence(request=request, runtime_root=runtime_root, paths=paths)
    _rotate_epoch(paths)
    with fence_fenced.scope(shared_root):
        with pytest.raises(ExecutorEpochFenced):
            atomic_replace(shared_root / "ready" / "blocked.json", {"ok": False})
    assert fence_fenced.write_possible is False
    assert not (shared_root / "ready" / "blocked.json").exists()

    # Restore valid epoch, revoke binding, verify BindingAuthorityChanged before write.
    _rotate_epoch(paths, _VALID_EPOCH)
    binding_ok = False
    fence_binding = MutationFence(
        request=request,
        runtime_root=runtime_root,
        paths=paths,
        binding_checker=lambda: binding_ok,
    )
    with fence_binding.scope(shared_root):
        with pytest.raises(BindingAuthorityChanged):
            check_mutation_fence(shared_root / "ready" / "blocked-binding.json")
    assert fence_binding.write_possible is False


@pytest.mark.parametrize("operation_kind", sorted(PROJECT_IO_OPERATIONS))
def test_all_42_operations_normal_retryable_and_epoch_fenced(tmp_path: Path, operation_kind: str) -> None:
    spec = OPERATION_SPECS[operation_kind]

    # 1. Normal completion
    req_ok = _make_request(tmp_path / "ok", operation_kind)
    rt_ok, paths_ok, _proc_ok = _setup_worker_runtime(tmp_path / "ok", req_ok, active=True)
    expected = _completed_evidence(operation_kind, req_ok)
    with ExitStack() as stack:
        stack.enter_context(patch.object(worker_module, "validate_binding", return_value=expected))
        if spec.is_idle_decision_guard:
            sock_a, sock_b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            sock_a.close()
            stack.enter_context(
                patch("qqtools.plugins.qexp.agent.idle_guard_worker.serve_idle_decision_guard", return_value=None)
            )
            code = worker_module._run(rt_ok, req_ok.request_id, idle_guard_fd=sock_b.detach())
        else:
            patched_spec = replace(spec, handler=lambda *_args, **_kw: dict(expected))
            stack.enter_context(patch.dict(OPERATION_SPECS, {operation_kind: patched_spec}))
            code = worker_module._run(rt_ok, req_ok.request_id)
    assert code == 0
    res_ok = ProjectIOResult.from_dict(
        worker_module.read_json_limited(
            paths_ok["project_io_results"] / f"{req_ok.request_id}.json",
            max_bytes=65_536,
            record_type="project_io_result",
        )
    )
    assert res_ok.status == "completed"
    assert res_ok.reason_code is None

    # 2. Pre-write exception -> retryable_error (or outcome_unknown for scheduler_claim)
    req_err = _make_request(tmp_path / "err", operation_kind)
    rt_err, paths_err, _proc_err = _setup_worker_runtime(tmp_path / "err", req_err, active=True)
    with ExitStack() as stack:
        stack.enter_context(patch.object(worker_module, "validate_binding", return_value=expected))
        if spec.is_idle_decision_guard:
            code = worker_module._run(rt_err, req_err.request_id, idle_guard_fd=None)
        else:

            def _raise_boom(*_args, **_kw):
                raise OSError("boom")

            patched_spec = replace(spec, handler=_raise_boom)
            stack.enter_context(patch.dict(OPERATION_SPECS, {operation_kind: patched_spec}))
            code = worker_module._run(rt_err, req_err.request_id)
    assert code == 0
    res_err = ProjectIOResult.from_dict(
        worker_module.read_json_limited(
            paths_err["project_io_results"] / f"{req_err.request_id}.json",
            max_bytes=65_536,
            record_type="project_io_result",
        )
    )
    if operation_kind == "scheduler_claim":
        assert res_err.status == "outcome_unknown"
        assert res_err.reason_code == "project_io_outcome_unknown"
    else:
        assert res_err.status == "retryable_error"
        assert res_err.reason_code == spec.retryable_error_reason

    # 3. Pre-write epoch fence -> fenced
    req_fenced = _make_request(tmp_path / "fenced", operation_kind)
    rt_fenced, paths_fenced, _proc_fenced = _setup_worker_runtime(tmp_path / "fenced", req_fenced, active=False)
    if spec.is_idle_decision_guard:
        sock_a, sock_b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        sock_a.close()
        code = worker_module._run(rt_fenced, req_fenced.request_id, idle_guard_fd=sock_b.detach())
    else:
        code = worker_module._run(rt_fenced, req_fenced.request_id)
    assert code == 0
    res_fenced = ProjectIOResult.from_dict(
        worker_module.read_json_limited(
            paths_fenced["project_io_results"] / f"{req_fenced.request_id}.json",
            max_bytes=65_536,
            record_type="project_io_result",
        )
    )
    assert res_fenced.status == "fenced"
    assert res_fenced.reason_code == "project_io_executor_epoch_fenced"


@pytest.mark.parametrize(
    ("operation_kind", "expected_reason"),
    [
        ("scheduler_cursor_commit", "project_io_scheduler_cursor_commit_failed"),
        ("scheduler_launch_authorize", "project_io_outcome_unknown"),
    ],
)
@pytest.mark.parametrize("fence_point", ["mid_handler_fenced", "post_handler_before_publish_fenced"])
def test_post_write_epoch_change_reports_outcome_unknown_for_cursor_commit_and_launch_authorize(
    tmp_path: Path,
    operation_kind: str,
    expected_reason: str,
    fence_point: str,
) -> None:
    request = _make_request(tmp_path, operation_kind)
    runtime_root, paths, _process = _setup_worker_runtime(tmp_path, request, active=True)
    shared_root = Path(request.canonical_shared_root)
    completed = _completed_evidence(operation_kind, request)

    def handler_with_post_write_epoch_change(_req, _rt, handler_paths, fence):
        with fence.scope(shared_root):
            check_mutation_fence(shared_root / "mutated.json")
            assert fence.write_possible is True
            _rotate_epoch(handler_paths)
            if fence_point == "mid_handler_fenced":
                check_mutation_fence(shared_root / "second-write.json")
        return completed

    spec = operations_module.OperationSpec(
        **{
            **{f: getattr(OPERATION_SPECS[operation_kind], f) for f in OperationSpec_fields()},
            "handler": handler_with_post_write_epoch_change,
        }
    )
    with (
        patch.object(worker_module, "validate_binding", return_value={}),
        patch.dict(OPERATION_SPECS, {operation_kind: spec}),
    ):
        assert worker_module._run(runtime_root, request.request_id) == 0

    result = ProjectIOResult.from_dict(
        worker_module.read_json_limited(
            paths["project_io_results"] / f"{request.request_id}.json",
            max_bytes=65_536,
            record_type="project_io_result",
        )
    )
    assert result.status == "outcome_unknown"
    assert result.reason_code == expected_reason
    assert result.evidence == {}


def OperationSpec_fields() -> tuple[str, ...]:
    return tuple(operations_module.OperationSpec.__dataclass_fields__)


def test_scheduler_claim_epoch_fence_substages_and_reconcile_fenced_claim(tmp_path: Path) -> None:
    # 1. Epoch fence during claim_committed substage -> fenced
    req_claim = _make_request(tmp_path / "claim", "scheduler_claim")
    rt_claim, paths_claim, _proc_claim = _setup_worker_runtime(tmp_path / "claim", req_claim, active=True)

    def fence_during_claim(_req, _rt, _paths, fence):
        fence.mark_substage("claim_committed")
        _rotate_epoch(paths_claim)
        raise ExecutorEpochFenced

    claim_spec = operations_module.OperationSpec(
        **{
            **{f: getattr(OPERATION_SPECS["scheduler_claim"], f) for f in OperationSpec_fields()},
            "handler": fence_during_claim,
        }
    )
    with (
        patch.object(worker_module, "validate_binding", return_value={}),
        patch.dict(OPERATION_SPECS, {"scheduler_claim": claim_spec}),
    ):
        assert worker_module._run(rt_claim, req_claim.request_id) == 0
    res_claim = ProjectIOResult.from_dict(
        worker_module.read_json_limited(
            paths_claim["project_io_results"] / f"{req_claim.request_id}.json",
            max_bytes=65_536,
            record_type="project_io_result",
        )
    )
    assert res_claim.status == "fenced"
    assert res_claim.reason_code == "project_io_executor_epoch_fenced"

    # 2. Epoch fence during cursor_commit_started substage -> outcome_unknown
    req_cursor = _make_request(tmp_path / "cursor", "scheduler_claim")
    rt_cursor, paths_cursor, _proc_cursor = _setup_worker_runtime(tmp_path / "cursor", req_cursor, active=True)

    def fence_during_cursor(_req, _rt, _paths, fence):
        fence.mark_substage("cursor_commit_started")
        _rotate_epoch(paths_cursor)
        raise ExecutorEpochFenced

    cursor_spec = operations_module.OperationSpec(
        **{
            **{f: getattr(OPERATION_SPECS["scheduler_claim"], f) for f in OperationSpec_fields()},
            "handler": fence_during_cursor,
        }
    )
    with (
        patch.object(worker_module, "validate_binding", return_value={}),
        patch.dict(OPERATION_SPECS, {"scheduler_claim": cursor_spec}),
    ):
        assert worker_module._run(rt_cursor, req_cursor.request_id) == 0
    res_cursor = ProjectIOResult.from_dict(
        worker_module.read_json_limited(
            paths_cursor["project_io_results"] / f"{req_cursor.request_id}.json",
            max_bytes=65_536,
            record_type="project_io_result",
        )
    )
    assert res_cursor.status == "outcome_unknown"
    assert res_cursor.reason_code == "project_io_outcome_unknown"

    # 3. Completed claim across epoch change reconciles via reconcile_fenced_claim=True
    req_reconcile = _make_request(tmp_path / "reconcile", "scheduler_claim")
    rt_rec, paths_rec, proc_rec = _setup_worker_runtime(tmp_path / "reconcile", req_reconcile, active=True)
    _rotate_epoch(paths_rec)
    atomic_replace(paths_rec["project_io_processes"] / f"{req_reconcile.request_id}.json", proc_rec.to_dict())
    committed = {
        "outcome": "claimed",
        "attempt_id": "task-a-attempt-1",
        "attempt_number": 1,
        "fencing_token": 1,
        "reservation_id": "a" * 16,
        "gpu_ids": [0],
        "cpu_slots": 0,
    }
    from qqtools.plugins.qexp.agent.project_io.handlers import scheduler_ops

    with (
        patch.object(
            scheduler_ops,
            "load_root_config",
            return_value=SimpleNamespace(shared_root=Path(req_reconcile.canonical_shared_root)),
        ),
        patch.object(scheduler_ops, "_committed_claim_evidence", return_value=committed),
    ):
        assert worker_module._run(rt_rec, req_reconcile.request_id, reconcile_fenced_claim=True) == 0
    res_rec = ProjectIOResult.from_dict(
        worker_module.read_json_limited(
            paths_rec["project_io_results"] / f"{req_reconcile.request_id}.json",
            max_bytes=65_536,
            record_type="project_io_result",
        )
    )
    assert res_rec.status == "completed"
    assert dict(res_rec.evidence) == {**committed, "gpu_ids": (0,), "cursor_routes": None}
