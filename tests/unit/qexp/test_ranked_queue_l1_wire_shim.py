"""Unit tests for Stage 3B L1 wire-envelope shim (QQTOOLS-COMPAT-0037) and legacy purge boundaries."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.project_io.drivers.scheduler_dispatch import SchedulerDispatchDriver
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.project_io.fence import MutationFence
from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import (
    _scheduler_due_offer_noop,
    _scheduler_observe,
    _scheduler_primary_probe,
    _scheduler_quiescence_probe,
)
from qqtools.plugins.qexp.agent.project_io.handlers.upgrade_ops import _upgrade_service
from qqtools.plugins.qexp.agent.project_io.operations import OPERATION_SPECS
from qqtools.plugins.qexp.agent.project_io.protocol import (
    PROJECT_IO_OPERATIONS,
    PROJECT_IO_PROTOCOL_VERSION,
    ProjectIORequest,
    ProjectIOResult,
)
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.machine_config import init_shared_root
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.project_format import (
    PROJECT_FORMAT_VERSION,
    RANKED_QUEUE_CAPABILITY,
    schema_version_path,
    validate_project_format,
)
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace


def _legacy_initial_empty_probe_state() -> dict[str, object]:
    """Exact PrimaryProbeSession() initial payload emitted by v1.4.6 controllers."""
    return {
        "routes": {
            "shared": {"cursor": None, "revision": None, "is_complete": False, "recheck": None},
            "home": {"cursor": None, "revision": None, "is_complete": False, "recheck": None},
        },
        "pending_scopes": [],
        "next_recheck_scope": None,
    }


def _make_ranked_project(tmp_path: Path, machine: str = "g1") -> RootConfig:
    cfg = init_shared_root(tmp_path / "proj" / ".qexp", machine)
    validate_project_format(cfg)
    return cfg


def _make_runtime_and_executor(
    tmp_path: Path, cfg: RootConfig, machine: str = "g1"
) -> tuple[MachineRuntime, ProjectIOExecutor, tuple[object, str]]:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, machine)
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    executor = ProjectIOExecutor(runtime)
    epoch = executor.begin_epoch()
    return runtime, executor, (binding, epoch)


def test_purged_cursor_commit_and_due_offer_controller_methods_removed() -> None:
    assert "scheduler_cursor_commit" not in PROJECT_IO_OPERATIONS
    assert "scheduler_cursor_commit" not in OPERATION_SPECS
    assert not hasattr(ProjectIOExecutor, "prepare_scheduler_cursor_commit")
    assert not hasattr(ProjectIOExecutor, "prepare_scheduler_due_offer")
    assert not hasattr(ProjectIOExecutor, "reset_ambiguous_cursor_commit_for_retry")
    assert not hasattr(ProjectIOExecutor, "resolve_stale_cursor_commit")
    assert not hasattr(SchedulerDispatchDriver, "advance_scheduler_cursor_commits")
    assert not hasattr(SchedulerDispatchDriver, "advance_scheduler_due_offers")
    assert not hasattr(ProjectIOController, "advance_scheduler_cursor_commits")
    assert not hasattr(ProjectIOController, "advance_scheduler_due_offers")


def test_l1_shim_scheduler_observe_optional_cursor_namespace(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path)
    runtime, executor, (binding, epoch) = _make_runtime_and_executor(tmp_path, cfg)
    try:
        # v1.5.0 controller omits cursor_namespace.
        req_v15 = executor.prepare_scheduler_observe(
            binding,
            0,
            lane="gpu",
            admission_role="primary",
            free_capacity=4,
        )
        assert "cursor_namespace" not in req_v15.parameters
        ev_v15 = _scheduler_observe(req_v15, runtime.root)
        res_v15 = ProjectIOResult(
            request=req_v15,
            status="completed",
            reason_code=None,
            completed_at=utc_now(),
            evidence=ev_v15,
        )
        assert res_v15.evidence["scheduling_model"] == "ranked_queue_v1"
        assert res_v15.evidence["cursor"] is None

        # v1.4.6 controller includes cursor_namespace (QQTOOLS-COMPAT-0037).
        req_v146 = ProjectIORequest(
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
            parameters={
                "machine_name": "g1",
                "lane": "gpu",
                "admission_role": "primary",
                "cursor_namespace": f"scheduler-{binding.project_id}-primary-gpu",
                "free_capacity": 4,
            },
        )
        ev_v146 = _scheduler_observe(req_v146, runtime.root)
        res_v146 = ProjectIOResult(
            request=req_v146,
            status="completed",
            reason_code=None,
            completed_at=utc_now(),
            evidence=ev_v146,
        )
        assert res_v146.evidence["scheduling_model"] == "ranked_queue_v1"

        # Legacy cursor_v1 observation evidence must fail closed.
        with pytest.raises(ValueError, match="ranked_queue_v1"):
            ProjectIOResult(
                request=req_v15,
                status="completed",
                reason_code=None,
                completed_at=utc_now(),
                evidence={
                    "outcome": "none",
                    "reason": "no_candidate",
                    "source_revisions": {"ready_index": 0},
                    "candidate": None,
                    "cursor": None,
                },
            )
    finally:
        executor.shutdown()


def test_l1_shim_scheduler_claim_optional_null_cursor_and_rejects_legacy_cursor(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path)
    _runtime, executor, (binding, epoch) = _make_runtime_and_executor(tmp_path, cfg)
    try:
        req_id = uuid.uuid4().hex
        candidate = {
            "scheduling_model": "ranked_queue_v1",
            "kind": "ready_v3_bucket_entry",
            "task_id": "task-a",
            "task_revision": 1,
            "attempt_number": 1,
            "attempt_id": "task-a-attempt-1",
            "fencing_token": 1,
            "lane": "gpu",
            "requested_gpus": 1,
            "requested_cpus": 0,
            "admission_role": "primary",
            "bucket_key": "000000",
            "bucket_revision": 0,
            "queue_rank": 1,
            "ready_generation": 1,
            "group_name": None,
            "group_revision": None,
            "group_dispatch_epoch": None,
            "group_worker_set_epoch": None,
            "worker_state_epoch": None,
            "worker_scheduling_role": None,
            "gpu_limit_gpus": None,
        }
        offer = {
            "offer_id": "a" * 16,
            "acquisition_id": "b" * 16,
            "reservation_id": "a" * 16,
            "executor_epoch": epoch,
            "request_id": req_id,
            "project_id": binding.project_id,
            "shared_root": str(binding.shared_root),
            "registration_generation": binding.registration_generation,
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
        }
        base_kwargs = {
            "protocol_version": PROJECT_IO_PROTOCOL_VERSION,
            "runtime_id": executor.runtime_id,
            "executor_epoch": epoch,
            "request_id": req_id,
            "operation_kind": "scheduler_claim",
            "project_id": binding.project_id,
            "canonical_shared_root": str(binding.shared_root),
            "registration_generation": binding.registration_generation,
            "registry_revision": 0,
            "source_revisions": {"ready_v3_index": 0},
            "provisional_offer_id": "a" * 16,
            "prepared_at": utc_now(),
        }

        # v1.5.0 omits cursor; v1.4.6 sends cursor: None.
        req_no_cursor = ProjectIORequest(
            **base_kwargs,
            parameters={
                "machine_name": "g1",
                "lane": "gpu",
                "admission_role": "primary",
                "candidate": candidate,
                "offer": offer,
            },
        )
        req_null_cursor = ProjectIORequest(
            **base_kwargs,
            parameters={
                "machine_name": "g1",
                "lane": "gpu",
                "admission_role": "primary",
                "candidate": candidate,
                "offer": offer,
                "cursor": None,
            },
        )
        assert req_no_cursor.parameters["candidate"]["scheduling_model"] == "ranked_queue_v1"
        assert req_null_cursor.parameters["cursor"] is None

        # Non-null legacy cursor must fail closed.
        with pytest.raises(ValueError, match="legacy cursor"):
            ProjectIORequest(
                **base_kwargs,
                parameters={
                    "machine_name": "g1",
                    "lane": "gpu",
                    "admission_role": "primary",
                    "candidate": candidate,
                    "offer": offer,
                    "cursor": {"namespace": "bad", "routes": {}},
                },
            )
    finally:
        executor.shutdown()


def test_l1_shim_accepts_initial_empty_legacy_probe_state_on_slice_1_only(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path)
    runtime, executor, (binding, epoch) = _make_runtime_and_executor(tmp_path, cfg)
    try:
        legacy_empty = _legacy_initial_empty_probe_state()

        # 1. scheduler_primary_probe
        req_primary = ProjectIORequest(
            protocol_version=PROJECT_IO_PROTOCOL_VERSION,
            runtime_id=executor.runtime_id,
            executor_epoch=epoch,
            request_id=uuid.uuid4().hex,
            operation_kind="scheduler_primary_probe",
            project_id=binding.project_id,
            canonical_shared_root=str(binding.shared_root),
            registration_generation=binding.registration_generation,
            registry_revision=0,
            source_revisions={},
            provisional_offer_id=None,
            prepared_at=utc_now(),
            parameters={
                "machine_name": "g1",
                "lane": "gpu",
                "round_id": "0" * 32,
                "phase": "scan",
                "capacity_digest": "1" * 64,
                "visible_capacity": 4,
                "free_capacity": 4,
                "group_gpu_usage": {},
                "probe_state": legacy_empty,
            },
        )
        ev_primary = _scheduler_primary_probe(req_primary, runtime.root)
        res_primary = ProjectIOResult(
            request=req_primary,
            status="completed",
            reason_code=None,
            completed_at=utc_now(),
            evidence=ev_primary,
        )
        assert res_primary.evidence["scheduling_model"] == "ranked_queue_v1"
        assert res_primary.evidence["demand"] == "no_primary_demand"
        assert res_primary.evidence["route_revisions"] is None
        assert res_primary.evidence["emptiness_witness"]["earliest_offer_deadline_utc"] is None

        # 2. scheduler_quiescence_probe & 3. idle_job_probe
        for kind, extra in (
            ("scheduler_quiescence_probe", {}),
            ("idle_job_probe", {"gpu_capacity": 4, "cpu_capacity": 8}),
        ):
            req_q = ProjectIORequest(
                protocol_version=PROJECT_IO_PROTOCOL_VERSION,
                runtime_id=executor.runtime_id,
                executor_epoch=epoch,
                request_id=uuid.uuid4().hex,
                operation_kind=kind,
                project_id=binding.project_id,
                canonical_shared_root=str(binding.shared_root),
                registration_generation=binding.registration_generation,
                registry_revision=0,
                source_revisions={},
                provisional_offer_id=None,
                prepared_at=utc_now(),
                parameters={"machine_name": "g1", "probe_state": legacy_empty, **extra},
            )
            ev_q = _scheduler_quiescence_probe(req_q, runtime.root)
            res_q = ProjectIOResult(
                request=req_q,
                status="completed",
                reason_code=None,
                completed_at=utc_now(),
                evidence=ev_q,
            )
            assert res_q.evidence["scheduling_model"] == "ranked_queue_v1"
            assert res_q.evidence["state"] == "quiescent"

        # Non-initial legacy probe_state (e.g., is_complete=True or recheck!=None) must fail closed.
        non_empty_legacy = _legacy_initial_empty_probe_state()
        non_empty_legacy["routes"]["shared"]["is_complete"] = True  # type: ignore[index]
        for kind, params in (
            (
                "scheduler_primary_probe",
                {
                    "machine_name": "g1",
                    "lane": "gpu",
                    "round_id": "0" * 32,
                    "phase": "scan",
                    "capacity_digest": "1" * 64,
                    "visible_capacity": 4,
                    "free_capacity": 4,
                    "group_gpu_usage": {},
                    "probe_state": non_empty_legacy,
                },
            ),
            ("scheduler_quiescence_probe", {"machine_name": "g1", "probe_state": non_empty_legacy}),
            (
                "idle_job_probe",
                {"machine_name": "g1", "probe_state": non_empty_legacy, "gpu_capacity": 4, "cpu_capacity": 8},
            ),
        ):
            with pytest.raises(ValueError):
                ProjectIORequest(
                    protocol_version=PROJECT_IO_PROTOCOL_VERSION,
                    runtime_id=executor.runtime_id,
                    executor_epoch=epoch,
                    request_id=uuid.uuid4().hex,
                    operation_kind=kind,
                    project_id=binding.project_id,
                    canonical_shared_root=str(binding.shared_root),
                    registration_generation=binding.registration_generation,
                    registry_revision=0,
                    source_revisions={},
                    provisional_offer_id=None,
                    prepared_at=utc_now(),
                    parameters=params,
                )
    finally:
        executor.shutdown()


def test_l1_shim_scheduler_due_offer_worker_noop(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path)
    runtime, executor, (binding, epoch) = _make_runtime_and_executor(tmp_path, cfg)
    try:
        req = ProjectIORequest(
            protocol_version=PROJECT_IO_PROTOCOL_VERSION,
            runtime_id=executor.runtime_id,
            executor_epoch=epoch,
            request_id=uuid.uuid4().hex,
            operation_kind="scheduler_due_offer",
            project_id=binding.project_id,
            canonical_shared_root=str(binding.shared_root),
            registration_generation=binding.registration_generation,
            registry_revision=0,
            source_revisions={},
            provisional_offer_id=None,
            prepared_at=utc_now(),
            parameters={"machine_name": "g1"},
        )
        fence = MutationFence(request=req, runtime_root=runtime.root, paths=executor.paths)
        ev = _scheduler_due_offer_noop(req, runtime.root, executor.paths, fence)
        assert ev == {"outcome": "noop", "reason": "no_due_deadline", "task_id": None}
        spec_ev = OPERATION_SPECS["scheduler_due_offer"].invoke(
            req,
            runtime.root,
            executor.paths,
            fence,
            binding_evidence=None,
            replay_active=False,
            active_executor_epoch=epoch,
        )
        assert spec_ev == ev
        res = ProjectIOResult(
            request=req,
            status="completed",
            reason_code=None,
            completed_at=utc_now(),
            evidence=spec_ev,
        )
        assert res.evidence["outcome"] == "noop"
    finally:
        executor.shutdown()


def test_l1_shim_executor_tolerates_prior_incarnation_v146_restart_replay(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "g1")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    executor = ProjectIOExecutor(runtime)
    executor._ensure_layout()

    prior_epoch = "a" * 32
    atomic_replace(
        executor.paths["project_io_epoch"],
        {
            "project_io_epoch": {
                "protocol_version": PROJECT_IO_PROTOCOL_VERSION,
                "runtime_id": executor.runtime_id,
                "executor_epoch": prior_epoch,
                "active": True,
                "completion_sequence": 7,
            }
        },
    )

    # 1. Prior-epoch scheduler_cursor_commit request + result + absent process.
    cc_id = "1" * 32
    cc_req = {
        "protocol_version": PROJECT_IO_PROTOCOL_VERSION,
        "runtime_id": executor.runtime_id,
        "executor_epoch": prior_epoch,
        "request_id": cc_id,
        "operation_kind": "scheduler_cursor_commit",
        "project_id": binding.project_id,
        "canonical_shared_root": str(binding.shared_root),
        "registration_generation": binding.registration_generation,
        "registry_revision": 0,
        "source_revisions": {"ready_index": 1},
        "provisional_offer_id": None,
        "prepared_at": utc_now(),
        "parameters": {
            "machine_name": "g1",
            "cursor": {
                "namespace": f"scheduler-{binding.project_id}-primary-gpu",
                "routes": {
                    "home": {
                        "observed": {"catalog_page": None, "partition": None, "after_name": None, "revision": 0},
                        "next": {"catalog_page": None, "partition": None, "after_name": None, "revision": 1},
                    },
                    "shared": {
                        "observed": {"catalog_page": None, "partition": None, "after_name": None, "revision": 0},
                        "next": {"catalog_page": None, "partition": None, "after_name": None, "revision": 1},
                    },
                },
            },
        },
    }
    atomic_replace(executor.paths["project_io_requests"] / f"{cc_id}.json", {"project_io_request": cc_req})
    atomic_replace(
        executor.paths["project_io_results"] / f"{cc_id}.json",
        {
            "project_io_result": {
                "request": cc_req,
                "status": "completed",
                "reason_code": None,
                "completed_at": utc_now(),
                "scan_yield": None,
                "evidence": {"routes": {"home": "committed", "shared": "committed"}},
            }
        },
    )
    atomic_replace(
        executor.paths["project_io_processes"] / f"{cc_id}.json",
        {
            "project_io_process": {
                **cc_req,
                "pid": 999_999_991,
                "start_time_ticks": 12345,
                "started_at": utc_now(),
                "state": "running",
            }
        },
    )

    # 2. Prior-epoch cursor_v1 scheduler_observe request + result.
    obs_id = "2" * 32
    obs_req = {
        "protocol_version": PROJECT_IO_PROTOCOL_VERSION,
        "runtime_id": executor.runtime_id,
        "executor_epoch": prior_epoch,
        "request_id": obs_id,
        "operation_kind": "scheduler_observe",
        "project_id": binding.project_id,
        "canonical_shared_root": str(binding.shared_root),
        "registration_generation": binding.registration_generation,
        "registry_revision": 0,
        "source_revisions": {},
        "provisional_offer_id": None,
        "prepared_at": utc_now(),
        "parameters": {
            "machine_name": "g1",
            "lane": "gpu",
            "admission_role": "primary",
            "cursor_namespace": f"scheduler-{binding.project_id}-primary-gpu",
        },
    }
    atomic_replace(executor.paths["project_io_requests"] / f"{obs_id}.json", {"project_io_request": obs_req})
    atomic_replace(
        executor.paths["project_io_results"] / f"{obs_id}.json",
        {
            "project_io_result": {
                "request": obs_req,
                "status": "completed",
                "reason_code": None,
                "completed_at": utc_now(),
                "scan_yield": None,
                "evidence": {
                    "outcome": "none",
                    "reason": "no_candidate",
                    "source_revisions": {"ready_index": 1},
                    "candidate": None,
                    "cursor": cc_req["parameters"]["cursor"],
                },
            }
        },
    )

    try:
        new_epoch = executor.begin_epoch()
        assert new_epoch != prior_epoch
        status = executor.status_view()
        assert status["envelope"] == "healthy"
        assert status["executor_epoch"] == new_epoch
        assert executor.unresolved_requests() == ()
        assert not (executor.paths["project_io_requests"] / f"{cc_id}.json").exists()
        assert not (executor.paths["project_io_requests"] / f"{obs_id}.json").exists()
        assert not (executor.paths["project_io_results"] / f"{cc_id}.json").exists()
        assert not (executor.paths["project_io_results"] / f"{obs_id}.json").exists()
        assert not (executor.paths["project_io_processes"] / f"{cc_id}.json").exists()

        # Negative test: corrupt / foreign-operation record must still fail closed.
        bad_id = "3" * 32
        (executor.paths["project_io_requests"] / f"{bad_id}.json").write_text(
            json.dumps({"project_io_request": {**cc_req, "request_id": bad_id, "operation_kind": "bogus_op"}}),
            encoding="utf-8",
        )
        executor.begin_epoch()
        assert executor.status_view()["envelope"] == "unknown"
    finally:
        executor.shutdown()


def test_upgrade_ops_peer_gated_legacy_activation(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.runtime.paths import machine_registration_path
    from qqtools.plugins.qexp.runtime.project_format import project_id as compute_project_id

    cfg = _make_ranked_project(tmp_path)
    shared_root = cfg.shared_root
    pid = compute_project_id(shared_root)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "g1")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)

    def _write_peer(machine_name: str, caps: list[str]) -> None:
        if machine_name != "g1":
            atomic_replace(
                machine_registration_path(shared_root, machine_name),
                {
                    "registration": {
                        "version": 1,
                        "project_id": pid,
                        "shared_root": str(shared_root),
                        "machine_name": machine_name,
                        "generation": "gen-g2",
                        "runtime_instance_id": "inst-g2",
                        "runtime_root": str(tmp_path / "g2-rt"),
                        "state": "eligible",
                        "eligibility_expires_at": "2099-01-01T00:00:00Z",
                        "registered_at": utc_now(),
                        "recovery_prepared": True,
                    }
                },
            )
        atomic_replace(
            shared_paths(shared_root)["machines"] / machine_name / "state" / "agent.json",
            {
                "agent": {
                    "machine_name": machine_name,
                    "registration_generation": binding.registration_generation if machine_name == "g1" else "gen-g2",
                    "observed_state": "active",
                    "heartbeat_at": utc_now(),
                    "heartbeat_interval_seconds": 10.0,
                    "writer_capabilities": caps,
                }
            },
        )

    _write_peer("g1", [RANKED_QUEUE_CAPABILITY])
    _write_peer("g2", [])

    # Downgrade schema.json to un-activated legacy scheduling schema,
    # simulating a Project created before ranked_queue_v1 activation on a registered host.
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": ["task-events-v2"],
            }
        },
    )

    executor = ProjectIOExecutor(runtime)
    epoch = executor.begin_epoch()
    registry_revision, _ = runtime.load_registry()
    try:
        req = ProjectIORequest(
            protocol_version=PROJECT_IO_PROTOCOL_VERSION,
            runtime_id=executor.runtime_id,
            executor_epoch=epoch,
            request_id=uuid.uuid4().hex,
            operation_kind="upgrade_service",
            project_id=binding.project_id,
            canonical_shared_root=str(binding.shared_root),
            registration_generation=binding.registration_generation,
            registry_revision=registry_revision,
            source_revisions={},
            provisional_offer_id=None,
            prepared_at=utc_now(),
            parameters={"machine_name": "g1"},
        )
        fence = MutationFence(request=req, runtime_root=runtime.root, paths=executor.paths)
        waiting = _upgrade_service(req, runtime.root, executor.paths, fence)
        assert waiting["state"] == "waiting"
        assert waiting["admission_blocked"] is True
        assert waiting["migration"]["blocker"] == "peers_missing_ranked_queue_v1"
        assert waiting["migration"]["machines"] == ["g2"]
        res = ProjectIOResult(
            request=req,
            status="completed",
            reason_code=None,
            completed_at=utc_now(),
            evidence=waiting,
        )
        assert res.evidence["state"] == "waiting"

        # Now upgrade peer g2 to advertise ranked_queue_v1 and retry _upgrade_service.
        _write_peer("g2", [RANKED_QUEUE_CAPABILITY])
        completed = _upgrade_service(req, runtime.root, executor.paths, fence)
        assert completed["admission_blocked"] is False
        validate_project_format(cfg)
    finally:
        executor.shutdown()
