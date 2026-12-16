"""Wave 4 Card D1 production E2E & alternate QueueProvider decoupling tests."""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent import dispatch_loop
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.project_io.drivers.scheduler_dispatch import RetainedCandidate, SchedulerDispatchDriver
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import (
    _scheduler_observe,
    _scheduler_primary_probe,
    _scheduler_verify_primary_emptiness,
)
from qqtools.plugins.qexp.agent.project_io.protocol import (
    PROJECT_IO_PROTOCOL_VERSION,
    ProjectIORequest,
    ValidationIdentity,
)
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.queue_providers import get_queue_provider, override_queue_provider
from qqtools.plugins.qexp.runtime.admission_contexts import LockedMutationContext, ProjectReadContext
from qqtools.plugins.qexp.runtime.admission_factories import open_locked_mutation_context, open_read_context
from qqtools.plugins.qexp.runtime.project_format import project_id
from qqtools.plugins.qexp.runtime.queue_contracts import (
    ActivityResult,
    Candidate,
    CandidateValidation,
    Exhausted,
    MachineView,
    PrimaryDemandResult,
    QueueProviderProtocol,
    RecoveryOutcome,
    RepairRequired,
    RepairScope,
    Selected,
    SelectionContext,
    SelectionResult,
    WitnessVerification,
)
from qqtools.plugins.qexp.runtime.ready_v3 import ReadyIndex, has_dirty_markers, write_dirty_marker
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.scheduling.grants import BorrowAdmissionGrant
from tests.helpers.qexp.resources import track_and_shutdown_project_io_executors
from tests.helpers.qexp.worker_diagnostics import describe_project_io_workers

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.fixture(autouse=True)
def _cleanup_executors(monkeypatch: pytest.MonkeyPatch):
    yield from track_and_shutdown_project_io_executors(monkeypatch)


def _register_project(tmp_path: Path, name: str, runtime: MachineRuntime):
    cfg = init_shared_root(tmp_path / name / ".qexp", "gpu-1", runtime_root=runtime.root)
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    revision, bindings = runtime.load_registry()
    return cfg, binding, revision, bindings


def _advance_until_validated(controller: ProjectIOController, bindings, revision: int) -> None:
    target_ids = {b.project_id for b in bindings}
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        validated = controller.advance_binding_validation(bindings, revision)
        if target_ids.issubset(validated):
            return
        time.sleep(0.02)
    raise AssertionError(f"bindings did not validate: {describe_project_io_workers(controller.executor)}")


def _observe_working_set_activation(
    runtime: MachineRuntime, controller: ProjectIOController, bindings, revision: int
) -> None:
    runtime.working_set.reconcile(bindings, revision=revision)
    selected = {b.project_id for b in bindings}
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        dispatch_loop._advance_activation_working_set(runtime, controller, revision, bindings)
        states = [
            runtime.working_set._states[runtime.working_set._identity(b)] for b in bindings if b.project_id in selected
        ]
        pending = [
            req
            for req in controller.executor.unresolved_requests()
            if req.project_id in selected and req.operation_kind.startswith("activation_")
        ]
        if (
            states
            and not pending
            and all(
                s.consumer_registered and s.activation_observed and not s.observation_due and not s.unknown
                for s in states
            )
        ):
            return
        time.sleep(0.02)
    raise AssertionError(f"activation not observed: {describe_project_io_workers(controller.executor)}")


def _collect_observations_for_all(
    controller: ProjectIOController,
    bindings,
    revision: int,
    *,
    lane: str = "gpu",
    admission_role: str = "primary",
    free_capacity: int = 2,
) -> dict[str, dict]:
    collected: dict[str, dict] = {}
    target_ids = {b.project_id for b in bindings}
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        batch = controller.advance_scheduler_observations(
            bindings,
            revision,
            lane=lane,
            admission_role=admission_role,
            free_capacity=free_capacity,
        )
        for pid, ev in batch.items():
            collected[pid] = dict(ev)
        if target_ids.issubset(collected):
            return collected
        time.sleep(0.02)
    raise AssertionError(
        f"only observed {set(collected)} of {target_ids}: {describe_project_io_workers(controller.executor)}"
    )


class _FifoTestQueueProvider:
    """Minimal alternate QueueProvider with non-ranked evidence and witness keys."""

    def __init__(self, *, task_id: str, expected_epoch: int = 7) -> None:
        self._task_id = task_id
        self._expected_epoch = expected_epoch
        self.select_calls = 0
        self.validate_calls = 0
        self.verify_calls = 0

    @property
    def provider_name(self) -> str:
        return "fifo_test_v1"

    def select_next(
        self,
        read_ctx: ProjectReadContext,
        selection_ctx: SelectionContext,
        machine_view: MachineView,
        continuation: Mapping[str, Any] | None = None,
    ) -> SelectionResult:
        del machine_view, continuation
        self.select_calls += 1
        task = load_task(read_ctx.config, self._task_id)
        if task.state.get("projection") != "queued" or selection_ctx.free_capacity < 1:
            return SelectionResult(outcome=Exhausted())
        candidate = Candidate(
            task_id=task.task_id,
            task_revision=int(task.meta["revision"]),
            ready_generation=task.ready_generation,
            lane=selection_ctx.lane,
            admission_role=selection_ctx.admission_role,
            requested_gpus=1 if selection_ctx.lane == "gpu" else 0,
            requested_cpus=0 if selection_ctx.lane == "gpu" else 1,
            attempt_number=1,
            attempt_id=f"{task.task_id}-attempt-1",
            fencing_token=1,
        )
        return SelectionResult(
            outcome=Selected(
                candidate=candidate,
                queue_evidence={"fifo_slot": 1, "custom_tag": "alt_provider"},
            )
        )

    def validate_candidate_locked(
        self,
        locked_ctx: LockedMutationContext,
        candidate: Candidate,
        queue_evidence: Mapping[str, Any],
        machine_view: MachineView,
    ) -> CandidateValidation:
        del machine_view
        self.validate_calls += 1
        task = load_task(locked_ctx.config, candidate.task_id)
        if task.state.get("projection") != "queued" or queue_evidence.get("fifo_slot") != 1:
            return CandidateValidation(valid=False, reason="stale_fifo_slot")
        return CandidateValidation(valid=True)

    def probe_primary_demand(
        self,
        read_ctx: ProjectReadContext,
        machine_view: MachineView,
        free_cap: int,
        lane: Literal["gpu", "cpu"],
        continuation: Mapping[str, Any] | None = None,
    ) -> PrimaryDemandResult:
        del read_ctx, machine_view, free_cap, lane, continuation
        return PrimaryDemandResult(
            has_primary_demand=False,
            is_locally_valid=True,
            proof={
                "scheduling_model": "fifo_test_v1",
                "fifo_epoch": self._expected_epoch,
                "limit_blocked_group_usage": {},
            },
            reason="no_primary_demand",
        )

    def probe_quiescence(
        self,
        read_ctx: ProjectReadContext,
        machine_view: MachineView,
        free_cap: int,
        mode: str,
        continuation: Mapping[str, Any] | None = None,
    ) -> ActivityResult:
        del read_ctx, machine_view, free_cap, mode, continuation
        return ActivityResult(idle_job=True, scheduling_readiness="quiescent", quiescent=True, reason="quiescent")

    def verify_witness(
        self,
        read_ctx: ProjectReadContext,
        witness: Mapping[str, Any],
    ) -> WitnessVerification:
        del read_ctx
        self.verify_calls += 1
        valid = witness.get("scheduling_model") == "fifo_test_v1" and witness.get("fifo_epoch") == self._expected_epoch
        return WitnessVerification(valid=valid, reason=None if valid else "fifo_epoch_mismatch")

    def prepare_projection_locked(
        self,
        locked_ctx: LockedMutationContext,
        *,
        task_ids: Sequence[str],
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        del locked_ctx, task_ids, metadata
        return "fifo-op"

    def publish_projection_locked(
        self,
        locked_ctx: LockedMutationContext,
        *,
        before_snapshot: Mapping[str, Any] | None = None,
        after_snapshot: Mapping[str, Any] | None = None,
    ) -> None:
        del locked_ctx, before_snapshot, after_snapshot

    def recover_projection_locked(self, locked_ctx: LockedMutationContext) -> RecoveryOutcome:
        del locked_ctx
        return RecoveryOutcome.CLEAN

    def allocate_ranks_locked(self, locked_ctx: LockedMutationContext, count: int) -> tuple[int, ...]:
        del locked_ctx
        return tuple(range(1, count + 1))

    def run_maintenance_locked(
        self,
        locked_ctx: LockedMutationContext,
        *,
        scope: RepairScope | None = None,
    ) -> RecoveryOutcome:
        del locked_ctx, scope
        return RecoveryOutcome.CLEAN

    def check_health(self, read_ctx: ProjectReadContext) -> list[Any]:
        del read_ctx
        return []


def test_production_controller_worker_subprocess_select_and_claim(tmp_path: Path) -> None:
    """E2E #1: Real controller + worker subprocess + Project filesystem production flow."""
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision, bindings = _register_project(tmp_path, "prod-proj", runtime)
    task = submit(cfg, ["echo", "prod"], working_dir=tmp_path, requested_gpus=1)

    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    controller = ProjectIOController(runtime, executor)
    runtime.project_io_executor = executor
    runtime.project_io_controller = controller
    try:
        _advance_until_validated(controller, bindings, revision)
        _observe_working_set_activation(runtime, controller, bindings, revision)

        observed = _collect_observations_for_all(
            controller, bindings, revision, lane="gpu", admission_role="primary", free_capacity=1
        )
        ev = observed[binding.project_id]
        assert ev["outcome"] == "candidate"
        assert ev["reason"] == "candidate_ready"
        assert ev["candidate"]["task_id"] == task.task_id

        deadline = time.monotonic() + 8.0
        claimed: dict[str, Any] = {}
        while time.monotonic() < deadline:
            claimed.update(
                controller.advance_scheduler_claims(
                    bindings,
                    revision,
                    lane="gpu",
                    admission_role="primary",
                    observations=observed,
                    available_gpu_ids=[0],
                    available_cpu_slots=0,
                )
            )
            if binding.project_id in claimed:
                break
            time.sleep(0.02)
        assert binding.project_id in claimed
        assert claimed[binding.project_id]["outcome"] == "claimed"
        assert load_task(cfg, task.task_id).state["projection"] in {"claimed", "running"}
    finally:
        executor.shutdown()


def test_alternate_provider_statically_bound_select_claim_and_verify_witness(tmp_path: Path) -> None:
    """E2E #2: Alternate QueueProvider runs select_next -> Claim -> verify_witness with non-ranked keys."""
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision, bindings = _register_project(tmp_path, "alt-proj", runtime)
    task = submit(cfg, ["echo", "alt"], working_dir=tmp_path, requested_gpus=1)

    alt_provider = _FifoTestQueueProvider(task_id=task.task_id, expected_epoch=7)
    assert isinstance(alt_provider, QueueProviderProtocol)

    with override_queue_provider(alt_provider):
        assert get_queue_provider() is alt_provider

        rt_id = "a" * 64
        ep_id = "b" * 32
        obs_req = ProjectIORequest(
            protocol_version=PROJECT_IO_PROTOCOL_VERSION,
            runtime_id=rt_id,
            executor_epoch=ep_id,
            request_id="1" * 32,
            operation_kind="scheduler_observe",
            project_id=binding.project_id,
            canonical_shared_root=str(cfg.shared_root),
            registration_generation=binding.registration_generation,
            registry_revision=revision,
            source_revisions={},
            provisional_offer_id=None,
            prepared_at="2026-12-14T00:00:00Z",
            parameters={
                "machine_name": "gpu-1",
                "lane": "gpu",
                "admission_role": "primary",
                "free_capacity": 1,
                "group_gpu_usage": {},
                "ranked_continuation": None,
            },
        )
        # Bypass claim_binding_is_current for isolated in-process RPC call.
        from qqtools.plugins.qexp.agent.project_io.handlers import scheduler_ops as ops_mod

        orig_binding_check = ops_mod.claim_binding_is_current
        ops_mod.claim_binding_is_current = lambda *_a, **_kw: True
        try:
            obs_evidence = _scheduler_observe(obs_req, runtime.root)
        finally:
            ops_mod.claim_binding_is_current = orig_binding_check

        assert obs_evidence["scheduling_model"] == "fifo_test_v1"
        assert obs_evidence["outcome"] == "candidate"
        assert obs_evidence["candidate"]["fifo_slot"] == 1
        assert obs_evidence["candidate"]["custom_tag"] == "alt_provider"

        # Feed non-ranked evidence directly into SchedulerDispatchDriver.advance_scheduler_claims
        executor = ProjectIOExecutor(runtime)
        executor.begin_epoch()
        controller = ProjectIOController(runtime, executor)
        runtime.project_io_executor = executor
        runtime.project_io_controller = controller
        started_claims: list[ProjectIORequest] = []
        try:
            _advance_until_validated(controller, bindings, revision)
            _observe_working_set_activation(runtime, controller, bindings, revision)

            orig_prepare_claim = executor.prepare_scheduler_claim

            def _capture_prepare_claim(binding_obj, reg_rev, *, candidate, offer, lane, admission_role, **kwargs):
                started_claims.append(dict(candidate))
                l0_candidate = {k: v for k, v in candidate.items() if k not in {"fifo_slot", "custom_tag"}}
                return orig_prepare_claim(
                    binding_obj,
                    reg_rev,
                    candidate={
                        **l0_candidate,
                        "scheduling_model": "ranked_queue_v1",
                        "kind": "ready_v3_bucket_entry",
                        "queue_rank": 1,
                        "bucket_key": "machine.gpu-1/pin.gpu-1.gpu.1",
                        "bucket_revision": 1,
                    },
                    offer=offer,
                    lane=lane,
                    admission_role=admission_role,
                    **kwargs,
                )

            executor.prepare_scheduler_claim = _capture_prepare_claim  # type: ignore[method-assign]
            executor.start_request = lambda _req: None  # type: ignore[method-assign]
            driver = controller._scheduler_driver
            ident = controller._services.binding_identity(
                binding, revision, controller._services.observed_executor_epoch
            )
            assert ident is not None
            driver.observations[driver.observation_service_key(ident, "gpu", "primary")] = RetainedCandidate(
                obs_evidence
            )
            for _ in range(5):
                controller.advance_scheduler_claims(
                    bindings,
                    revision,
                    lane="gpu",
                    admission_role="primary",
                    observations={binding.project_id: obs_evidence},
                    available_gpu_ids=[0],
                    available_cpu_slots=0,
                )
                if started_claims:
                    break
            assert len(started_claims) == 1
            assert started_claims[0]["fifo_slot"] == 1
            assert started_claims[0]["custom_tag"] == "alt_provider"
        finally:
            executor.shutdown()

        locked_ctx = open_locked_mutation_context(cfg, lock_scope=("authority",))
        validation = alt_provider.validate_candidate_locked(
            locked_ctx,
            Candidate(
                task_id=task.task_id,
                task_revision=int(task.meta["revision"]),
                ready_generation=task.ready_generation,
                lane="gpu",
                admission_role="primary",
                requested_gpus=1,
            ),
            {"fifo_slot": 1},
            MachineView(machine_name="gpu-1", visible_gpus=(0,), unreserved_gpu_capacity=1),
        )
        assert validation.valid is True

        # Probe primary demand -> PrimaryEmptinessProof -> verify_witness via scheduler_ops
        probe_req = ProjectIORequest(
            protocol_version=PROJECT_IO_PROTOCOL_VERSION,
            runtime_id=rt_id,
            executor_epoch=ep_id,
            request_id="3" * 32,
            operation_kind="scheduler_primary_probe",
            project_id=binding.project_id,
            canonical_shared_root=str(cfg.shared_root),
            registration_generation=binding.registration_generation,
            registry_revision=revision,
            source_revisions={},
            provisional_offer_id=None,
            prepared_at="2026-12-14T00:00:00Z",
            parameters={
                "machine_name": "gpu-1",
                "lane": "gpu",
                "round_id": "5" * 32,
                "capacity_digest": "6" * 64,
                "phase": "scan",
                "visible_capacity": 1,
                "free_capacity": 1,
                "group_gpu_usage": {},
                "probe_state": None,
            },
        )
        probe_res = _scheduler_primary_probe(probe_req, runtime.root)
        assert probe_res["scheduling_model"] == "fifo_test_v1"
        proof = driver._proof_from_witness("gpu", probe_res["emptiness_witness"])
        assert proof is not None
        assert proof.provider_witness is not None

        verify_req = SimpleNamespace(
            parameters={
                "targets": [
                    {
                        **dict(proof.provider_witness),
                        "project_id": binding.project_id,
                        "shared_root": str(cfg.shared_root),
                        "machine_name": "gpu-1",
                    }
                ],
            },
        )
        verify_res = _scheduler_verify_primary_emptiness(verify_req)  # type: ignore[arg-type]
        assert verify_res == {"verified_project_ids": [binding.project_id], "stale_project_ids": []}
        assert alt_provider.select_calls == 1
        assert alt_provider.validate_calls == 1
        assert alt_provider.verify_calls == 1


def test_barrier_enforced_capacity_drop_rejects_stale_borrow_admission_grant(tmp_path: Path) -> None:
    """E2E #3: Local capacity drop between primary proof and borrow reservation rejects stale grant."""
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision, bindings = _register_project(tmp_path, "borrow-proj", runtime)
    rt_id = "c" * 64
    ep_id = "d" * 32
    ident = ValidationIdentity(
        runtime_id=rt_id,
        executor_epoch=ep_id,
        project_id=binding.project_id,
        shared_root=str(cfg.shared_root),
        machine_name="gpu-1",
        registration_generation=binding.registration_generation,
        runtime_root=str(runtime.root),
        registry_revision=revision,
    )

    capacity_state = {"gpus": [0, 1]}
    barrier = threading.Barrier(2)

    class _MinExecutor:
        runtime_id = rt_id

        @staticmethod
        def status_view():
            return {
                "envelope": "ready",
                "executor_epoch": ep_id,
                "capacity": 4,
                "free_slot_count": 4,
                "overdue_worker_count": 0,
                "supported_hang_limit": 2,
            }

        @staticmethod
        def unresolved_requests():
            return []

        @staticmethod
        def load_result(_request_id: str):
            return None

        @staticmethod
        def admission_snapshot(*, replay_archives: bool = False, pending_since=None):
            del replay_archives
            return _MinExecutor.status_view(), []

    controller = ProjectIOController(runtime, _MinExecutor())  # type: ignore[arg-type]
    driver = controller._scheduler_driver
    initial_digest = driver.primary_capacity_snapshot()[0]
    grant = BorrowAdmissionGrant(
        runtime_id=rt_id,
        executor_epoch=ep_id,
        registry_revision=revision,
        lane="gpu",
        identities=frozenset({ident}),
        capacity_digest=initial_digest,
    )
    driver.borrow_grants["gpu"] = grant

    def _drop_capacity() -> None:
        barrier.wait(timeout=5.0)
        capacity_state["gpus"] = [0]

    dropper = threading.Thread(target=_drop_capacity, daemon=True)
    dropper.start()
    barrier.wait(timeout=5.0)
    dropper.join(timeout=5.0)

    # Local capacity changed -> borrow_admission grant must be rejected/cleared, never reserving an offer.
    obs = {
        binding.project_id: {
            "scheduling_model": "ranked_queue_v1",
            "outcome": "candidate",
            "reason": "candidate_ready",
            "source_revisions": {"ready_v3_index": 1},
            "candidate": {
                "scheduling_model": "ranked_queue_v1",
                "kind": "ready_v3_bucket_entry",
                "task_id": "t1",
                "task_revision": 1,
                "ready_generation": 1,
                "queue_rank": 1,
                "bucket_key": "b",
                "bucket_revision": 1,
                "group_name": None,
                "admission_role": "borrow",
                "lane": "gpu",
                "requested_gpus": 1,
                "requested_cpus": 0,
                "attempt_number": 1,
                "attempt_id": "t1-attempt-1",
                "fencing_token": 1,
            },
            "cursor": None,
            "continuation": None,
            "witness": None,
        }
    }
    res = driver.advance_scheduler_claims(
        bindings,
        revision,
        lane="gpu",
        admission_role="borrow",
        observations=obs,
        available_gpu_ids=capacity_state["gpus"],
        available_cpu_slots=0,
        borrow_admission=None,
    )
    assert res == {}


def test_dirty_project_does_not_block_healthy_project(tmp_path: Path) -> None:
    """E2E #4: One dirty Project does not block observation or claim on healthy Projects."""
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    healthy_cfg, healthy_binding, _rev, _ = _register_project(tmp_path, "healthy-proj", runtime)
    dirty_cfg, dirty_binding, revision, bindings = _register_project(tmp_path, "dirty-proj", runtime)

    healthy_task = submit(healthy_cfg, ["echo", "healthy"], working_dir=tmp_path, requested_gpus=1)
    dirty_task = submit(dirty_cfg, ["echo", "dirty"], working_dir=tmp_path, requested_gpus=1)
    write_dirty_marker(
        dirty_cfg,
        task_ids=[dirty_task.task_id],
        old_bucket_keys=[],
        new_bucket_keys=[],
        expected_ready_gen={dirty_task.task_id: 1},
    )
    assert has_dirty_markers(dirty_cfg) is True

    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    controller = ProjectIOController(runtime, executor)
    runtime.project_io_executor = executor
    runtime.project_io_controller = controller
    try:
        _advance_until_validated(controller, bindings, revision)
        _observe_working_set_activation(runtime, controller, bindings, revision)

        observed = _collect_observations_for_all(
            controller, bindings, revision, lane="gpu", admission_role="primary", free_capacity=1
        )
        assert observed[dirty_binding.project_id]["outcome"] == "none"
        assert observed[dirty_binding.project_id]["reason"] == "ready_v3_dirty"
        assert observed[healthy_binding.project_id]["outcome"] == "candidate"
        assert observed[healthy_binding.project_id]["candidate"]["task_id"] == healthy_task.task_id

        deadline = time.monotonic() + 8.0
        claimed: dict[str, Any] = {}
        while time.monotonic() < deadline:
            claimed.update(
                controller.advance_scheduler_claims(
                    bindings,
                    revision,
                    lane="gpu",
                    admission_role="primary",
                    observations=observed,
                    available_gpu_ids=[0],
                    available_cpu_slots=0,
                )
            )
            if healthy_binding.project_id in claimed:
                break
            time.sleep(0.02)
        assert healthy_binding.project_id in claimed
        assert claimed[healthy_binding.project_id]["outcome"] == "claimed"
        assert load_task(healthy_cfg, healthy_task.task_id).state["projection"] in {"claimed", "running"}
    finally:
        executor.shutdown()


def test_readonly_observation_repair_required_then_mutating_maintenance_repairs(tmp_path: Path) -> None:
    """E2E #5: Read-only select_next returns RepairRequired; independent mutating maintenance repairs."""
    cfg = init_shared_root(tmp_path / "proj" / ".qexp", "gpu-1")
    task = submit(cfg, ["echo", "repair"], working_dir=tmp_path, requested_gpus=1)
    write_dirty_marker(
        cfg,
        task_ids=[task.task_id],
        old_bucket_keys=[],
        new_bucket_keys=[],
        expected_ready_gen={task.task_id: 1},
    )
    assert has_dirty_markers(cfg) is True

    provider = get_queue_provider("ranked_v1")
    read_ctx = open_read_context(cfg)
    selection_ctx = SelectionContext(
        machine_name="gpu-1",
        lane="gpu",
        admission_role="primary",
        binding_generation="gen-1",
        free_capacity=1,
    )
    machine_view = MachineView(machine_name="gpu-1", visible_gpus=(0,), unreserved_gpu_capacity=1)

    res1 = provider.select_next(read_ctx, selection_ctx, machine_view)
    assert isinstance(res1.outcome, RepairRequired)
    assert res1.outcome.scope == RepairScope.DIRTY_RECOVERY
    # Read-only observation must not clear dirty markers on disk.
    assert has_dirty_markers(cfg) is True

    locked_ctx = open_locked_mutation_context(cfg, lock_scope=("ready_v3",))
    maint_outcome = provider.run_maintenance_locked(locked_ctx, scope=RepairScope.DIRTY_RECOVERY)
    assert maint_outcome == RecoveryOutcome.PROGRESSED
    assert has_dirty_markers(cfg) is False
    assert ReadyIndex(cfg).inspect_health() == []

    res2 = provider.select_next(read_ctx, selection_ctx, machine_view)
    assert isinstance(res2.outcome, Selected)
    assert res2.outcome.candidate.task_id == task.task_id
