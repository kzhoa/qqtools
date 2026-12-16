"""Unit tests for Wave 3 Card D1: SchedulerDispatchDriver, capacity transport, and Gather admission."""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.project_io.drivers.scheduler_dispatch import RetainedCandidate
from qqtools.plugins.qexp.agent.project_io.protocol import (
    PROJECT_IO_PROTOCOL_VERSION,
    ProjectIORequest,
    ProjectIOResult,
)
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.resources.reservations import reservation_snapshot, reserve_admitted
from qqtools.plugins.qexp.scheduling.grants import BorrowAdmissionGrant, PrimaryEmptinessProof


class _StubExecutor:
    """Minimal in-process ProjectIOExecutor stub for deterministic driver unit tests."""

    def __init__(self, runtime_id: str = "exec-1", epoch: str = "e" * 32) -> None:
        self.runtime_id = runtime_id
        self.epoch = epoch
        self._unresolved: dict[str, ProjectIORequest] = {}
        self._results: dict[str, ProjectIOResult] = {}
        self.started_requests: list[ProjectIORequest] = []

    def status_view(self) -> dict[str, Any]:
        return {
            "envelope": "healthy",
            "executor_epoch": self.epoch,
            "capacity": 4,
            "overdue_worker_count": 0,
            "supported_hang_limit": 2,
        }

    def poll(self) -> dict[str, Any]:
        return self.status_view()

    def admission_snapshot(
        self, *, replay_archives: bool = False, pending_since=None
    ) -> tuple[dict[str, Any], tuple[ProjectIORequest, ...]]:
        del replay_archives
        return self.status_view(), self.unresolved_requests()

    def unresolved_requests(self) -> tuple[ProjectIORequest, ...]:
        return tuple(self._unresolved.values())

    def start(self, request_id: str, *, reconcile_fenced_claim: bool = False) -> Any:
        del reconcile_fenced_claim
        req = self._unresolved[request_id]
        self.started_requests.append(req)
        return SimpleNamespace(request_id=request_id)

    def consume(self, request_id: str, request: ProjectIORequest) -> ProjectIOResult | None:
        res = self._results.pop(request_id, None)
        if res is not None:
            self._unresolved.pop(request_id, None)
        return res

    def push_result(
        self,
        request: ProjectIORequest,
        evidence: dict[str, Any],
        *,
        status: str = "completed",
        bypass_wire_validation: bool = False,
    ) -> None:
        if bypass_wire_validation:
            self._results[request.request_id] = SimpleNamespace(
                request=request,
                status=status,
                reason_code=None,
                completed_at=utc_now(),
                evidence=evidence,
                scan_yield=None,
            )
            return
        self._results[request.request_id] = ProjectIOResult(
            request=request,
            status=status,
            reason_code=None,
            completed_at=utc_now(),
            evidence=evidence,
        )

    def _make_request(
        self,
        binding: Any,
        registry_revision: int,
        operation_kind: str,
        parameters: dict[str, Any],
        *,
        request_id: str | None = None,
        source_revisions: dict[str, Any] | None = None,
    ) -> ProjectIORequest:
        rid = request_id or uuid.uuid4().hex
        req = ProjectIORequest(
            protocol_version=PROJECT_IO_PROTOCOL_VERSION,
            runtime_id=self.runtime_id,
            executor_epoch=self.epoch,
            request_id=rid,
            operation_kind=operation_kind,
            project_id=binding.project_id,
            canonical_shared_root=str(binding.shared_root),
            registration_generation=binding.registration_generation,
            registry_revision=registry_revision,
            source_revisions=source_revisions or {},
            provisional_offer_id=parameters.get("offer", {}).get("offer_id")
            if operation_kind == "scheduler_claim"
            else None,
            prepared_at=utc_now(),
            parameters=parameters,
        )
        self._unresolved[rid] = req
        return req

    def prepare_scheduler_observe(
        self,
        binding: Any,
        registry_revision: int,
        *,
        lane: str,
        admission_role: str,
        free_capacity: int | None = None,
        group_gpu_usage: dict[str, int] | None = None,
        ranked_continuation: dict[str, Any] | None = None,
    ) -> ProjectIORequest:
        params: dict[str, Any] = {
            "machine_name": binding.machine_name,
            "lane": lane,
            "admission_role": admission_role,
        }
        if free_capacity is not None:
            params["free_capacity"] = free_capacity
        if group_gpu_usage is not None:
            params["group_gpu_usage"] = dict(group_gpu_usage)
        if ranked_continuation is not None:
            params["ranked_continuation"] = dict(ranked_continuation)
        return self._make_request(binding, registry_revision, "scheduler_observe", params)

    def prepare_scheduler_claim(
        self,
        binding: Any,
        registry_revision: int,
        *,
        lane: str,
        admission_role: str,
        candidate: dict[str, Any],
        offer: dict[str, Any],
        request_id: str,
        source_revisions: dict[str, Any],
    ) -> ProjectIORequest:
        return self._make_request(
            binding,
            registry_revision,
            "scheduler_claim",
            {
                "machine_name": binding.machine_name,
                "lane": lane,
                "admission_role": admission_role,
                "candidate": candidate,
                "offer": offer,
            },
            request_id=request_id,
            source_revisions=source_revisions,
        )

    def prepare_scheduler_primary_probe(
        self,
        binding: Any,
        registry_revision: int,
        *,
        lane: str,
        round_id: str,
        phase: str,
        capacity_digest: str,
        visible_capacity: int,
        free_capacity: int,
        group_gpu_usage: dict[str, int],
        probe_state: dict[str, Any] | None,
    ) -> ProjectIORequest:
        return self._make_request(
            binding,
            registry_revision,
            "scheduler_primary_probe",
            {
                "machine_name": binding.machine_name,
                "lane": lane,
                "round_id": round_id,
                "phase": phase,
                "capacity_digest": capacity_digest,
                "visible_capacity": visible_capacity,
                "free_capacity": free_capacity,
                "group_gpu_usage": dict(group_gpu_usage),
                "probe_state": probe_state,
            },
        )

    def prepare_scheduler_verify_primary_emptiness(
        self,
        anchor_binding: Any,
        registry_revision: int,
        *,
        lane: str,
        round_id: str,
        targets: list[dict[str, Any]],
    ) -> ProjectIORequest:
        return self._make_request(
            anchor_binding,
            registry_revision,
            "scheduler_verify_primary_emptiness",
            {"lane": lane, "round_id": round_id, "targets": targets},
        )

    def resolve_stale_primary_probe(self, request_id: str, _request: ProjectIORequest) -> bool:
        self._unresolved.pop(request_id, None)
        return True

    def resolve_stale_primary_emptiness_verify(self, request_id: str, _request: ProjectIORequest) -> bool:
        self._unresolved.pop(request_id, None)
        return True

    def release_unprepared_offer(self, _identity: Any) -> None:
        return None

    def reset_ambiguous_claim_for_retry(self, _request_id: str, _request: ProjectIORequest) -> bool:
        return False


def _setup_controller(tmp_path: Path, project_names: tuple[str, ...] = ("p1",)):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "g1", agent_mode="daemon")
    bindings = []
    for name in project_names:
        cfg = init_shared_root(tmp_path / name / ".qexp", "g1", runtime_root=runtime.root)
        binding = runtime.add_binding(cfg.shared_root, "g1")
        bindings.append(binding)
    revision, reg_bindings = runtime.load_registry()
    executor = _StubExecutor(runtime_id=reg_bindings[0].runtime_instance_id)
    controller = ProjectIOController(runtime, executor)
    driver = controller._scheduler_driver
    runtime.working_set.reconcile(reg_bindings, revision=revision)
    for b in reg_bindings:
        ws_state = runtime.working_set._states[runtime.working_set._identity(b)]
        ws_state.consumer_registered = True
        ws_state.activation_observed = True
        ws_state.unknown = False
        runtime.working_set.begin_turn(b, "scheduler")
        ident = controller._binding_identity(b, revision, executor.epoch)
        assert ident is not None
        controller._services.validated.add(ident)
    return runtime, controller, driver, executor, list(reg_bindings), revision


def _valid_witness(groups_digest: str = "a" * 16) -> dict[str, Any]:
    return {
        "scheduling_model": "ranked_queue_v1",
        "index_revision": 1,
        "rebuild_generation": 1,
        "owners_revision": 1,
        "owners_digest": "b" * 16,
        "groups_digest": groups_digest,
        "activation_epoch": "a" * 32,
        "activation_sequence": 1,
        "min_aggregation_needed": None,
        "min_exceeded_visible_needed": None,
        "limit_blocked_group_usage": {},
        "earliest_offer_deadline_utc": None,
    }


def _candidate(
    task_id: str, group_name: str, *, requested_gpus: int = 2, gpu_limit_gpus: int | None = 4
) -> dict[str, Any]:
    return {
        "scheduling_model": "ranked_queue_v1",
        "kind": "ready_v3_bucket_entry",
        "task_id": task_id,
        "task_revision": 1,
        "ready_generation": 1,
        "queue_rank": 1,
        "attempt_id": f"{task_id}-attempt-1",
        "attempt_number": 1,
        "fencing_token": 1,
        "lane": "gpu",
        "admission_role": "primary",
        "requested_gpus": requested_gpus,
        "requested_cpus": 0,
        "group_name": group_name,
        "group_dispatch_epoch": 1,
        "group_worker_set_epoch": 1,
        "worker_state_epoch": 1,
        "worker_scheduling_role": "primary",
        "gpu_limit_gpus": gpu_limit_gpus,
        "bucket_key": "b1",
        "bucket_revision": 1,
    }


def test_dev01_zero_capacity_lane_preserves_other_lane_ranked_continuation(tmp_path: Path):
    _runtime, controller, driver, executor, bindings, revision = _setup_controller(tmp_path)
    ident = controller._binding_identity(bindings[0], revision, executor.epoch)
    assert ident is not None

    gpu_cont = {"discovery_pos": 10, "free_capacity": 4, "group_usage_digest": ""}
    cpu_cont = {"discovery_pos": 5, "free_capacity": 2, "group_usage_digest": ""}
    driver._ranked_continuations[(ident, "gpu", "primary")] = dict(gpu_cont)
    driver._ranked_continuations[(ident, "cpu", "primary")] = dict(cpu_cont)

    # Exhausted CPU lane passes empty bindings: GPU continuation MUST survive.
    with controller.admission_turn():
        controller.advance_scheduler_observations([], revision, lane="cpu", admission_role="primary", free_capacity=0)
    assert (ident, "gpu", "primary") in driver._ranked_continuations
    assert (ident, "cpu", "primary") not in driver._ranked_continuations

    # Restore CPU continuation and exhaust GPU lane: CPU continuation MUST survive.
    driver._ranked_continuations[(ident, "cpu", "primary")] = dict(cpu_cont)
    with controller.admission_turn():
        controller.advance_scheduler_observations([], revision, lane="gpu", admission_role="primary", free_capacity=0)
    assert (ident, "cpu", "primary") in driver._ranked_continuations
    assert (ident, "gpu", "primary") not in driver._ranked_continuations


def test_dev02_quota_rejection_invalidates_retained_candidate_and_preserves_offer_recovery(tmp_path: Path):
    runtime, controller, driver, executor, bindings, revision = _setup_controller(tmp_path)
    binding = bindings[0]
    ident = controller._binding_identity(binding, revision, executor.epoch)
    assert ident is not None

    # Pre-seed a retained candidate for group-a (needs 2 GPUs, limit 2).
    obs_key = driver.observation_service_key(ident, "gpu", "primary")
    cand_a = _candidate("t-group-a", "group-a", requested_gpus=2, gpu_limit_gpus=2)
    evidence_a = {
        "scheduling_model": "ranked_queue_v1",
        "outcome": "candidate",
        "reason": "candidate_ready",
        "source_revisions": {"ready_v3_index": 1},
        "candidate": cand_a,
        "cursor": None,
        "continuation": None,
        "witness": {"index_revision": 1},
    }
    driver.observations[obs_key] = RetainedCandidate(evidence_a)

    # Between observe and reservation, group-a consumes its 2-GPU quota (physical GPUs 2,3 remain free).
    reserve_admitted(
        runtime.root,
        "t-other-a",
        [0, 1],
        project_id=binding.project_id,
        group_name="group-a",
        machine_name="g1",
        gpu_limit_gpus=2,
        worker_scheduling_role="primary",
        group_worker_set_epoch=1,
        worker_state_epoch=1,
    )

    # Attempt claim: reservation rejects on Group quota, MUST invalidate retained candidate!
    with controller.admission_turn():
        controller.advance_scheduler_claims(
            bindings,
            revision,
            lane="gpu",
            admission_role="primary",
            observations={binding.project_id: evidence_a},
            available_gpu_ids=[2, 3],
            available_cpu_slots=0,
        )
    assert obs_key not in driver.observations

    # Next observation pass is NOT blocked and can observe + claim group-b's eligible Task.
    with controller.admission_turn():
        controller.advance_scheduler_observations(
            bindings, revision, lane="gpu", admission_role="primary", free_capacity=2
        )
    assert len(executor.started_requests) == 1
    obs_req = executor.started_requests.pop()
    assert obs_req.parameters["group_gpu_usage"] == {"group-a": 2}

    cand_b = _candidate("t-group-b", "group-b", requested_gpus=2, gpu_limit_gpus=4)
    evidence_b = {
        "scheduling_model": "ranked_queue_v1",
        "outcome": "candidate",
        "reason": "candidate_ready",
        "source_revisions": {"ready_v3_index": 1},
        "candidate": cand_b,
        "cursor": None,
        "continuation": None,
        "witness": {"index_revision": 1},
    }
    executor.push_result(obs_req, evidence_b)
    with controller.admission_turn():
        controller.advance_scheduler_observations(
            bindings, revision, lane="gpu", admission_role="primary", free_capacity=2
        )
        controller.advance_scheduler_claims(
            bindings,
            revision,
            lane="gpu",
            admission_role="primary",
            observations={binding.project_id: evidence_b},
            available_gpu_ids=[2, 3],
            available_cpu_slots=0,
        )
    assert len(executor.started_requests) == 1
    claim_req = executor.started_requests.pop()
    assert claim_req.operation_kind == "scheduler_claim"
    assert claim_req.parameters["candidate"]["task_id"] == "t-group-b"
    executor._unresolved.pop(claim_req.request_id, None)

    # Also verify exact-offer recovery if prepare_scheduler_claim fails AFTER reservation creation.
    obs_key_b = driver.observation_service_key(ident, "gpu", "primary")
    cand_c = _candidate("t-group-c", "group-c", requested_gpus=1, gpu_limit_gpus=4)
    evidence_c = {**evidence_b, "candidate": cand_c}
    driver.observations[obs_key_b] = RetainedCandidate(evidence_c)
    orig_prepare = executor.prepare_scheduler_claim
    executor.prepare_scheduler_claim = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        with controller.admission_turn():
            controller.advance_scheduler_claims(
                bindings,
                revision,
                lane="gpu",
                admission_role="primary",
                observations={binding.project_id: evidence_c},
                available_gpu_ids=[4],
                available_cpu_slots=0,
            )
    finally:
        executor.prepare_scheduler_claim = orig_prepare
    # Provisional offer for t-group-c must have been released cleanly.
    assert all(r["task_id"] != "t-group-c" for r in reservation_snapshot(runtime.root).provisional)


def test_dev03_unreadable_reservation_snapshot_keeps_usage_unknown_and_recovers(tmp_path: Path, monkeypatch):
    _runtime, controller, driver, executor, bindings, revision = _setup_controller(tmp_path)

    # Proof validity must reject None (unknown) usage.
    proof = PrimaryEmptinessProof(
        lane="gpu",
        activation_epoch="act-1",
        activation_sequence=1,
        min_aggregation_needed=None,
        min_exceeded_visible_needed=None,
        limit_blocked_group_usage=(("group-a", 2),),
    )
    assert proof.is_locally_valid(visible_capacity=4, free_capacity=4, group_gpu_usage=None) is False
    assert proof.is_locally_valid(visible_capacity=4, free_capacity=4, group_gpu_usage={"group-a": 2}) is True

    # Simulate unreadable reservation snapshot during GPU observation.
    def _raise_snapshot():
        raise OSError("unreadable reservation snapshot")

    monkeypatch.setattr(driver, "primary_capacity_snapshot", _raise_snapshot)
    with controller.admission_turn():
        obs = controller.advance_scheduler_observations(
            bindings, revision, lane="gpu", admission_role="primary", free_capacity=4
        )
    assert obs == {}
    assert executor.started_requests == []

    # Restore snapshot readability: observation resumes with real {} usage.
    monkeypatch.undo()
    with controller.admission_turn():
        controller.advance_scheduler_observations(
            bindings, revision, lane="gpu", admission_role="primary", free_capacity=4
        )
    assert len(executor.started_requests) == 1
    assert executor.started_requests[0].parameters["group_gpu_usage"] == {}


def test_dev05_missing_or_invalid_emptiness_witness_denied_at_driver_boundary(tmp_path: Path):
    _runtime, controller, driver, executor, bindings, revision = _setup_controller(tmp_path)
    binding = bindings[0]
    ident = controller._binding_identity(binding, revision, executor.epoch)
    assert ident is not None

    # Drive scan -> verify phase; supply no_primary_demand WITHOUT emptiness_witness.
    with controller.admission_turn():
        assert (
            controller.issue_borrow_admission(bindings, revision, lane="gpu", visible_capacity=4, free_capacity=4)
            is None
        )
    scan_req = executor.started_requests.pop()
    executor.push_result(
        scan_req,
        {
            "scheduling_model": "ranked_queue_v1",
            "demand": "no_primary_demand",
            "probe_state": None,
            "route_revisions": None,
            "emptiness_witness": _valid_witness(),
        },
    )
    with controller.admission_turn():
        assert (
            controller.issue_borrow_admission(bindings, revision, lane="gpu", visible_capacity=4, free_capacity=4)
            is None
        )
    verify_req = executor.started_requests.pop()
    assert verify_req.parameters["phase"] == "verify"

    # 1. Wire boundary rejects missing emptiness_witness.
    with pytest.raises(ValueError, match="emptiness_witness"):
        ProjectIOResult(
            request=verify_req,
            status="completed",
            reason_code=None,
            completed_at=utc_now(),
            evidence={
                "scheduling_model": "ranked_queue_v1",
                "demand": "no_primary_demand",
                "probe_state": None,
                "route_revisions": None,
            },
        )

    # 2. Driver boundary also independently denies missing emptiness_witness.
    executor.push_result(
        verify_req,
        {
            "scheduling_model": "ranked_queue_v1",
            "demand": "no_primary_demand",
            "probe_state": None,
            "route_revisions": None,
        },
        bypass_wire_validation=True,
    )
    with controller.admission_turn():
        grant = controller.issue_borrow_admission(bindings, revision, lane="gpu", visible_capacity=4, free_capacity=4)
    assert grant is None
    assert (ident, "gpu") not in driver.primary_emptiness_proofs
    assert driver.borrow_grants.get("gpu") is None


def test_dev10_verify_primary_emptiness_budget_exhaustion_retries_without_false_invalidation(tmp_path: Path):
    _runtime, controller, driver, executor, bindings, revision = _setup_controller(tmp_path, ("p1", "p2"))
    for b in bindings:
        ident = controller._binding_identity(b, revision, executor.epoch)
        assert ident is not None
        driver.primary_emptiness_proofs[(ident, "gpu")] = PrimaryEmptinessProof(
            lane="gpu",
            activation_epoch="a" * 32,
            activation_sequence=1,
            min_aggregation_needed=None,
            min_exceeded_visible_needed=None,
            limit_blocked_group_usage=(),
            ranked_witness=(
                ("index_revision", 1),
                ("rebuild_generation", 1),
                ("owners_revision", 1),
                ("owners_digest", "b" * 16),
                ("groups_digest", "a" * 16),
            ),
        )

    with controller.admission_turn():
        assert (
            controller.issue_borrow_admission(bindings, revision, lane="gpu", visible_capacity=4, free_capacity=4)
            is None
        )
    verify_req = executor.started_requests.pop()
    sorted_bindings = sorted(bindings, key=lambda b: b.project_id)
    p1_id, p2_id = sorted_bindings[0].project_id, sorted_bindings[1].project_id
    assert [t["project_id"] for t in verify_req.parameters["targets"]] == [p1_id, p2_id]

    # Simulate budget exhaustion: p1 verified, p2 marked stale in multi-target RPC.
    executor.push_result(verify_req, {"verified_project_ids": [p1_id], "stale_project_ids": [p2_id]})
    with controller.admission_turn():
        assert (
            controller.issue_borrow_admission(bindings, revision, lane="gpu", visible_capacity=4, free_capacity=4)
            is None
        )
    # p2's cached proof MUST NOT be popped yet!
    ident_p2 = controller._binding_identity(sorted_bindings[1], revision, executor.epoch)
    assert (ident_p2, "gpu") in driver.primary_emptiness_proofs

    # Next verify request retries p2 individually.
    retry_req = executor.started_requests.pop()
    assert [t["project_id"] for t in retry_req.parameters["targets"]] == [p2_id]
    executor.push_result(retry_req, {"verified_project_ids": [p2_id], "stale_project_ids": []})
    with controller.admission_turn():
        grant = controller.issue_borrow_admission(bindings, revision, lane="gpu", visible_capacity=4, free_capacity=4)
    assert isinstance(grant, BorrowAdmissionGrant)
    assert grant.lane == "gpu"


def test_waiting_for_aggregation_blocks_borrow_without_synthetic_reservations(tmp_path: Path):
    runtime, controller, driver, executor, bindings, revision = _setup_controller(tmp_path)
    with controller.admission_turn():
        assert (
            controller.issue_borrow_admission(bindings, revision, lane="gpu", visible_capacity=4, free_capacity=2)
            is None
        )
    (probe,) = executor.started_requests
    assert probe.operation_kind == "scheduler_primary_probe"
    executor.push_result(
        probe,
        {
            "scheduling_model": "ranked_queue_v1",
            "demand": "waiting_for_aggregation",
            "probe_state": None,
            "route_revisions": None,
        },
    )
    with controller.admission_turn():
        assert (
            controller.issue_borrow_admission(bindings, revision, lane="gpu", visible_capacity=4, free_capacity=2)
            is None
        )
    assert "gpu" not in driver.borrow_grants
    assert {req.operation_kind for req in executor.started_requests} == {"scheduler_primary_probe"}
    snap = reservation_snapshot(runtime.root)
    assert snap.reserved_gpu_ids == frozenset()
    assert snap.active == ()
    assert snap.provisional == ()


def _retain(driver, identity, role):
    candidate = _candidate("waiting", "group")
    candidate.update(admission_role=role, worker_scheduling_role=role)
    evidence = {
        "scheduling_model": "ranked_queue_v1",
        "outcome": "candidate",
        "reason": "candidate_ready",
        "source_revisions": {"ready_v3_index": 1},
        "candidate": candidate,
        "cursor": None,
        "continuation": None,
        "witness": {"index_revision": 1},
    }
    key = driver.observation_service_key(identity, "gpu", role)
    driver.observations[key] = RetainedCandidate(evidence)
    return key, {identity.project_id: evidence}


def test_replaced_candidate_cannot_allocate_from_deferred_primary_callback(tmp_path):
    runtime, controller, driver, executor, bindings, revision = _setup_controller(tmp_path)
    identity = controller._binding_identity(bindings[0], revision, executor.epoch)
    key, observations = _retain(driver, identity, "primary")
    with controller.admission_turn():
        controller.advance_scheduler_claims(
            bindings,
            revision,
            lane="gpu",
            admission_role="primary",
            observations=observations,
            available_gpu_ids=[0, 1],
            available_cpu_slots=0,
        )
        replacement = RetainedCandidate(dict(driver.observations[key].evidence))
        driver.observations[key] = replacement
    assert driver.observations[key] is replacement
    assert not executor.started_requests
    assert not reservation_snapshot(runtime.root).reservations


@pytest.mark.parametrize("fence", ["limit", "owner", "membership", "guard", "insufficient", "eligible"])
def test_borrow_reservation_with_dormant_peer(tmp_path, monkeypatch, fence):
    from contextlib import contextmanager
    from dataclasses import replace

    runtime, controller, driver, executor, bindings, revision = _setup_controller(tmp_path, ("resident", "dormant"))
    resident, dormant = bindings
    identity, peer = (controller._binding_identity(b, revision, executor.epoch) for b in bindings)
    controller._services.validated.remove(peer)
    key, observations = _retain(driver, identity, "borrow")
    for participant in (identity, peer):
        driver.primary_emptiness_proofs[participant, "gpu"] = driver._proof_from_witness("gpu", _valid_witness())

    def issue():
        return controller.issue_borrow_admission(bindings, revision, lane="gpu", visible_capacity=2, free_capacity=2)

    with controller.admission_turn():
        assert issue() is None
    verify = executor.started_requests.pop()
    executor.push_result(
        verify, {"verified_project_ids": sorted(b.project_id for b in bindings), "stale_project_ids": []}
    )
    with controller.admission_turn():
        grant = issue()
        assert grant is not None
        if fence == "membership":
            grant = replace(grant, identities=frozenset({identity}))
            driver.borrow_grants["gpu"] = grant
        elif fence in {"limit", "owner"}:
            # Pending CPU offers also constrain a new GPU offer.
            for i in range(4 if fence == "limit" else 1):
                driver.pending_claim_offers[str(i)] = SimpleNamespace(
                    identity=peer if fence == "limit" else identity, candidate={"lane": "cpu"}
                )
        elif fence == "guard":
            guard = runtime.binding_commit_guard

            @contextmanager
            def disable_before_guard(binding, *, blocking):
                runtime.set_enabled(dormant.project_id, False)
                with guard(binding, blocking=blocking) as acquired:
                    yield acquired

            monkeypatch.setattr(runtime, "binding_commit_guard", disable_before_guard)
        elif fence == "insufficient":
            # Simulate a competing allocation between digest validation and resource selection.
            from qqtools.plugins.qexp.agent.project_io.drivers import scheduler_dispatch

            original = driver.primary_capacity_snapshot

            def after_snapshot():
                snapshot = original()
                monkeypatch.setattr(
                    scheduler_dispatch, "reservation_snapshot", lambda root: SimpleNamespace(reserved_gpu_ids=[1])
                )
                return snapshot

            monkeypatch.setattr(driver, "primary_capacity_snapshot", after_snapshot)
        controller.advance_scheduler_claims(
            [resident],
            revision,
            lane="gpu",
            admission_role="borrow",
            observations=observations,
            available_gpu_ids=[0, 1],
            available_cpu_slots=0,
            borrow_admission=grant,
        )
        if fence in {"limit", "owner", "membership"}:
            assert driver.borrow_grants["gpu"] is grant
            assert key in driver.observations
        else:
            assert "gpu" not in driver.borrow_grants
            assert key not in driver.observations
    assert len(reservation_snapshot(runtime.root).provisional) == int(fence == "eligible")
    assert len(executor.started_requests) == int(fence == "eligible")
    if fence == "membership":
        del driver.primary_emptiness_proofs[peer, "gpu"]
        with controller.admission_turn():
            assert issue() is None
        assert not executor.started_requests


def test_cleanup_priority_through_verification_failure_and_stale_singleton(tmp_path):
    runtime, controller, driver, executor, bindings, revision = _setup_controller(tmp_path)
    binding = bindings[0]
    identity = controller._binding_identity(binding, revision, executor.epoch)
    key, observations = _retain(driver, identity, "borrow")
    driver.observations[key].waiting_for_cleanup = True
    driver.primary_emptiness_proofs[identity, "gpu"] = driver._proof_from_witness("gpu", _valid_witness())

    def turn():
        with controller.admission_turn():
            assert (
                controller.issue_borrow_admission(bindings, revision, lane="gpu", visible_capacity=2, free_capacity=2)
                is None
            )
            return controller.advance_scheduler_claims(
                bindings,
                revision,
                lane="gpu",
                admission_role="borrow",
                observations=observations,
                available_gpu_ids=[0, 1],
                available_cpu_slots=0,
            )

    waiting = {binding.project_id: {"outcome": "retrying_admission"}}
    assert turn() == waiting
    for _ in range(2):
        request = executor.started_requests.pop()
        executor.push_result(request, {}, status="failed", bypass_wire_validation=True)
        assert turn() == waiting
        assert not executor.started_requests
        controller._services.clear_service_failure((identity, "scheduler_verify_primary_emptiness", "gpu", "primary"))
        assert turn() == waiting
    executor.push_result(
        executor.started_requests.pop(), {"verified_project_ids": [], "stale_project_ids": [binding.project_id]}
    )
    assert turn() == {}
    assert turn() == {}
    assert executor.started_requests.pop().parameters["phase"] == "scan"
    assert not reservation_snapshot(runtime.root).reservations
