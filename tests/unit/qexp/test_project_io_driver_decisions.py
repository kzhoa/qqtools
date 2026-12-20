"""Project I/O driver decisions, effects and health diagnostics."""

from __future__ import annotations

import ast
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io import executor as project_io_executor_module
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.project_io.drivers.request_decisions import RequestWait
from qqtools.plugins.qexp.agent.project_io.protocol import ProjectIORequest, ProjectIOResult
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.runtime.paths import local_paths
from qqtools.plugins.qexp.runtime.resources.reservations import ReservationIdentity, attach, reserve
from qqtools.plugins.qexp.runtime.store import atomic_replace

REQUEST_DECISIONS_PATH = (
    Path(__file__).parents[3]
    / "src"
    / "qqtools"
    / "plugins"
    / "qexp"
    / "agent"
    / "project_io"
    / "drivers"
    / "request_decisions.py"
)


def test_request_decisions_module_has_zero_side_effect_imports() -> None:
    tree = ast.parse(REQUEST_DECISIONS_PATH.read_text(encoding="utf-8"), filename=str(REQUEST_DECISIONS_PATH))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                imported.append(f"{'.' * node.level}{node.module or ''}")
            elif node.module:
                imported.append(node.module)
    assert set(imported) <= {"__future__", "dataclasses", "enum"}


def test_request_wait_outcomes_are_distinct_and_fixed():
    assert len(RequestWait) == 3
    with pytest.raises(AttributeError):
        RequestWait.PROCESS_PRESENT.value = "absent"


# ---------------------------------------------------------------------------
# Machine snapshot driver consumption & intent decisions (stubbed executor)
# ---------------------------------------------------------------------------


class _SnapshotStubExecutor:
    def __init__(self, runtime_id: str, *, epoch: str = "e" * 32) -> None:
        self.runtime_id = runtime_id
        self.epoch = epoch
        self.envelope = "healthy"
        self.capacity = 4
        self.overdue_worker_count = 0
        self.supported_hang_limit = 2
        self._epoch_counter = 0
        self._counter = 0
        self.requests: dict[str, ProjectIORequest] = {}
        self.results: dict[str, ProjectIOResult] = {}
        self.running: set[str] = set()

    def fence_epoch(self) -> None:
        self.requests.clear()
        self.results.clear()
        self.running.clear()

    def begin_epoch(self) -> str:
        self._epoch_counter += 1
        self.epoch = f"{0xE0 + self._epoch_counter:032x}"
        return self.epoch

    def _unknown_status(self) -> dict[str, Any]:
        return {
            **self.status_view(),
            "executor_epoch": None,
            "envelope": "unknown",
            "free_slot_count": 0,
        }

    def status_view(self) -> dict[str, Any]:
        return {
            "protocol_version": 1,
            "runtime_id": self.runtime_id,
            "executor_epoch": self.epoch,
            "envelope": self.envelope,
            "capacity": self.capacity,
            "active_worker_count": len(self.running),
            "overdue_worker_count": self.overdue_worker_count,
            "exit_unverified_worker_count": 0,
            "unreaped_worker_count": 0,
            "free_slot_count": max(0, self.capacity - len(self.requests)),
            "supported_hang_limit": self.supported_hang_limit,
            "oldest_overdue_at": None,
            "blocking_project_ids": [],
        }

    def unresolved_requests(self) -> tuple[ProjectIORequest, ...]:
        return tuple(sorted(self.requests.values(), key=lambda item: item.request_id))

    def admission_snapshot(
        self, *, replay_archives: bool = True, pending_since=None
    ) -> tuple[dict[str, Any], tuple[ProjectIORequest, ...]]:
        _ = replay_archives
        return self.status_view(), self.unresolved_requests()

    def has_ready_result(self) -> bool:
        return bool(self.results)

    def running_request_ids(self) -> set[str]:
        return set(self.running)

    def poll(self) -> None:
        return None

    def _next_request(
        self,
        binding: Any,
        registry_revision: int,
        operation_kind: str,
        parameters: dict[str, Any],
        *,
        source_revisions: dict[str, Any] | None = None,
    ) -> ProjectIORequest:
        self._counter += 1
        request = ProjectIORequest(
            protocol_version=1,
            runtime_id=self.runtime_id,
            executor_epoch=self.epoch,
            request_id=f"{self._counter:032x}",
            operation_kind=operation_kind,
            project_id=binding.project_id,
            canonical_shared_root=str(binding.shared_root),
            registration_generation=binding.registration_generation,
            registry_revision=registry_revision,
            source_revisions=dict(source_revisions or {}),
            provisional_offer_id=None,
            prepared_at="2026-10-21T00:00:00Z",
            parameters=parameters,
        )
        self.requests[request.request_id] = request
        return request

    def prepare_validate_binding(self, binding: Any, registry_revision: int) -> ProjectIORequest:
        request = self._next_request(
            binding,
            registry_revision,
            "validate_binding",
            {"machine_name": binding.machine_name},
        )
        self.results[request.request_id] = ProjectIOResult(
            request,
            "completed",
            None,
            "2026-10-21T00:00:00Z",
            {
                "project_id": binding.project_id,
                "shared_root": str(binding.shared_root),
                "schema_version": 1,
                "required_capabilities": [],
                "upgrade_idle": True,
            },
        )
        return request

    def prepare_machine_snapshot_publish(
        self,
        binding: Any,
        registry_revision: int,
        *,
        instance_id: str,
        pid: int | None,
        visible_gpu_ids: list[int],
        reserved_gpu_ids: list[int],
        reservation_summaries: list[dict[str, Any]],
        heartbeat_interval_seconds: int | float,
        started_at: str,
        gpu_policy: dict[str, Any],
        stop_reason: str | None = None,
        source_revisions: dict[str, Any] | None = None,
    ) -> ProjectIORequest:
        return self._next_request(
            binding,
            registry_revision,
            "machine_snapshot_publish",
            {
                "machine_name": binding.machine_name,
                "instance_id": instance_id,
                "pid": pid,
                "visible_gpu_ids": visible_gpu_ids,
                "reserved_gpu_ids": reserved_gpu_ids,
                "reservation_summaries": reservation_summaries,
                "heartbeat_interval_seconds": heartbeat_interval_seconds,
                "started_at": started_at,
                "snapshot_at": "2026-10-21T00:00:01Z",
                "gpu_policy": gpu_policy,
                "stop_reason": stop_reason,
            },
            source_revisions=source_revisions,
        )

    def prepare_activation_observe(
        self,
        binding: Any,
        registry_revision: int,
        *,
        replay_epoch: str | None = None,
        replay_sequence: int = 0,
        source_revisions: dict[str, Any] | None = None,
    ) -> ProjectIORequest:
        return self._next_request(
            binding,
            registry_revision,
            "activation_observe",
            {
                "machine_name": binding.machine_name,
                "replay_epoch": replay_epoch,
                "replay_sequence": replay_sequence,
            },
            source_revisions=source_revisions,
        )

    def prepare_maintenance_flush_event(
        self,
        binding: Any,
        registry_revision: int,
        *,
        bucket: str,
        filename: str,
        event_id: str,
        sha256: str,
        source_revisions: dict[str, Any] | None = None,
    ) -> ProjectIORequest:
        return self._next_request(
            binding,
            registry_revision,
            "maintenance_flush_event",
            {
                "machine_name": binding.machine_name,
                "bucket": bucket,
                "filename": filename,
                "event_id": event_id,
                "sha256": sha256,
            },
            source_revisions=source_revisions,
        )

    def prepare_scheduler_reservation_reconcile(
        self,
        binding: Any,
        registry_revision: int,
        *,
        reservation_identity: ReservationIdentity,
    ) -> ProjectIORequest:
        identity = {
            "reservation_id": reservation_identity.reservation_id,
            "acquisition_id": reservation_identity.acquisition_id,
            "project_id": reservation_identity.project_id,
            "task_id": reservation_identity.task_id,
            "attempt_id": reservation_identity.attempt_id,
            "fencing_token": reservation_identity.fencing_token,
            "gpu_ids": list(reservation_identity.gpu_ids) if reservation_identity.cpu_slots is None else None,
            "cpu_slots": reservation_identity.cpu_slots,
            "shared_root": reservation_identity.shared_root,
            "registration_generation": reservation_identity.registration_generation,
            "executor_epoch": reservation_identity.executor_epoch,
            "executor_request_id": reservation_identity.executor_request_id,
        }
        return self._next_request(
            binding,
            registry_revision,
            "scheduler_reservation_reconcile",
            {
                "machine_name": binding.machine_name,
                "reservation_identity": identity,
            },
        )

    def start(self, request_id: str) -> Any:
        _ = request_id
        return None

    def load_result(self, request_id: str) -> ProjectIOResult | None:
        return self.results.get(request_id)

    def _load_process(self, request_id: str) -> Any:
        if request_id not in self.running:
            raise FileNotFoundError(request_id)
        return SimpleNamespace(request_id=request_id)

    def consume(
        self,
        request_id: str,
        current_request: ProjectIORequest | None = None,
        *,
        snapshot_consumer: object | None = None,
    ) -> ProjectIOResult | None:
        _ = current_request
        result = self.results.pop(request_id, None)
        if result is not None:
            self.requests.pop(request_id, None)
        return result

    def reset_ambiguous_machine_snapshot_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest | None = None,
    ) -> bool:
        _ = (request_id, current_request)
        return True

    def resolve_stale(self, request_id: str, current_request: ProjectIORequest | None = None) -> bool:
        _ = current_request
        self.results.pop(request_id, None)
        return self.requests.pop(request_id, None) is not None

    def resolve_stale_request(
        self,
        request_id: str,
        current_request: ProjectIORequest | None = None,
    ) -> bool:
        return self.resolve_stale(request_id, current_request)


@pytest.fixture
def snapshot_decision_controller(tmp_path: Path):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = init_shared_root(tmp_path / "project-a" / ".qexp", "gpu-1")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    revision, bindings = runtime.load_registry()
    executor = _SnapshotStubExecutor(binding.runtime_instance_id)
    controller = ProjectIOController(runtime, executor, monotonic=lambda: 100.0)  # type: ignore[arg-type]
    controller.advance_binding_validation(bindings, revision)
    validated = controller.advance_binding_validation(bindings, revision)
    assert binding.project_id in validated
    return (
        controller,
        binding,
        revision,
        {
            "instance_id": "agent-1",
            "pid": 123,
            "visible_gpu_ids": [],
            "reservations": [],
            "heartbeat_interval_seconds": 5.0,
            "started_at": "2026-10-21T00:00:00Z",
            "gpu_policy": {},
        },
    )


def _pending_snapshot_result(
    controller: ProjectIOController,
    binding: Any,
    revision: int,
    inputs: dict[str, Any],
    outcome: str,
    monkeypatch: pytest.MonkeyPatch,
) -> ProjectIOResult:
    executor = controller.executor
    monkeypatch.setattr(executor, "start", lambda _request_id: None)
    controller.advance_machine_snapshot_publications([binding], revision, **inputs)
    (request,) = executor.unresolved_requests()
    failed = outcome == "retryable_error"
    evidence = (
        {}
        if failed
        else {
            "outcome": outcome,
            "reason": "binding_fence" if outcome == "stale" else None,
            "snapshot_at": request.parameters["snapshot_at"],
        }
    )
    result = ProjectIOResult(
        request,
        "retryable_error" if failed else "completed",
        "project_io_machine_snapshot_publish_failed" if failed else None,
        request.parameters["snapshot_at"],
        evidence,
    )
    executor.results[request.request_id] = result  # type: ignore[attr-defined]
    return result


@pytest.mark.parametrize("outcome", ["stale", "retryable_error"])
def test_machine_snapshot_unsuccessful_result(
    snapshot_decision_controller: tuple[ProjectIOController, Any, int, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    controller, binding, revision, inputs = snapshot_decision_controller
    result = _pending_snapshot_result(controller, binding, revision, inputs, outcome, monkeypatch)
    completion = controller.advance_machine_snapshot_publications([binding], revision, **inputs)
    (progress,) = controller.machine_snapshot_health_view()["items"]
    assert progress["stage"] == "backoff"
    if outcome == "stale":
        assert completion == {binding.project_id: dict(result.evidence)}
        assert controller.validated_config(binding, revision) is None
        assert progress["reason_code"] == "publication_failed"
    else:
        assert completion == {}
        assert controller.validated_config(binding, revision) is not None
        assert progress["reason_code"] == result.reason_code


@pytest.mark.parametrize("fault", ["revision_changed", "receipt_write_failed"])
def test_machine_snapshot_published_result(
    snapshot_decision_controller: tuple[ProjectIOController, Any, int, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    from qqtools.plugins.qexp.agent import machine_snapshot_publication

    controller, binding, revision, inputs = snapshot_decision_controller
    result = _pending_snapshot_result(controller, binding, revision, inputs, "published", monkeypatch)
    identity = controller._request_identity(result.request)
    key = controller._snapshot_service_key(identity)
    assert not controller._services.service_retry_is_due(key)
    receipt = controller.runtime.project_paths(binding.project_id)["root"] / "snapshot-observation.json"
    attempted_writes = []
    if fault == "receipt_write_failed":

        def fail_receipt_write(path: Path, record: Any) -> None:
            _ = record
            attempted_writes.append(path)
            raise OSError("receipt unavailable")

        monkeypatch.setattr(machine_snapshot_publication, "atomic_replace", fail_receipt_write)
    completion = controller.advance_machine_snapshot_publications(
        [binding], revision, observed_registry_revision=revision + (fault == "revision_changed"), **inputs
    )
    assert completion == {binding.project_id: dict(result.evidence)}
    assert key not in controller._service_backoff
    (progress,) = controller.machine_snapshot_health_view()["items"]
    assert progress["publication_sequence"] == (1 if fault == "receipt_write_failed" else 0)
    assert attempted_writes == ([receipt] if fault == "receipt_write_failed" else [])
    assert not receipt.exists()
    assert (
        controller._snapshots.health.snapshot_evidence(
            runtime_id=identity.runtime_id,
            project_id=binding.project_id,
            registration_generation=identity.registration_generation,
            agent_instance_id=inputs["instance_id"],
        )
        is None
    )
    controller.advance_machine_snapshot_publications([binding], revision, **inputs)
    assert controller.executor.unresolved_requests() == ()


def test_machine_snapshot_checks_request_identity_before_consumption(
    snapshot_decision_controller: tuple[ProjectIOController, Any, int, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, binding, revision, inputs = snapshot_decision_controller
    executor = controller.executor
    result = _pending_snapshot_result(controller, binding, revision, inputs, "published", monkeypatch)
    other = replace(result.request, registry_revision=revision + 1)
    monkeypatch.setattr(executor, "load_result", lambda _: replace(result, request=other))
    monkeypatch.setattr(executor, "consume", lambda *_: pytest.fail("consumed another request's result"))
    with pytest.raises(project_io_executor_module.ProjectIOProtocolError, match="changed request identity"):
        controller.advance_machine_snapshot_publications([binding], revision, **inputs)
    (progress,) = controller.machine_snapshot_health_view()["items"]
    assert progress["stage"] == "backoff"
    assert executor.unresolved_requests() == (result.request,)


@pytest.mark.parametrize("ambiguous", [False, True], ids=["consume_unavailable", "reset_unavailable"])
def test_machine_snapshot_retains_unconsumed_result(
    snapshot_decision_controller: tuple[ProjectIOController, Any, int, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    ambiguous: bool,
) -> None:
    controller, binding, revision, inputs = snapshot_decision_controller
    executor = controller.executor
    result = _pending_snapshot_result(controller, binding, revision, inputs, "published", monkeypatch)
    request = result.request
    attempted = []

    def unavailable(request_id: str, current_request: ProjectIORequest, *, snapshot_consumer=None) -> Any:
        assert (snapshot_consumer is not None) == (not ambiguous)
        attempted.append((request_id, current_request))
        return False if ambiguous else None

    if ambiguous:
        result = replace(result, status="outcome_unknown", reason_code="project_io_outcome_unknown", evidence={})
        executor.results[request.request_id] = result  # type: ignore[attr-defined]
        monkeypatch.setattr(executor, "reset_ambiguous_machine_snapshot_for_retry", unavailable)
        monkeypatch.setattr(executor, "consume", lambda *_: pytest.fail("consumed an ambiguous result"))
    else:
        monkeypatch.setattr(executor, "consume", unavailable)
    (before,) = controller.machine_snapshot_health_view()["items"]
    assert controller.advance_machine_snapshot_publications([binding], revision, **inputs) == {}
    (after,) = controller.machine_snapshot_health_view()["items"]
    assert attempted == [(request.request_id, request)]
    assert after["stage"] == "result_ready"
    assert after["consecutive_failures"] == before["consecutive_failures"]
    assert after["publication_sequence"] == 0
    assert executor.unresolved_requests() == (request,)


def test_machine_snapshot_offer_loses_residency_before_grant(
    snapshot_decision_controller: tuple[ProjectIOController, Any, int, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qqtools.plugins.qexp.agent import config

    controller, binding, revision, inputs = snapshot_decision_controller
    residents = [binding]
    monkeypatch.setattr(config, "load_agent_config", lambda _runtime: SimpleNamespace(exit_when_idle=True))
    monkeypatch.setattr(controller.runtime.working_set, "resident_bindings", lambda: residents)
    monkeypatch.setattr(
        controller.executor,
        "prepare_machine_snapshot_publish",
        lambda *args, **kwargs: pytest.fail("prepared for a nonresident binding"),
    )
    with controller.admission_turn():
        controller.advance_machine_snapshot_publications(residents, revision, **inputs)
        assert controller.machine_snapshot_health_view()["items"][0]["stage"] == "intent"
        residents.clear()
    assert controller.machine_snapshot_health_view()["items"] == []
    assert controller.executor.unresolved_requests() == ()


def test_machine_snapshot_recovery_intent_consumes_dormant_request(
    snapshot_decision_controller: tuple[ProjectIOController, Any, int, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, binding, revision, inputs = snapshot_decision_controller
    runtime = controller.runtime
    result = _pending_snapshot_result(controller, binding, revision, inputs, "published", monkeypatch)
    runtime.publish_registration_renewal_intent(
        bindings=[binding], registry_revision=revision, renewal_horizon_seconds=10, heartbeat_interval_seconds=5
    )
    runtime.request_recovery_snapshots(datetime.now(timezone.utc).isoformat())
    runtime.publish_machine_snapshot_intent(bindings=[], registry_revision=revision, **inputs)
    intent = runtime.machine_snapshot_intent()
    assert intent.bindings == (binding,)
    controller.advance_binding_validation([], revision)
    assert controller.executor.unresolved_requests() == (result.request,)
    completion = controller.advance_machine_snapshot_publications(intent.bindings, revision, **inputs)
    assert completion == {binding.project_id: dict(result.evidence)}
    assert controller.executor.unresolved_requests() == ()


def test_snapshot_intent_reports_current_executor_reason(
    snapshot_decision_controller: tuple[ProjectIOController, Any, int, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, binding, revision, inputs = snapshot_decision_controller
    snapshot = controller.executor.admission_snapshot
    mode = "hung"

    def observe(**options: Any) -> tuple[dict[str, Any], tuple[ProjectIORequest, ...]]:
        status, requests = snapshot(**options)
        if mode == "hung":
            return {**status, "overdue_worker_count": status["supported_hang_limit"] + 1}, requests
        if mode == "unknown":
            return {**status, "envelope": "unknown", "executor_epoch": None}, requests
        return {**status, "executor_epoch": "f" * 32}, requests

    monkeypatch.setattr(controller.executor, "admission_snapshot", observe)
    controller.advance_machine_snapshot_publications([binding], revision, **inputs)
    (hung,) = controller.machine_snapshot_health_view()["items"]
    assert hung["stage"] == "intent" and hung["request_id"] is None
    assert hung["reason_code"] == "executor_hang_limit_exceeded"

    mode = "unknown"
    controller.advance_machine_snapshot_publications([binding], revision, **inputs)
    (unknown,) = controller.machine_snapshot_health_view()["items"]
    assert unknown["last_attempt_at"] == hung["last_attempt_at"]
    assert unknown["reason_code"] is None

    mode = "replacement"
    controller.advance_machine_snapshot_publications([binding], revision, **inputs)
    assert controller.machine_snapshot_health_view()["items"] == []


# ---------------------------------------------------------------------------
# Controller backoff, validation, rotation, and turn-boundary policies
# ---------------------------------------------------------------------------


def _register_project(tmp_path: Path, name: str, runtime: MachineRuntime) -> tuple[Any, Any, int, Any]:
    cfg = init_shared_root(tmp_path / name / ".qexp", "gpu-1")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    revision, bindings = runtime.load_registry()
    return cfg, binding, revision, bindings


@pytest.mark.parametrize("body", ["ok", "collect", "close", "action"])
@pytest.mark.parametrize("snap", [False, True])
@pytest.mark.parametrize("sched", [None, "before", "after"])
def test_turn_exit_preserves_first_error_and_resets_nested_scope(tmp_path, monkeypatch, body, snap, sched):
    from contextlib import nullcontext

    from qqtools.plugins.qexp.agent.project_io.arbiter import ServiceIntent
    from qqtools.plugins.qexp.agent.project_io.drivers.scheduler_dispatch import PrimaryProbeRound
    from qqtools.plugins.qexp.scheduling.grants import BorrowAdmissionGrant

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, a, _, _ = _register_project(tmp_path, "a", runtime)
    _, b, revision, _ = _register_project(tmp_path, "b", runtime)
    ex = _SnapshotStubExecutor(a.runtime_instance_id)
    c = ProjectIOController(runtime, ex)
    t = c.turn_tracker
    req = ex.prepare_validate_binding(b, revision)
    identity = c._binding_identity(a, revision, ex.epoch)
    assert identity is not None
    ids = frozenset({identity})
    probe = PrimaryProbeRound(
        "round", ids, "digest", {identity: {"continuation": "retained"}}, {identity}, {identity}, "verify"
    )
    grant = BorrowAdmissionGrant(ex.runtime_id, ex.epoch, revision, "gpu", ids, "digest")
    intent = ServiceIntent(identity.request_owner, "primary", "validate_binding", (ex.epoch,))
    events = []
    actions = []
    errors = {name: RuntimeError(name) for name in ("collect", "close", "action", "snapshot", "scheduler")}
    exit_status = []
    orig_poll = ex.admission_snapshot
    orig_snap = c._snapshots.finish_admission
    orig_sched = c._scheduler_driver.on_turn_exit

    def poll(**kwargs):
        events.append("poll")
        if body == "close" and len(events) == 2:
            raise errors["close"]
        return orig_poll(**kwargs)

    def snapshot(status):
        events.append("snapshot")
        exit_status.append(status is not None)
        orig_snap(status)
        if snap:
            raise errors["snapshot"]

    def scheduler():
        events.append("scheduler")
        if sched == "before":
            raise errors["scheduler"]
        orig_sched()
        if sched == "after":
            raise errors["scheduler"]

    def action():
        actions.append("first")
        if body == "action":
            raise errors["action"]

    expected = [
        name
        for name in (body if body != "ok" else None, "snapshot" if snap else None, "scheduler" if sched else None)
        if name
    ]
    with monkeypatch.context() as patch:
        patch.setattr(ex, "admission_snapshot", poll)
        patch.setattr(c._snapshots, "finish_admission", snapshot)
        patch.setattr(c._scheduler_driver, "on_turn_exit", scheduler)
        with pytest.raises(RuntimeError) if expected else nullcontext() as caught:
            with c.admission_turn(), c.admission_turn():
                c._poll_admission_executor()
                assert t._initial_request_ids == {req.request_id}
                c._primary_rounds["gpu"] = probe
                c._borrow_grants["gpu"] = grant
                c._admission.offer(intent, action)
                if body == "collect":
                    raise errors["collect"]
        if expected:
            assert caught.value is errors[expected[0]]
            notes = getattr(caught.value, "__notes__", [])
            assert [note.split(": ")[-1] for note in notes] == expected[1:]
    assert events == ["poll"] * (1 if body == "collect" else 2) + ["snapshot", "scheduler"]
    assert exit_status == [body == "ok"]
    assert not t.scope_active and t._snapshot is None and not t._initial_request_ids
    assert not c._admission.active and not c._admission.pending_count
    assert not c._borrow_grants and not probe.verified
    assert probe.scanned == {identity}
    with c.admission_turn():
        t.poll()
        c._admission.offer(intent, lambda: actions.append("next"))
    assert actions == (["first", "next"] if body in ("ok", "action") else ["next"])


@pytest.mark.parametrize("invalidation", ["registry", "epoch"])
def test_scheduler_subset_preserves_other_service_backoff_until_identity_changes(
    tmp_path: Path,
    invalidation: str,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, deferred, _revision, _bindings = _register_project(tmp_path, "deferred", runtime)
    _cfg, healthy, revision, _bindings = _register_project(tmp_path, "healthy", runtime)
    executor = _SnapshotStubExecutor(healthy.runtime_instance_id)
    controller = ProjectIOController(runtime, executor, monotonic=lambda: 10.0)  # type: ignore[arg-type]

    epoch = executor.status_view()["executor_epoch"]
    identity = controller._binding_identity(deferred, revision, epoch)
    assert identity is not None
    keys = [
        (identity, operation, "default", "")
        for operation in ("recovery_admission", "maintenance_descriptor_advance", "observation_service")
    ]
    for key in keys:
        controller._record_service_failure(key)
    retained = dict(controller._service_backoff)
    controller.advance_scheduler_observations([healthy], revision, lane="gpu", admission_role="primary")
    controller.advance_scheduler_claims(
        [healthy],
        revision,
        lane="gpu",
        admission_role="primary",
        observations={},
        available_gpu_ids=[],
        available_cpu_slots=0,
    )
    assert controller._service_backoff == retained
    assert all(not controller._services.service_retry_is_due(key) for key in keys)

    if invalidation == "registry":
        _cfg, _binding, revision, _bindings = _register_project(tmp_path, "new-peer", runtime)
    else:
        executor.fence_epoch()
        executor.begin_epoch()
    controller.advance_scheduler_observations([healthy], revision, lane="gpu", admission_role="primary")
    assert not controller._service_backoff


@pytest.mark.parametrize("invalidation", ["none", "registry", "epoch"])
def test_unknown_executor_poll_preserves_backoff_until_identity_change_is_observed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalidation: str,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision, _bindings = _register_project(tmp_path, "waiting", runtime)
    executor = _SnapshotStubExecutor(binding.runtime_instance_id)
    controller = ProjectIOController(runtime, executor, monotonic=lambda: 10.0)  # type: ignore[arg-type]

    identity = controller._binding_identity(binding, revision, executor.status_view()["executor_epoch"])
    assert identity is not None
    key = (identity, "recovery_admission", "activation", "consumer")
    controller._record_service_failure(key)
    retained = dict(controller._service_backoff)
    if invalidation == "registry":
        _cfg, _binding, revision, _bindings = _register_project(tmp_path, "new-peer", runtime)
    elif invalidation == "epoch":
        executor.fence_epoch()
        executor.begin_epoch()
    with monkeypatch.context() as patch:
        patch.setattr(executor, "admission_snapshot", lambda **_: (executor._unknown_status(), ()))
        assert controller.advance_recovery_io("recovery_admission", [binding], revision, {binding.project_id: {}}) == {}
        assert not executor.unresolved_requests()
        assert controller._service_backoff == retained
    with controller.admission_turn():
        controller._poll_admission_executor()
    if invalidation == "none":
        assert controller._service_backoff == retained
        assert not controller._services.service_retry_is_due(key)
    else:
        assert not controller._service_backoff


def test_disabled_reservation_reconcile_retry_keeps_independent_backoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision, bindings = _register_project(tmp_path, "project", runtime)
    executor = _SnapshotStubExecutor(binding.runtime_instance_id)
    now = [100.0]
    controller = ProjectIOController(runtime, executor, monotonic=lambda: now[0])  # type: ignore[arg-type]
    controller.advance_binding_validation(bindings, revision)
    assert binding.project_id in controller.advance_binding_validation(bindings, revision)

    value = reserve(
        runtime.root,
        "missing-disabled-task",
        [0],
        attempt_id="missing-disabled-task-attempt-1",
        fencing_token=1,
        project_id=binding.project_id,
        shared_root=str(cfg.shared_root),
        machine_name=binding.machine_name,
    )
    identity = ReservationIdentity.from_record(value["reservation"])
    attach(runtime.root, identity.reservation_id, identity.attempt_id, identity.fencing_token)
    disabled = replace(binding, enabled=False)
    start_calls: list[str] = []

    def fail_start(request_id: str) -> None:
        start_calls.append(request_id)
        return None

    monkeypatch.setattr(executor, "start", fail_start)
    controller.advance_scheduler_reservation_reconciliations([disabled], revision, reservations=[identity])
    assert len(start_calls) == 1

    controller.advance_scheduler_observations([disabled], revision, lane="gpu", admission_role="primary")
    controller.advance_scheduler_reservation_reconciliations([disabled], revision, reservations=[identity])
    assert len(start_calls) == 1

    now[0] += 5.0
    controller.advance_scheduler_reservation_reconciliations([disabled], revision, reservations=[identity])
    assert len(start_calls) == 2


def test_reservation_reconcile_rotates_bounded_binding_slice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision, _bindings = _register_project(tmp_path, "project", runtime)
    executor = _SnapshotStubExecutor(binding.runtime_instance_id)
    controller = ProjectIOController(runtime, executor)  # type: ignore[arg-type]
    executor_epoch = executor.status_view()["executor_epoch"]
    assert isinstance(executor_epoch, str)
    bindings = [replace(binding, project_id=f"project-{index:03d}") for index in range(65)]
    for item in bindings:
        identity = controller._binding_identity(item, revision, executor_epoch)
        assert identity is not None
        controller._validated.add(identity)
    reservations = [
        ReservationIdentity(
            reservation_id=f"{index + 1:032x}",
            acquisition_id=f"{index + 101:032x}",
            project_id=item.project_id,
            task_id=f"task-{index:03d}",
            attempt_id=f"task-{index:03d}-attempt-1",
            fencing_token=1,
            gpu_ids=(index,),
            cpu_slots=None,
            shared_root=str(cfg.shared_root),
            registration_generation=item.registration_generation,
            executor_epoch=executor_epoch,
            executor_request_id=f"{index + 201:032x}",
        )
        for index, item in enumerate(bindings)
    ]
    selected: list[str] = []

    admission = controller.turn_tracker.admission
    original_offer = type(admission).offer

    def record_offer(self: Any, intent: Any, action: Any) -> None:
        if self is admission:
            selected.append(intent.owner[1])
            return
        original_offer(self, intent, action)

    monkeypatch.setattr(type(admission), "offer", record_offer)
    controller.advance_scheduler_reservation_reconciliations(bindings, revision, reservations=reservations)
    first = tuple(selected)
    assert len(first) == 64
    assert bindings[-1].project_id not in first

    selected.clear()
    controller.advance_scheduler_reservation_reconciliations(bindings, revision, reservations=reservations)
    assert len(selected) == 64
    assert bindings[-1].project_id in selected


def test_controller_resolves_stale_event_request_after_binding_revision_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision, bindings = _register_project(tmp_path, "project-a", runtime)
    executor = _SnapshotStubExecutor(binding.runtime_instance_id)
    controller = ProjectIOController(runtime, executor)  # type: ignore[arg-type]
    controller.advance_binding_validation(bindings, revision)
    assert binding.project_id in controller.advance_binding_validation(bindings, revision)

    event_id = "e" * 32
    source = local_paths(runtime.project_paths(binding.project_id)["root"])["events"] / "machine" / f"{event_id}.json"
    atomic_replace(
        source,
        {
            "event_id": event_id,
            "event_type": "stale",
            "task_id": None,
            "machine_name": "gpu-1",
            "timestamp": "2026-09-28T00:00:00+00:00",
            "details": {},
        },
    )
    monkeypatch.setattr(executor, "start", lambda _request_id, **_kwargs: None)
    controller.advance_maintenance_event_flushes(bindings, revision)
    assert executor.unresolved_requests()

    runtime.set_enabled(binding.project_id, False)
    current_revision, current_bindings = runtime.load_registry()
    controller.advance_maintenance_event_flushes(current_bindings, current_revision)

    assert executor.unresolved_requests() == ()
    assert source.exists()


def test_unknown_executor_state_hides_cached_validation(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision, bindings = _register_project(tmp_path, "project-a", runtime)
    executor = _SnapshotStubExecutor(binding.runtime_instance_id)
    controller = ProjectIOController(runtime, executor)  # type: ignore[arg-type]
    controller.advance_binding_validation(bindings, revision)
    assert binding.project_id in controller.advance_binding_validation(bindings, revision)

    executor.envelope = "unknown"
    current = controller.advance_binding_validation(bindings, revision)

    assert current == {}
    assert controller.validated_config(binding, revision) is None


@pytest.mark.parametrize("failure_mode", ["raise", "none"])
def test_binding_validation_retries_same_request_after_start_failure_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision, bindings = _register_project(tmp_path, "project-a", runtime)
    executor = _SnapshotStubExecutor(binding.runtime_instance_id)
    calls = 0

    def fail_once(request_id: str) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            if failure_mode == "raise":
                raise OSError("synthetic start failure")
            return None
        return SimpleNamespace(request_id=request_id)

    monkeypatch.setattr(executor, "start", fail_once)
    now = [100.0]
    controller = ProjectIOController(runtime, executor, monotonic=lambda: now[0])  # type: ignore[arg-type]
    # Remove auto-completed result until second start succeeds.
    original_prepare = executor.prepare_validate_binding

    def prepare_pending(b: Any, rev: int) -> ProjectIORequest:
        req = original_prepare(b, rev)
        executor.results.pop(req.request_id, None)
        return req

    monkeypatch.setattr(executor, "prepare_validate_binding", prepare_pending)
    controller.advance_binding_validation(bindings, revision)
    prepared = executor.unresolved_requests()
    assert len(prepared) == 1

    controller.advance_binding_validation(bindings, revision)
    assert calls == 1
    now[0] += 5.0
    controller.advance_binding_validation(bindings, revision)

    assert calls == 2
    assert executor.unresolved_requests() == prepared


def test_validation_uses_both_free_slots_when_supported_hang_limit_is_reached(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, first, _revision, _bindings = _register_project(tmp_path, "project-a", runtime)
    _cfg_b, second, _revision, _bindings = _register_project(tmp_path, "project-b", runtime)
    _cfg_c, hung_a, _revision, _bindings = _register_project(tmp_path, "hung-a", runtime)
    _cfg_d, hung_b, revision, bindings = _register_project(tmp_path, "hung-b", runtime)
    executor = _SnapshotStubExecutor(first.runtime_instance_id)
    for item in (hung_a, hung_b):
        executor.prepare_activation_observe(item, revision)
    executor.overdue_worker_count = 2
    executor.envelope = "degraded"
    controller = ProjectIOController(runtime, executor)  # type: ignore[arg-type]

    assert controller.advance_binding_validation(bindings, revision) == {}
    requests = executor.unresolved_requests()
    assert len(requests) == 4
    assert {request.project_id for request in requests if request.operation_kind == "validate_binding"} == {
        first.project_id,
        second.project_id,
    }


def test_snapshot_reset_copies_retry_time_and_preserves_failure_count(snapshot_decision_controller, monkeypatch):
    controller, binding, revision, inputs = snapshot_decision_controller
    executor = controller.executor
    driver = controller._heartbeat_driver
    now = 100.0
    monkeypatch.setattr(controller, "_monotonic", lambda: now)
    monkeypatch.setattr(driver.snapshots.health, "_utc_clock", lambda: "2026-12-01T00:00:00Z")
    result = _pending_snapshot_result(controller, binding, revision, inputs, "published", monkeypatch)
    request = result.request
    identity = controller._services.request_identity(request)
    key = driver.snapshot_service_key(identity)
    executor.results[request.request_id] = replace(
        result, status="outcome_unknown", reason_code="project_io_outcome_unknown", evidence={}
    )
    controller.advance_machine_snapshot_publications([binding], revision, **inputs)
    progress = driver.snapshots.health._progress[identity, inputs["instance_id"]]
    assert progress.retry_deadline == controller._service_ledger.backoffs[key].retry_at == 110.0
    assert controller.machine_snapshot_health_view()["items"][0]["retry_at"] == "2026-12-01T00:00:10Z"
    executor.results.clear()
    monkeypatch.setattr(executor, "start", lambda rid: object())
    now = 110.0
    controller.advance_machine_snapshot_publications([binding], revision, **inputs)
    item = controller.machine_snapshot_health_view()["items"][0]
    assert key not in controller._service_ledger.backoffs
    assert item["stage"] == "started" and item["retry_at"] is None
    assert item["consecutive_failures"] == 2
    executor.results[request.request_id] = result
    controller.advance_machine_snapshot_publications([binding], revision, **inputs)
    assert controller.machine_snapshot_health_view()["items"][0]["consecutive_failures"] == 0
    driver.snapshots.health.prune({replace(identity, registry_revision=revision + 1)})
    assert controller.machine_snapshot_health_view()["items"] == []


@pytest.mark.parametrize("case", ["valid", "mismatch", "invalidated"])
def test_resolution_updates_only_exact_active_membership(snapshot_decision_controller, case):
    controller, binding, revision, _ = snapshot_decision_controller
    tracker = controller.turn_tracker
    request = controller.executor.prepare_validate_binding(binding, revision)
    with controller.admission_turn():
        tracker.poll()
        tracker.started_requests.add(request.request_id)
        snapshot = tracker._snapshot
        assert snapshot.status["free_slot_count"] == 3
        if case == "invalidated":
            tracker.invalidate()
        observed = replace(request, registry_revision=revision + 1) if case == "mismatch" else request
        tracker.on_resolved(request.request_id, observed)
        assert (request.request_id in tracker.started_requests) == (case == "mismatch")
        assert (request.request_id in snapshot.unresolved_by_id) == (case != "valid")
        assert snapshot.status["free_slot_count"] == (4 if case == "valid" else 3)
