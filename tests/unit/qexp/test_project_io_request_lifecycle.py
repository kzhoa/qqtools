"""Operation permissions and exact Project I/O driver lifecycle effects."""

import json
from dataclasses import replace
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock

import pytest

from qqtools.plugins.qexp.agent.project_io.drivers.activation_working_set import ActivationWorkingSetDriver
from qqtools.plugins.qexp.agent.project_io.drivers.common import DriverServices
from qqtools.plugins.qexp.agent.project_io.drivers.machine_heartbeat_renewal import MachineHeartbeatRenewalDriver
from qqtools.plugins.qexp.agent.project_io.drivers.maintenance_and_upgrade import MaintenanceAndUpgradeDriver
from qqtools.plugins.qexp.agent.project_io.drivers.request_decisions import BACKGROUND_FIELDS, RequestWait
from qqtools.plugins.qexp.agent.project_io.drivers.scheduler_dispatch import SchedulerDispatchDriver
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor, ProjectIOProtocolError
from qqtools.plugins.qexp.agent.project_io.ledger import OperationLedger
from qqtools.plugins.qexp.agent.project_io.protocol import PROJECT_IO_OPERATIONS, ProjectIORequest

# Independent operation inventory. A new operation needs an explicit decision
# about each permission before these tests can pass.
ACTIVATION_RESET = {
    "submission_control_service",
    "observation_service",
    "progress_projection",
    "legacy_capture_read",
    "legacy_capture_scan",
    "recovery_source_hold",
    "recovery_admission",
    "recovery_source_release",
    "recovery_group_authority",
    "recovery_capture_transition",
    "activation_consumer_register",
    "activation_consumer_ack",
    "activation_consumer_retire",
    "authority_termination_commit",
    "authority_terminal_publish",
    "authority_running_publish",
}
STALE_UNKNOWN = {"scheduling_readiness_publish", "authority_renewal"}
CONSUME_UNKNOWN = {"activation_observe", "authority_service", "authority_terminal_observe"}
ACTIVATION = ACTIVATION_RESET | STALE_UNKNOWN | CONSUME_UNKNOWN
OTHER_RESET = {"maintenance_descriptor_advance", "maintenance_flush_event", "scheduler_launch_authorize"}
SHARED = ACTIVATION | OTHER_RESET | {"scheduler_ready_index_build"}
SPECIAL = {
    "machine_snapshot_publish",
    "registration_renew",
    "scheduler_claim",
    "scheduler_reservation_reconcile",
    "upgrade_service",
    "validate_binding",
    "group_service_probe",
    "group_service_advance",
    "scheduler_observe",
    "scheduler_primary_probe",
    "scheduler_verify_primary_emptiness",
    "scheduler_quiescence_probe",
}
ALL_KINDS = SHARED | SPECIAL


def test_complete_request_inventory():
    assert ALL_KINDS == set(PROJECT_IO_OPERATIONS)
    assert (len(ALL_KINDS), len(ACTIVATION), len(SHARED), len(ACTIVATION_RESET)) == (37, 21, 25, 16)


def request_context(kind):
    binding = SimpleNamespace(
        project_id="p",
        machine_name="gpu",
        runtime_instance_id="runtime",
        runtime_root="/rt",
        shared_root="/project",
        registration_generation="gen",
        enabled=True,
    )
    request = Mock(
        spec=ProjectIORequest,
        runtime_id="runtime",
        executor_epoch="epoch",
        request_id="id",
        operation_kind=kind,
        project_id="p",
        canonical_shared_root="/project",
        registration_generation="gen",
        registry_revision=1,
        source_revisions={},
        parameters={"machine_name": "gpu", "targets": [{"machine_name": "gpu"}]},
    )
    executor = Mock(spec=ProjectIOExecutor, runtime_id="runtime")
    executor._load_process.side_effect = FileNotFoundError
    tracker = SimpleNamespace(
        observed_executor_epoch="epoch",
        started_requests=set(),
        admission=SimpleNamespace(offer=Mock()),
        poll=Mock(
            return_value=(
                {
                    "executor_epoch": "epoch",
                    "envelope": "healthy",
                    "overdue_worker_count": 0,
                    "supported_hang_limit": 2,
                },
                (request,),
            )
        ),
    )
    clock = Mock(return_value=100.0)
    services = DriverServices(
        SimpleNamespace(root="/rt", working_set=None, maintenance_waits={}),
        executor,
        tracker,
        OperationLedger(monotonic=clock),
        clock,
        lambda: "2026-12-01T00:00:00Z",
    )
    return services, request, binding


@pytest.mark.parametrize("kind", sorted(ACTIVATION))
@pytest.mark.parametrize("stale", [False, True])
def test_activation_routes_unknown_and_stale_requests(kind, stale):
    services, request, binding = request_context(kind)
    executor = services.executor
    executor.load_result.return_value = SimpleNamespace(request=request, status="outcome_unknown")
    executor.consume.return_value = None
    driver = ActivationWorkingSetDriver(services)
    parameters = {"targets": request.parameters["targets"]}
    if kind.startswith("authority_") and kind not in {"authority_service", "authority_terminal_observe"}:
        parameters["source_revisions"] = {}
    driver.advance_activation_io(kind, [] if stale else [binding], 1, {"p": parameters}, require_validated=False)
    effects = [call[0] for call in executor.method_calls]
    if stale:
        specialized = kind.startswith("authority_") and kind != "authority_service"
        resolver = f"resolve_stale_{kind}" if specialized else "resolve_stale_request"
        assert effects == ["load_result", resolver]
    else:
        effect = (
            "reset_ambiguous_service_for_retry"
            if kind in ACTIVATION_RESET
            else "resolve_stale_request"
            if kind in STALE_UNKNOWN
            else "consume"
        )
        assert effects == ["_load_process", "load_result", effect]
        if kind in ACTIVATION_RESET:
            executor.reset_ambiguous_service_for_retry.assert_called_once_with("id", request, expected_kind=kind)
        assert bool(services.service_ledger.backoffs) == (kind not in CONSUME_UNKNOWN)


@pytest.mark.parametrize("state", ["absent", "building", "active", "degraded", "failed"])
def test_ready_index_backoff_and_settlement(state):
    services, request, binding = request_context("scheduler_ready_index_build")
    identity = services.request_identity(request)
    driver = SchedulerDispatchDriver(services)
    policy = driver.ready_index_build_policy
    policy.mark_needed(identity, lambda _: False)
    policy.mark_compaction_needed(identity, lambda _: False)
    policy.on_completion = Mock(wraps=policy.on_completion)
    key = (identity, policy.kind, policy.service, "advance")
    services.record_service_failure(key)
    evidence = {"state": state}
    if state == "building":
        evidence.update(build_id="build", phase="scan")
    result = SimpleNamespace(
        request=request, status="completed" if state != "failed" else "retryable_error", evidence=evidence
    )
    services.executor.load_result.return_value = services.executor.consume.return_value = result
    driver._advance_scheduler_work(policy, {identity: binding}, (request,), (), 1)
    if state == "failed":
        policy.on_completion.assert_not_called()
        assert services.service_ledger.backoffs[key].consecutive_failures == 2
    else:
        policy.on_completion.assert_called_once_with(identity, evidence)
        assert key not in services.service_ledger.backoffs
    settled = state in {"active", "degraded"}
    assert (identity in policy.settled) == settled
    assert (identity in policy.needed) == (not settled)
    assert (identity in policy.compaction_needed) == (not settled)


@pytest.mark.parametrize("kind", ["recovery_admission", "recovery_group_authority"])
def test_waiting_recovery_is_not_a_failure(kind):
    services, request, binding = request_context(kind)
    driver = ActivationWorkingSetDriver(services)
    result = SimpleNamespace(request=request, status="completed", evidence={"state": "waiting"})
    services.executor.load_result.return_value = services.executor.consume.return_value = result
    driver.advance_activation_io(
        kind, [binding], 1, {"p": {"targets": request.parameters["targets"]}}, require_validated=False
    )
    delay = services.service_ledger.backoffs[(services.request_identity(request), kind, "activation", "consumer")]
    assert (delay.consecutive_failures, delay.retry_at) == (0, 101.0)


@pytest.mark.parametrize("kind", ["maintenance_descriptor_advance", "maintenance_flush_event"])
def test_first_missing_request_deadline(kind):
    services, request, binding = request_context(kind)
    services.validated.add(services.request_identity(request))
    services.executor.load_result.return_value = None
    driver = MaintenanceAndUpgradeDriver(services)
    descriptor = kind == "maintenance_descriptor_advance"
    advance = driver.advance_maintenance_descriptor_work if descriptor else driver.advance_maintenance_event_flushes
    advance([binding], 1)
    if descriptor:
        services.executor.start.assert_not_called()
        services.monotonic.return_value = 104.99
        advance([binding], 1)
        services.executor.start.assert_not_called()
        services.monotonic.return_value = 105.0
        advance([binding], 1)
    services.executor.start.assert_called_once_with("id")
    assert not services.service_ledger.backoffs
    assert services.started_requests == {"id"}


@pytest.mark.parametrize("seeded", [False, True])
def test_registration_reset_preserves_diagnostics_and_retry_deadlines(seeded):
    services, request, binding = request_context("registration_renew")
    identity = services.request_identity(request)
    driver = MachineHeartbeatRenewalDriver(services)
    key = driver.registration_renew_service_key(identity)
    health = driver.registration_renewal_health
    health.reconcile("epoch", {identity.request_owner}, frozenset({identity}))
    executor = services.executor
    executor.load_result.return_value = SimpleNamespace(request=request, status="outcome_unknown")
    executor.reset_ambiguous_registration_renew_for_retry.return_value = False

    def advance():
        driver.collect_registration_renewals([binding], 1, 10, should_acknowledge_prepare_failure=False)
        return driver.registration_renewal_health_view()["items"][0]

    if seeded:
        services.record_service_failure(key)
    previous = dict(services.service_ledger.backoffs)
    item = advance()
    assert item["blocking_reason"] == "request_outcome_unknown"
    assert item["next_retry_at"] is None and health._observations[identity].retry_at is None
    assert services.service_ledger.backoffs == previous
    executor.reset_ambiguous_registration_renew_for_retry.return_value = True
    item = advance()
    delay = 10 if seeded else 5
    assert item["next_retry_at"] == f"2026-12-01T00:00:{delay:02d}Z"
    assert health._observations[identity].retry_at == services.service_ledger.backoffs[key].retry_at == 100 + delay
    executor.load_result.return_value = None
    services.monotonic.return_value = 100 + delay - 0.01
    advance()
    executor.start.assert_not_called()
    services.monotonic.return_value = 100 + delay
    assert advance()["next_retry_at"] is None
    executor.start.assert_called_once_with("id")
    assert health._observations[identity].retry_at is None and key not in services.service_ledger.backoffs

    # A roster edit retains the outcome but cannot inherit a pending retry.
    driver._record_registration_renewal_failure(key, blocking_reason="request_start_failed")
    assert health._observations[identity].retry_at is not None
    successor = replace(identity, registry_revision=2)
    health.reconcile("epoch", set(), frozenset({successor}))
    assert health.view()["items"][0]["last_outcome"] == "outcome_unknown"
    assert health._observations[successor].retry_at is None
    assert health.view()["items"][0]["next_retry_at"] is None
    health.reconcile("epoch", set(), frozenset({replace(successor, registration_generation="new")}))
    assert health.view()["items"] == []


def test_stale_mutation_retries_only_at_deadline_and_omitted_terminal_stays_pending():
    kind = "authority_terminal_publish"
    services, request, _ = request_context(kind)
    driver = ActivationWorkingSetDriver(services)
    executor = services.executor
    services.started_requests.add("id")
    executor.load_result.return_value = SimpleNamespace(request=request, status="retryable_error")
    executor.resolve_stale_authority_terminal_publish.return_value = False
    driver.advance_activation_io(kind, [], 1, {}, require_validated=False)
    assert not executor.method_calls and "id" in services.started_requests
    key = (services.request_identity(request), kind, "authority", "attempt")
    for now in (100, 104.99, 105):
        services.monotonic.return_value = now
        driver.advance_activation_io(kind, [], 1, {"p": {}}, require_validated=False)
        assert executor.resolve_stale_authority_terminal_publish.call_count == int(now == 105)
    assert services.service_ledger.backoffs[key].retry_at == 115
    executor.resolve_stale_authority_terminal_publish.return_value = True
    services.monotonic.return_value = 115.0
    driver.advance_activation_io(kind, [], 1, {"p": {}}, require_validated=False)
    assert not services.service_ledger.backoffs and not services.started_requests


@pytest.mark.parametrize("advance", [True, False])
def test_group_reset_precedes_consume_and_retry(advance):
    kind = "group_service_advance" if advance else "group_service_probe"
    services, request, binding = request_context(kind)
    services.validated.add(services.request_identity(request))
    driver = ActivationWorkingSetDriver(services)
    driver.group_service = Mock()
    driver.group_service.next_offer.return_value = None
    executor = services.executor
    executor.load_result.return_value = SimpleNamespace(request=request, status="outcome_unknown")
    executor.consume.return_value = None
    services.started_requests.add(request.request_id)
    driver.advance_group_service_probes([binding], 1)
    assert [call[0] for call in executor.method_calls] == [
        "load_result",
        "reset_ambiguous_replayable_request_for_retry" if advance else "consume",
    ]
    assert bool(services.started_requests) != advance
    assert bool(services.service_ledger.backoffs) == advance


def test_upgrade_refused_reset_still_attempts_due_request():
    services, request, binding = request_context("upgrade_service")
    driver = MaintenanceAndUpgradeDriver(services)
    executor = services.executor
    executor.load_result.return_value = SimpleNamespace(request=request, status="outcome_unknown")
    executor.reset_ambiguous_upgrade_service_for_retry.return_value = False
    driver.advance_upgrade_work([binding], 1, await_health_observation=True)
    assert [call[0] for call in executor.method_calls] == [
        "_load_process",
        "load_result",
        "reset_ambiguous_upgrade_service_for_retry",
        "start",
    ]


@pytest.mark.parametrize("kind", ["activation_observe", "authority_service"])
def test_activation_candidate_requires_current_eligible_unprocessed_binding(kind):
    services, request, binding = request_context(kind)
    driver = ActivationWorkingSetDriver(services)
    offer = services.turn_tracker.admission.offer
    identity = services.request_identity(request)
    key = (
        (identity, kind, "activation", "consumer")
        if kind == "activation_observe"
        else (identity, kind, "authority", "attempt")
    )

    def collect():
        driver.advance_activation_io(
            kind, [binding], 1, {"p": {"targets": request.parameters["targets"]}}, require_validated=True
        )

    status, requests = services.turn_tracker.poll.return_value
    services.turn_tracker.poll.return_value = (status, ())
    collect()
    services.validated.add(identity)
    services.record_service_failure(key)
    collect()
    services.monotonic.return_value = 105.0
    status["overdue_worker_count"] = 3
    collect()
    status["overdue_worker_count"] = 2
    services.turn_tracker.poll.return_value = (status, requests)
    services.executor._load_process.side_effect = None
    collect()
    offer.assert_not_called()
    services.turn_tracker.poll.return_value = (status, ())
    collect()
    offer.assert_called_once()


@pytest.mark.parametrize("kind", sorted(ALL_KINDS - ACTIVATION))
def test_unrelated_operation_never_enters_activation_poll(kind):
    services, request, binding = request_context(kind)
    services.started_requests.add("other")
    with pytest.raises(KeyError):
        ActivationWorkingSetDriver(services).advance_activation_io(kind, [binding], 1, {}, require_validated=False)
    services.turn_tracker.poll.assert_not_called()
    assert services.started_requests == {"other"}
    assert services.executor.method_calls == [] and not services.service_ledger.backoffs


@pytest.mark.parametrize("kind", sorted(ALL_KINDS))
def test_executor_exact_service_reset_grant(kind):
    services, request, _ = request_context(kind)
    executor = services.executor
    reset = ProjectIOExecutor.reset_ambiguous_service_for_retry
    locked = executor._reset_ambiguous_request_for_retry
    if kind in ACTIVATION_RESET | OTHER_RESET:
        for accepted in (False, True):
            locked.return_value = accepted
            assert reset(executor, "id", request, expected_kind=kind) is accepted
            locked.assert_called_once_with("id", request, operation_kind=kind)
            locked.reset_mock()
    else:
        with pytest.raises(ValueError):
            reset(executor, "id", request, expected_kind=kind)
    with pytest.raises(ValueError):
        reset(executor, "another", request, expected_kind=kind)
    with pytest.raises(ValueError):
        reset(
            executor,
            "id",
            request,
            expected_kind="progress_projection" if kind != "progress_projection" else "observation_service",
        )
    with pytest.raises(ValueError):
        reset(executor, "id", object(), expected_kind=kind)
    locked.assert_not_called()


@pytest.mark.parametrize("kind", sorted(ALL_KINDS))
def test_current_service_grant_precedes_observation(kind, monkeypatch):
    services, request, _ = request_context(kind)
    services.started_requests.add("id")
    result = SimpleNamespace(status="completed", request=request)
    observe = Mock(return_value=result)
    monkeypatch.setattr(DriverServices, "observe_request", observe)
    identity = services.request_identity(request)
    key = (identity, kind, "service", "advance")
    # Only the patched observation may access hints or ledger state.
    tracker, ledger = services.turn_tracker, services.service_ledger
    services.turn_tracker = services.service_ledger = object()
    if kind in SHARED:
        assert services.result_for_consumption(request, key, mismatch_message="mismatch") is result
        observe.assert_called_once_with(request, mismatch_message="mismatch")
        observe.reset_mock()
    else:
        with pytest.raises(ValueError):
            services.result_for_consumption(request, key, mismatch_message="mismatch")
    other = "progress_projection" if kind != "progress_projection" else "observation_service"
    for mismatch in [(identity, other, *key[2:]), (replace(identity, registry_revision=2), *key[1:])]:
        with pytest.raises(ValueError):
            services.result_for_consumption(request, mismatch, mismatch_message="mismatch")
    observe.assert_not_called()
    assert tracker.started_requests == {"id"}
    assert not ledger.backoffs and services.executor.method_calls == []


def test_observation_preserves_busy_hint_and_checks_result_before_effects():
    services, request, _ = request_context("activation_observe")
    executor = services.executor
    executor._load_process.side_effect = None
    executor.load_result.return_value = SimpleNamespace(request=object())
    assert services.observe_request(request, mismatch_message="identity") is RequestWait.PROCESS_PRESENT
    executor.load_result.assert_not_called()
    assert services.started_requests == {"id"}
    executor._load_process.side_effect = FileNotFoundError
    with pytest.raises(ProjectIOProtocolError, match="^identity$"):
        services.observe_request(request, mismatch_message="identity")
    assert not services.started_requests and not services.service_ledger.backoffs
    executor.load_result.return_value = None
    assert services.observe_request(request, mismatch_message="identity") is RequestWait.NO_START_HINT
    services.started_requests.add("id")
    assert services.observe_request(request, mismatch_message="identity") is RequestWait.START_DISAPPEARED
    executor.load_result.side_effect = FileNotFoundError
    with pytest.raises(FileNotFoundError):
        services.observe_request(request, mismatch_message="identity")


@pytest.mark.parametrize("kind", sorted(OTHER_RESET | {"scheduler_ready_index_build", "observation_service"}))
def test_reset_error_boundaries_and_exact_retry(kind):
    services, request, _ = request_context(kind)
    executor = services.executor
    executor.load_result.return_value = SimpleNamespace(request=request, status="outcome_unknown")
    reset = (
        executor.reset_ambiguous_scheduler_work
        if kind == "scheduler_ready_index_build"
        else executor.reset_ambiguous_service_for_retry
    )
    key = (services.request_identity(request), kind, "service", "step")
    reset.side_effect = OSError
    if kind.startswith("maintenance_"):
        with pytest.raises(OSError):
            services.result_for_consumption(request, key, mismatch_message="unexpected")
    else:
        assert services.result_for_consumption(request, key, mismatch_message="unexpected") is None
    assert not services.service_ledger.backoffs
    reset.side_effect = None
    reset.return_value = False
    assert services.result_for_consumption(request, key, mismatch_message="unexpected") is None
    assert not services.service_ledger.backoffs
    reset.return_value = True
    assert services.result_for_consumption(request, key, mismatch_message="unexpected") is None
    assert services.service_ledger.backoffs[key].retry_at == 105
    executor.load_result.return_value = None
    services.monotonic.return_value = 105
    services.observed_executor_epoch = "new"
    assert services.result_for_consumption(request, key, mismatch_message="unexpected") is None
    if kind == "maintenance_flush_event":
        executor.start.assert_called_once_with("id")
    else:
        executor.start.assert_not_called()
        assert services.service_ledger.backoffs[key].consecutive_failures == 2
    executor.consume.assert_not_called()


def test_background_fields_are_unique_and_exclude_privileged_operations():
    kinds = [kind for kind, _ in BACKGROUND_FIELDS]
    assert len(kinds) == len(set(kinds))
    assert set(kinds) == {kind for kind in ACTIVATION if not kind.startswith("authority_")}
    for _, fields in BACKGROUND_FIELDS:
        if fields is not None:
            assert len(fields) == len(set(fields))
            assert "machine_name" not in fields


@pytest.mark.parametrize("reordered", [False, True])
def test_background_json_identity_and_detached_completion(reordered):
    kind = "observation_service"
    services, request, binding = request_context(kind)
    request.parameters = MappingProxyType({"machine_name": "gpu", "targets": ("a", "b")})
    payload = MappingProxyType({"rows": (MappingProxyType({"name": "original"}),)})
    executor = services.executor
    executor.load_result.return_value = SimpleNamespace(request=request, status="completed", evidence={})
    executor.consume.return_value = SimpleNamespace(request=request, status="completed", evidence=payload)
    offer = services.turn_tracker.admission.offer
    result = ActivationWorkingSetDriver(services).advance_activation_io(
        kind, [binding], 1, {"p": {"targets": ["b", "a"] if reordered else ["a", "b"]}}, require_validated=False
    )
    if reordered:
        assert result == {}
        executor.resolve_stale_request.assert_called_once_with("id", request)
        executor.consume.assert_not_called()
        offer.assert_called_once()
    else:
        executor.consume.assert_called_once_with("id", request)
        offer.assert_not_called()
        assert json.loads(json.dumps(result)) == {"p": {"rows": [{"name": "original"}]}}
        result["p"]["rows"][0]["name"] = "changed"
        assert payload["rows"][0]["name"] == "original"


@pytest.mark.parametrize("missing", [False, True])
def test_background_grant_selects_exact_required_fields(missing):
    kind = "recovery_capture_transition"
    services, request, binding = request_context(kind)
    status, _ = services.turn_tracker.poll.return_value
    services.turn_tracker.poll.return_value = (status, ())
    offer = services.turn_tracker.admission.offer
    prepare = services.executor.prepare_recovery_capture_transition
    prepare.return_value = request
    parameters = {"completion_digest": "digest", "ignored": True}
    if not missing:
        parameters["phase"] = "capture"
    ActivationWorkingSetDriver(services).advance_activation_io(
        kind, [binding], 1, {"p": parameters}, require_validated=False
    )
    offer.assert_called_once()
    prepare.assert_not_called()
    grant = offer.call_args.args[1]
    if missing:
        with pytest.raises(KeyError, match="phase"):
            grant()
        prepare.assert_not_called()
    else:
        grant()
        prepare.assert_called_once_with(binding, 1, completion_digest="digest", phase="capture")


class _PrepareLookup:
    def __init__(self, target):
        self.target = target
        self.reads = []

    def __getattr__(self, name):
        if name.startswith("prepare_"):
            self.reads.append(name)
        return getattr(self.target, name)


@pytest.mark.parametrize(
    "kind,suffix",
    [
        ("maintenance_descriptor_advance", ("descriptor", "advance")),
        ("maintenance_flush_event", ("events", "flush")),
        ("scheduler_ready_index_build", ("ready_index", "advance")),
        ("observation_service", ("activation", "consumer")),
    ],
)
@pytest.mark.parametrize("failure", ["start", "loss", "capture", "success"])
def test_ordinary_deferred_grant_loss_and_settlement(kind, suffix, failure):
    services, req, binding = request_context(kind)
    identity = services.request_identity(req)
    services.validated.add(identity)
    key = (identity, kind, *suffix)
    executor = services.executor
    services.executor = watch = _PrepareLookup(executor)
    working = services.runtime.working_set = Mock()
    if failure == "capture":
        working.begin_turn.side_effect = RuntimeError("capture")
    status, _ = services.turn_tracker.poll.return_value
    services.turn_tracker.poll.return_value = (status, ())
    services.observed_executor_epoch = "epoch"
    offer = services.turn_tracker.admission.offer
    getattr(executor, "prepare_" + kind).return_value = req
    if kind == "observation_service":
        driver = ActivationWorkingSetDriver(services)

        def advance():
            return driver.advance_activation_io(
                kind, [binding], 1, {"p": {"targets": req.parameters["targets"]}}, require_validated=True
            )
    elif kind == "scheduler_ready_index_build":
        driver = SchedulerDispatchDriver(services)
        driver.mark_ready_index_needed(identity)

        def advance():
            return driver.advance_scheduler_ready_index_builds([binding], 1)
    else:
        driver = MaintenanceAndUpgradeDriver(services)
        driver._next_local_event = lambda _: ("bucket", "file", "id", "digest")
        method = (
            driver.advance_maintenance_event_flushes
            if kind == "maintenance_flush_event"
            else driver.advance_maintenance_descriptor_work
        )

        def advance():
            return method([binding], 1)

    advance()
    assert watch.reads == [] and not executor.method_calls, (kind, watch.reads)
    offer.assert_called_once()
    if failure == "start":
        executor.start.side_effect = OSError("start")
    raised = False
    try:
        offer.call_args.args[1]()
    except RuntimeError as exc:
        assert str(exc) == "capture"
        raised = True
    assert watch.reads == ["prepare_" + kind]
    assert raised == (kind == "maintenance_descriptor_advance" and failure == "capture")
    if raised:
        assert not services.service_ledger.backoffs and not executor.start.called
    elif failure == "start" or failure == "capture" and kind == "observation_service":
        assert set(services.service_ledger.backoffs) == {key}
        assert services.service_ledger.backoffs[key].retry_at == 105.0
    else:
        assert services.started_requests == {"id"}
        services.turn_tracker.poll.return_value = (status, (req,))
        offer.reset_mock()
        if failure == "loss":
            executor.load_result.return_value = None
            advance()
            if kind in {"scheduler_ready_index_build", "maintenance_descriptor_advance"}:
                assert set(services.service_ledger.backoffs) == {key}
                assert executor.start.call_count == 1
                services.monotonic.return_value = 105.0
                advance()
            assert executor.start.call_count == 2
            assert not services.service_ledger.backoffs
        consumed = SimpleNamespace(
            request=req,
            status="completed",
            evidence=dict(outcome="flushed", maintenance_state="completed", next_due_at=None, state="active"),
        )
        executor.load_result.return_value = SimpleNamespace(request=req, status="completed", evidence={})
        executor.consume.return_value = consumed
        services.record_service_failure(key)
        assert advance() == {"p": consumed.evidence}
        assert not services.service_ledger.backoffs
        offer.assert_not_called()


@pytest.mark.parametrize("resolved", [False, True])
def test_descriptor_stale_turn_is_retired_only_after_resolution(resolved):
    services, request, _ = request_context("maintenance_descriptor_advance")
    services.runtime.working_set = Mock()
    driver = MaintenanceAndUpgradeDriver(services)
    turn = object()
    driver.maintenance_descriptor_turns["id"] = turn
    services.started_requests.add("id")
    services.executor.resolve_stale_request.return_value = resolved
    assert driver.advance_maintenance_descriptor_work([], 1) == {}
    services.executor.resolve_stale_request.assert_called_once_with("id", request)
    assert driver.maintenance_descriptor_turns == ({} if resolved else {"id": turn})
    assert services.started_requests == (set() if resolved else {"id"})
    services.runtime.working_set.acknowledge.assert_not_called()


@pytest.mark.parametrize("kind", ["scheduler_launch_authorize", "unknown"])
def test_ordinary_pass_rejects_unregistered_or_proof_dependent_work(kind):
    from qqtools.plugins.qexp.agent.project_io.drivers.ordinary import OrdinaryPass

    services, _, _ = request_context(kind)
    with pytest.raises(ValueError, match="ordinary"):
        OrdinaryPass(services, kind, {})
    assert not services.executor.method_calls


def test_ready_index_stops_iterating_at_first_eligible_offer(monkeypatch):
    services, request, binding = request_context("scheduler_ready_index_build")
    identity = services.request_identity(request)
    services.validated.add(identity)
    status, _ = services.turn_tracker.poll.return_value
    services.turn_tracker.poll.return_value = (status, ())
    offer = services.turn_tracker.admission.offer
    driver = SchedulerDispatchDriver(services)

    def candidates(current, *, can_start):
        assert can_start and current == {identity: binding}
        yield identity
        pytest.fail("consumed another rotation position after the first offer")

    monkeypatch.setattr(driver.ready_index_build_policy, "candidates", candidates)
    driver.advance_scheduler_ready_index_builds([binding], 1)
    offer.assert_called_once()
    intent = offer.call_args.args[0]
    assert (intent.owner, intent.operation_kind) == (identity.request_owner, request.operation_kind)
    assert intent.work_key[:5] == (
        identity.executor_epoch,
        identity.shared_root,
        identity.machine_name,
        identity.runtime_root,
        str(identity.registry_revision),
    )
    assert not services.executor.method_calls


@pytest.mark.parametrize("kind", ["maintenance_flush_event", "maintenance_descriptor_advance"])
def test_deferred_start_rechecks_epoch_except_for_event_flush(kind):
    services, request, binding = request_context(kind)
    identity = services.request_identity(request)
    services.validated.add(identity)
    status, _ = services.turn_tracker.poll.return_value
    services.turn_tracker.poll.return_value = (status, ())
    services.runtime.working_set = Mock()
    offer = services.turn_tracker.admission.offer
    getattr(services.executor, f"prepare_{kind}").return_value = request
    driver = MaintenanceAndUpgradeDriver(services)
    if kind == "maintenance_flush_event":
        driver._next_local_event = lambda _: ("bucket", "file", "event", "digest")
        driver.advance_maintenance_event_flushes([binding], 1)
    else:
        driver.advance_maintenance_descriptor_work([binding], 1)
    services.observed_executor_epoch = "replacement"
    offer.call_args.args[1]()
    if kind == "maintenance_flush_event":
        services.executor.start.assert_called_once_with("id")
    else:
        services.executor.start.assert_not_called()
        assert set(services.service_ledger.backoffs) == {(identity, kind, "descriptor", "advance")}


@pytest.mark.parametrize("state", ["running", "absent", "outcome_unknown", "building", "active"])
@pytest.mark.parametrize("admitted", [frozenset(), frozenset({"peer"})])
def test_ready_build_can_settle_without_retry_permission(state, admitted):
    services, request, binding = request_context("scheduler_ready_index_build")
    identity = services.request_identity(request)
    services.validated.add(identity)
    driver = SchedulerDispatchDriver(services)
    driver.mark_ready_index_needed(identity)
    executor = services.executor
    offer = services.turn_tracker.admission.offer
    if state == "running":
        executor._load_process.side_effect = None
    result = SimpleNamespace(
        request=request,
        status="outcome_unknown" if state == "outcome_unknown" else "completed",
        evidence={"state": state},
    )
    executor.load_result.return_value = None if state == "absent" else result
    executor.consume.return_value = result
    completed = driver.advance_scheduler_ready_index_builds(
        [binding], 1, observed_only=True, admission_projects=admitted
    )
    executor.start.assert_not_called()
    executor.reset_ambiguous_scheduler_work.assert_not_called()
    executor.resolve_stale_scheduler_work.assert_not_called()
    offer.assert_not_called()
    assert not services.service_ledger.backoffs
    if state in {"building", "active"}:
        assert completed == {"p": {"state": state}}
        executor.consume.assert_called_once_with("id", request)
    else:
        assert not completed
        executor.consume.assert_not_called()
    assert (identity in driver.ready_index_build_policy.needed) == (state != "active")
    if state == "absent":
        driver.advance_scheduler_ready_index_builds(
            [binding], 1, observed_only=True, admission_projects=frozenset({"p"})
        )
        assert services.service_ledger.backoffs
        services.monotonic.return_value += 100
        driver.advance_scheduler_ready_index_builds(
            [binding], 1, observed_only=True, admission_projects=frozenset({"p"})
        )
        executor.start.assert_called_once_with("id")


def test_ready_build_missing_validation_does_not_prove_staleness():
    services, request, binding = request_context("scheduler_ready_index_build")
    driver = SchedulerDispatchDriver(services)
    driver.advance_scheduler_ready_index_builds([], 1)
    driver.advance_scheduler_ready_index_builds([binding], 1)
    driver.advance_scheduler_ready_index_builds([binding], 1, admission_projects=frozenset())
    assert not services.executor.method_calls
    driver.advance_scheduler_ready_index_builds([binding], 2, admission_projects=frozenset())
    services.executor.resolve_stale_scheduler_work.assert_called_once_with(request)


def test_blocked_build_does_not_delay_eligible_peer():
    services, request, binding = request_context("scheduler_ready_index_build")
    peer = SimpleNamespace(**{**vars(binding), "project_id": "peer", "shared_root": "/elsewhere"})
    driver = SchedulerDispatchDriver(services)
    for item in (binding, peer):
        identity = services.binding_identity(item, 1, "epoch")
        services.validated.add(identity)
        driver.mark_ready_index_needed(identity)
    offer = services.turn_tracker.admission.offer
    services.executor.load_result.return_value = None
    driver.advance_scheduler_ready_index_builds(
        [binding, peer], 1, observed_only=True, admission_projects=frozenset({"peer"})
    )
    offer.assert_called_once()
    assert offer.call_args.args[0].owner[1] == "peer"
    assert not services.service_ledger.backoffs
    services.executor.start.assert_not_called()
    services.executor.resolve_stale_scheduler_work.assert_not_called()


def test_standalone_scheduler_driver_is_quiescent_validates_inputs_locally():
    from qqtools.plugins.qexp.agent.bindings import ProjectBinding

    services, _request, _binding = request_context("scheduler_quiescence_probe")
    driver = SchedulerDispatchDriver(services)
    real_binding = ProjectBinding(
        project_id="p",
        shared_root="/project",
        machine_name="gpu",
        runtime_root="/rt",
        runtime_instance_id="runtime",
        registration_generation="gen",
    )
    with pytest.raises(ValueError, match="ProjectBinding"):
        driver.scheduler_is_quiescent(_binding, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="nonnegative integer"):
        driver.scheduler_is_quiescent(real_binding, -1)
    with pytest.raises(ValueError, match="nonnegative integer"):
        driver.scheduler_is_quiescent(real_binding, True)  # type: ignore[arg-type]
    assert driver.scheduler_is_quiescent(real_binding, 1) is False
    identity = services.binding_identity(real_binding, 1, "epoch")
    driver.scheduler_quiescence.is_quiescent = Mock(return_value=True)
    assert driver.scheduler_is_quiescent(real_binding, 1) is True
    driver.scheduler_quiescence.is_quiescent.assert_called_once_with(identity, services.runtime.working_set)
