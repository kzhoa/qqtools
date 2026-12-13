from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from qqtools.plugins.qexp.agent import dispatch_loop
from qqtools.plugins.qexp.agent.bindings import ProjectBinding
from qqtools.plugins.qexp.agent.context import MachineRuntime


def test_machine_snapshot_intent_is_copied_and_newest_wins(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    binding = ProjectBinding(
        "project-a",
        tmp_path / "project-a" / ".qexp",
        "gpu-1",
        registration_generation="generation-1",
        runtime_instance_id="runtime-1",
        runtime_root=str(tmp_path / "machine" / "projects" / "project-a"),
    )
    reservations = [{"reservation_id": "reservation-1", "gpu_ids": [0]}]
    policy = {"mode": "auto", "visible_gpu_ids": [0]}

    runtime.publish_machine_snapshot_intent(
        bindings=[binding],
        registry_revision=1,
        instance_id="agent-1",
        pid=123,
        visible_gpu_ids=[0],
        reservations=reservations,
        heartbeat_interval_seconds=5.0,
        started_at="2026-09-28T00:00:00Z",
        gpu_policy=policy,
    )
    reservations[0]["gpu_ids"].append(9)
    policy["visible_gpu_ids"].append(9)
    runtime.publish_machine_snapshot_intent(
        bindings=[binding],
        registry_revision=2,
        instance_id="agent-2",
        pid=456,
        visible_gpu_ids=[1],
        reservations=[{"reservation_id": "reservation-2", "gpu_ids": [1]}],
        heartbeat_interval_seconds=10.0,
        started_at="2026-09-28T00:00:05Z",
        gpu_policy={"mode": "explicit", "visible_gpu_ids": [1]},
    )

    intent = runtime.machine_snapshot_intent()
    assert intent is not None
    assert intent.registry_revision == 2
    assert intent.instance_id == "agent-2"
    assert intent.visible_gpu_ids == (1,)
    assert intent.reservations == ({"reservation_id": "reservation-2", "gpu_ids": [1]},)
    assert intent.gpu_policy == {"mode": "explicit", "visible_gpu_ids": [1]}
    assert runtime.machine_snapshot_intent() is intent


def test_dispatch_snapshot_handoff_forwards_exact_intent_and_consumes_failures(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    binding = ProjectBinding(
        "project-a",
        tmp_path / "project-a" / ".qexp",
        "gpu-1",
        registration_generation="generation-1",
        runtime_instance_id="runtime-1",
        runtime_root=str(tmp_path / "machine" / "projects" / "project-a"),
    )
    runtime.publish_machine_snapshot_intent(
        bindings=[binding],
        registry_revision=7,
        instance_id="agent-1",
        pid=123,
        visible_gpu_ids=[0],
        reservations=[],
        heartbeat_interval_seconds=5.0,
        started_at="2026-09-28T00:00:00Z",
        gpu_policy={"mode": "auto"},
    )
    calls: list[tuple[object, ...]] = []

    def advance(bindings, revision, **parameters):
        calls.append((bindings, revision, parameters))
        raise OSError("injected controller failure")

    controller = SimpleNamespace(advance_machine_snapshot_publications=advance)
    assert runtime.machine_snapshot_intent(validated_project_ids=[]) is None
    dispatch_loop._advance_machine_snapshot_publications(runtime, controller, {binding.project_id})

    assert len(calls) == 1
    bindings, revision, parameters = calls[0]
    assert bindings == (binding,)
    assert revision == 7
    assert parameters == {
        "instance_id": "agent-1",
        "pid": 123,
        "visible_gpu_ids": (0,),
        "reservations": (),
        "heartbeat_interval_seconds": 5.0,
        "started_at": "2026-09-28T00:00:00Z",
        "gpu_policy": {"mode": "auto"},
    }
    assert runtime.machine_snapshot_intent() is not None

    controller.prune_machine_snapshot_observations = lambda bindings: None
    controller.is_binding_validated = lambda candidate, revision: candidate == binding and revision == 7
    for revision in (8, 7):
        dispatch_loop._advance_machine_snapshot_publications(
            runtime, controller, (), registry_snapshot=(revision, [binding])
        )
    assert len(calls) == 2
    assert calls[1] == ((binding,), 7, {**parameters, "observed_registry_revision": 7})


def test_recovery_keeps_dormant_snapshot_due_until_fresh_coverage(tmp_path, monkeypatch):
    runtime = MachineRuntime(tmp_path / "machine")
    binding = ProjectBinding("project-a", tmp_path / "project" / ".qexp", "gpu-1", registration_generation="gen")
    monkeypatch.setattr(runtime.registration, "load_registry_snapshot", lambda: (7, (binding,)))
    runtime.publish_registration_renewal_intent(
        bindings=(binding,), registry_revision=7, renewal_horizon_seconds=10, heartbeat_interval_seconds=5
    )

    def heartbeat():
        runtime.publish_machine_snapshot_intent(
            bindings=(),
            registry_revision=7,
            instance_id="agent",
            pid=1,
            visible_gpu_ids=[],
            reservations=[],
            heartbeat_interval_seconds=5,
            started_at="2026-09-28T00:00:00Z",
            gpu_policy={},
        )
        return runtime.machine_snapshot_intent().bindings

    now = datetime.now(timezone.utc)
    runtime.request_recovery_snapshots((now - timedelta(minutes=1)).isoformat())
    assert heartbeat() == (binding,)
    runtime.complete_recovery_snapshot(binding.project_id, "gen", (now - timedelta(seconds=30)).isoformat())
    assert heartbeat() == (binding,)
    runtime.complete_recovery_snapshot(binding.project_id, "old", now.isoformat())
    assert heartbeat() == (binding,)
    runtime.complete_recovery_snapshot(binding.project_id, "gen", now.isoformat())
    assert heartbeat() == ()


def test_registration_renewal_intent_is_latest_state_and_dispatch_forwards_it(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    first = ProjectBinding(
        "project-a",
        tmp_path / "project-a" / ".qexp",
        "gpu-1",
        registration_generation="generation-1",
        runtime_instance_id="runtime-1",
        runtime_root=str(tmp_path / "machine" / "projects" / "project-a"),
    )
    second = ProjectBinding(
        "project-b",
        tmp_path / "project-b" / ".qexp",
        "gpu-1",
        registration_generation="generation-2",
        runtime_instance_id="runtime-1",
        runtime_root=str(tmp_path / "machine" / "projects" / "project-b"),
    )
    source = [first]
    runtime.publish_registration_renewal_intent(
        bindings=source,
        registry_revision=1,
        renewal_horizon_seconds=10.0,
        heartbeat_interval_seconds=5.0,
    )
    source.append(second)
    runtime.publish_registration_renewal_intent(
        bindings=[second],
        registry_revision=2,
        renewal_horizon_seconds=20.0,
        heartbeat_interval_seconds=10.0,
    )
    calls = []

    def advance(bindings, revision, *, renewal_horizon_seconds):
        calls.append((bindings, revision, renewal_horizon_seconds))
        raise OSError("injected controller failure")

    intent = runtime.registration_renewal_intent()
    assert intent is not None
    assert intent.bindings == (second,)
    assert intent.registry_revision == 2
    assert intent.renewal_horizon_seconds == 20.0
    assert intent.heartbeat_interval_seconds == 10.0
    dispatch_loop._advance_registration_renewals(runtime, SimpleNamespace(advance_registration_renewals=advance))
    assert calls == [((second,), 2, 20.0)]
    assert runtime.registration_renewal_intent() is intent


def test_registration_renewal_batch_is_retained_until_every_binding_completes(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    bindings = tuple(
        ProjectBinding(
            f"project-{index}",
            tmp_path / f"project-{index}" / ".qexp",
            "gpu-1",
            registration_generation=f"generation-{index}",
            runtime_instance_id="runtime-1",
            runtime_root=str(tmp_path / "machine" / "projects" / f"project-{index}"),
        )
        for index in range(128)
    )
    next_batches = iter(((bindings[64:], 85.0), ((), 85.0)))
    runtime.working_set = SimpleNamespace(
        select_registration_renewals=lambda **_kwargs: next(next_batches),
    )
    runtime.publish_registration_renewal_intent(
        bindings=bindings[:64],
        registry_revision=7,
        renewal_horizon_seconds=85.0,
        heartbeat_interval_seconds=5.0,
    )
    completion_batches = iter(
        (
            {binding.project_id: {} for binding in bindings[:4]},
            {binding.project_id: {} for binding in bindings[4:64]},
            {binding.project_id: {} for binding in bindings[64:]},
        )
    )
    controller_inputs = []

    def advance(current, *_args, **_kwargs):
        controller_inputs.append(tuple(current))
        return next(completion_batches)

    controller = SimpleNamespace(advance_registration_renewals=advance)

    dispatch_loop._advance_registration_renewals(runtime, controller, 7)
    retained = runtime.registration_renewal_intent()
    assert retained is not None
    assert retained.bindings == bindings[4:64]

    dispatch_loop._advance_registration_renewals(runtime, controller, 7)
    retained = runtime.registration_renewal_intent()
    assert retained is not None
    assert retained.bindings == bindings[64:]

    dispatch_loop._advance_registration_renewals(runtime, controller, 7)
    assert runtime.registration_renewal_intent() is None
    assert controller_inputs == [bindings[:64], bindings[4:64], bindings[64:]]


def test_registration_renewal_batch_is_fenced_by_registry_revision(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    runtime.publish_registration_renewal_intent(
        bindings=[],
        registry_revision=7,
        renewal_horizon_seconds=10.0,
        heartbeat_interval_seconds=5.0,
    )
    controller = SimpleNamespace(
        advance_registration_renewals=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("stale batch must not reach the controller")
        )
    )

    dispatch_loop._advance_registration_renewals(runtime, controller, 8)

    assert runtime.registration_renewal_intent() is None


def test_hung_first_batch_member_does_not_block_the_next_registration_batch(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    bindings = tuple(
        ProjectBinding(
            f"project-{index}",
            tmp_path / f"project-{index}" / ".qexp",
            "gpu-1",
            registration_generation=f"generation-{index}",
            runtime_instance_id="runtime-1",
            runtime_root=str(tmp_path / "machine" / "projects" / f"project-{index}"),
        )
        for index in range(128)
    )
    next_batches = iter(((bindings[64:], 85.0), ((), 85.0)))
    runtime.working_set = SimpleNamespace(
        select_registration_renewals=lambda **_kwargs: next(next_batches),
    )
    runtime.publish_registration_renewal_intent(
        bindings=bindings[:64],
        registry_revision=7,
        renewal_horizon_seconds=85.0,
        heartbeat_interval_seconds=5.0,
    )

    class Executor:
        unresolved = ()

        def unresolved_requests(self):
            return self.unresolved

    executor = Executor()
    service_calls = []

    def advance(current, *_args, **_kwargs):
        service_calls.append(tuple(current))
        if len(service_calls) == 1:
            hung = bindings[0]
            executor.unresolved = (
                SimpleNamespace(
                    operation_kind="registration_renew",
                    registry_revision=7,
                    project_id=hung.project_id,
                    registration_generation=hung.registration_generation,
                    parameters={"renewal_horizon_seconds": 85.0},
                ),
            )
            return {binding.project_id: {} for binding in bindings[1:64]}
        return {binding.project_id: {} for binding in bindings[64:]}

    controller = SimpleNamespace(executor=executor, advance_registration_renewals=advance)

    dispatch_loop._advance_registration_renewals(runtime, controller, 7, bindings)
    next_intent = runtime.registration_renewal_intent()
    assert next_intent is not None
    assert next_intent.bindings == bindings[64:]

    dispatch_loop._advance_registration_renewals(runtime, controller, 7, bindings)
    assert runtime.registration_renewal_intent() is None
    dispatch_loop._advance_registration_renewals(runtime, controller, 7, bindings)
    assert service_calls == [bindings[:64], (*bindings[64:], bindings[0]), (bindings[0],)]


def test_other_request_for_binding_does_not_pin_registration_renewal_batch(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    bindings = tuple(
        ProjectBinding(
            f"project-{index}",
            tmp_path / f"project-{index}" / ".qexp",
            "gpu-1",
            registration_generation=f"generation-{index}",
            runtime_instance_id="runtime-1",
            runtime_root=str(tmp_path / "machine" / "projects" / f"project-{index}"),
        )
        for index in range(65)
    )
    runtime.working_set = SimpleNamespace(
        select_registration_renewals=lambda **_kwargs: (bindings[64:], 15.0),
    )
    runtime.publish_registration_renewal_intent(
        bindings=bindings[:64],
        registry_revision=7,
        renewal_horizon_seconds=15.0,
        heartbeat_interval_seconds=5.0,
    )
    occupied = bindings[0]
    claim = SimpleNamespace(
        operation_kind="scheduler_claim",
        registry_revision=7,
        project_id=occupied.project_id,
        registration_generation=occupied.registration_generation,
    )

    class Executor:
        def unresolved_requests(self):
            return (claim,)

    controller = SimpleNamespace(
        executor=Executor(),
        advance_registration_renewals=lambda *_args, **_kwargs: {binding.project_id: {} for binding in bindings[1:64]},
    )

    dispatch_loop._advance_registration_renewals(runtime, controller, 7, bindings)

    next_intent = runtime.registration_renewal_intent()
    assert next_intent is not None
    assert next_intent.bindings == bindings[64:]


def test_returned_renewal_error_does_not_pin_the_next_registration_batch(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    bindings = tuple(
        ProjectBinding(
            f"project-{index}",
            tmp_path / f"project-{index}" / ".qexp",
            "gpu-1",
            registration_generation=f"generation-{index}",
            runtime_instance_id="runtime-1",
            runtime_root=str(tmp_path / "machine" / "projects" / f"project-{index}"),
        )
        for index in range(128)
    )
    runtime.working_set = SimpleNamespace(
        select_registration_renewals=lambda **_kwargs: (bindings[64:], 85.0),
    )
    runtime.publish_registration_renewal_intent(
        bindings=bindings[:64],
        registry_revision=7,
        renewal_horizon_seconds=85.0,
        heartbeat_interval_seconds=5.0,
    )
    failed = bindings[0]
    failed_request = SimpleNamespace(
        operation_kind="registration_renew",
        registry_revision=7,
        project_id=failed.project_id,
        registration_generation=failed.registration_generation,
        parameters={"renewal_horizon_seconds": 85.0},
    )

    class Executor:
        unresolved = (failed_request,)

        def unresolved_requests(self):
            return self.unresolved

    executor = Executor()

    def advance(_current, *_args, **_kwargs):
        executor.unresolved = ()
        return {binding.project_id: {} for binding in bindings[1:64]}

    controller = SimpleNamespace(executor=executor, advance_registration_renewals=advance)

    dispatch_loop._advance_registration_renewals(runtime, controller, 7, bindings)

    next_intent = runtime.registration_renewal_intent()
    assert next_intent is not None
    assert next_intent.bindings == bindings[64:]


def test_unfinished_project_io_uses_a_short_controller_poll_interval(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    runtime.project_io_executor = SimpleNamespace(
        status_view=lambda: {"active_worker_count": 1, "overdue_worker_count": 0},
        has_ready_result=lambda: False,
    )

    assert runtime.pending_launch_wait_seconds(5.0) == 0.05

    runtime.project_io_executor = SimpleNamespace(
        status_view=lambda: {"active_worker_count": 1, "overdue_worker_count": 1},
        has_ready_result=lambda: False,
    )
    assert runtime.pending_launch_wait_seconds(5.0) == 5.0

    runtime.project_io_executor = SimpleNamespace(
        status_view=lambda: {"active_worker_count": 0, "overdue_worker_count": 0},
        has_ready_result=lambda: True,
    )
    assert runtime.pending_launch_wait_seconds(5.0) == 0.05


def test_renewal_prepare_backoff_retires_each_batch_until_deadline(tmp_path, monkeypatch):
    from collections import Counter

    from qqtools.plugins.qexp.agent.control_plane import _MachineControlPlane
    from qqtools.plugins.qexp.agent.control_plane_health import read_control_plane_health
    from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController

    runtime = MachineRuntime(tmp_path / "machine")
    bindings = tuple(
        ProjectBinding(
            f"project-{i}",
            tmp_path / str(i) / ".qexp",
            "gpu",
            registration_generation=f"generation-{i}",
            runtime_instance_id=runtime.instance_id,
            runtime_root=str(runtime.root),
        )
        for i in range(65)
    )
    runtime.working_set.reconcile(bindings, revision=1)
    monkeypatch.setattr(runtime, "load_registry_snapshot", lambda: (1, bindings))
    selected, horizon = runtime.working_set.select_registration_renewals()
    failed = selected[0]
    prepares = []

    def prepare(binding, *args, **kwargs):
        prepares.append(binding)
        raise OSError("test failure\n" + "x" * 500)

    executor = SimpleNamespace(
        runtime_id=runtime.instance_id,
        unresolved_requests=lambda: (),
        admission_snapshot=lambda **kwargs: (
            {
                "executor_epoch": "epoch",
                "envelope": "healthy",
                "capacity": 4,
                "overdue_worker_count": 0,
                "supported_hang_limit": 2,
            },
            (),
        ),
        prepare_registration_renew=prepare,
    )
    now = [100.0]
    controller = ProjectIOController(
        runtime, executor, monotonic=lambda: now[0], utc_clock=lambda: "2026-11-26T00:00:00Z"
    )
    for binding in bindings:
        if binding != failed:
            controller._registration_due[controller._binding_identity(binding, 1, "epoch")] = 1000.0
    runtime.publish_registration_renewal_intent(
        bindings=selected, registry_revision=1, renewal_horizon_seconds=horizon, heartbeat_interval_seconds=5.0
    )
    with controller.admission_turn():
        dispatch_loop._advance_registration_renewals(runtime, controller, 1, bindings)
        assert runtime.registration_renewal_intent().bindings == (failed,)
        assert prepares == []
    assert prepares == [failed]
    retry_at = next(iter(controller._service_backoff.values())).retry_at
    turns = Counter()
    for _ in range(131):
        batch = runtime.registration_renewal_intent().bindings
        turns.update(binding.project_id for binding in batch)
        dispatch_loop._advance_registration_renewals(runtime, controller, 1, bindings)
        assert len(runtime.registration_renewal_intent().bindings) == 64
        assert next(iter(controller._service_backoff.values())).retry_at == retry_at
        assert prepares == [failed]
    assert all(turns[binding.project_id] >= 2 for binding in bindings)
    item = controller.registration_renewal_health_view()["items"][0]
    assert (item["project_id"], item["registration_generation"]) == (failed.project_id, failed.registration_generation)
    assert item["blocking_reason"] == item["last_outcome"] == "request_prepare_failed"
    assert item["cause"] == "OSError"
    assert item["next_retry_at"] == "2026-11-26T00:00:05Z"
    runtime.project_io_controller = controller
    plane = _MachineControlPlane(
        runtime, instance_id="agent-instance", loop_interval=5, started_at="2026-11-26T00:00:00Z", available_gpus=[]
    )
    live = plane.monitor_health()
    persisted = read_control_plane_health(runtime.root, instance_id="agent-instance", thread_alive=None)
    for view in (live, persisted):
        assert view["project_registration_renewals"]["items"][0] == item
        assert "snapshot_batch_error" not in view
    now[0] = retry_at
    for _ in range(2):
        dispatch_loop._advance_registration_renewals(runtime, controller, 1, bindings)
    assert prepares == [failed, failed]


def test_empty_snapshot_intent_still_advances_to_prune_dormant_health(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    binding = ProjectBinding("project-a", tmp_path / "project" / ".qexp", "gpu-1", registration_generation="gen")
    runtime.publish_machine_snapshot_intent(
        bindings=(),
        registry_revision=7,
        instance_id="agent-1",
        pid=123,
        visible_gpu_ids=[0],
        reservations=[],
        heartbeat_interval_seconds=2.0,
        started_at="2026-12-12T00:00:00Z",
        gpu_policy={"mode": "auto"},
    )
    calls: list[tuple[tuple[ProjectBinding, ...], int]] = []
    controller = SimpleNamespace(
        prune_machine_snapshot_observations=lambda bindings: None,
        is_binding_validated=lambda candidate, revision: False,
        advance_machine_snapshot_publications=lambda bindings, revision, **kwargs: calls.append(
            (tuple(bindings), revision)
        ),
    )
    dispatch_loop._advance_machine_snapshot_publications(runtime, controller, (), registry_snapshot=(7, [binding]))
    assert calls == [((), 7)]


def test_dormant_snapshot_receipt_stays_valid_after_agent_start_but_rejects_prestart_stamp(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.agent.intake_evidence import _dormant_snapshot_floor, _observe_snapshot_receipt
    from qqtools.plugins.qexp.runtime.store import atomic_replace

    receipt_path = tmp_path / "proj" / "snapshot-observation.json"
    receipt_path.parent.mkdir(parents=True)
    started_at = "2026-12-12T10:00:00Z"
    now = datetime(2026, 12, 12, 10, 5, 0, tzinfo=timezone.utc)
    process = {"dormant_project_ids": ["project-a"], "started_at": started_at}
    dormant_floor = _dormant_snapshot_floor(process, "project-a", now=now)
    assert dormant_floor == datetime(2026, 12, 12, 10, 0, 0, tzinfo=timezone.utc)
    assert _dormant_snapshot_floor(process, "project-b", now=now) is None

    atomic_replace(
        receipt_path,
        {
            "snapshot_observation": {
                "runtime_id": "rt-1",
                "agent_instance_id": "inst-1",
                "registration_generation": "gen-1",
                "snapshot_at": "2026-12-12T10:00:02Z",
                "heartbeat_interval_seconds": 2.0,
            }
        },
    )
    assert _observe_snapshot_receipt(
        receipt_path,
        runtime_id="rt-1",
        instance_id="inst-1",
        generation="gen-1",
        now=now,
        dormant_floor=dormant_floor,
    ) == (None, None)
    reason, age = _observe_snapshot_receipt(
        receipt_path,
        runtime_id="rt-1",
        instance_id="inst-1",
        generation="gen-1",
        now=now,
        dormant_floor=None,
    )
    assert reason == "snapshot_observation_expired" and age == 298

    atomic_replace(
        receipt_path,
        {
            "snapshot_observation": {
                "runtime_id": "rt-1",
                "agent_instance_id": "inst-1",
                "registration_generation": "gen-1",
                "snapshot_at": "2020-01-01T00:00:00Z",
                "heartbeat_interval_seconds": 2.0,
            }
        },
    )
    reason_old, _ = _observe_snapshot_receipt(
        receipt_path,
        runtime_id="rt-1",
        instance_id="inst-1",
        generation="gen-1",
        now=now,
        dormant_floor=dormant_floor,
    )
    assert reason_old == "snapshot_observation_expired"


def test_working_set_reconcile_wakes_enabled_dormant_binding_on_registry_revision_advance(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.agent.setup import initialize_machine
    from qqtools.plugins.qexp.agent.working_set import BindingWorkingSet

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    enabled_binding = ProjectBinding("project-a", tmp_path / "a" / ".qexp", "gpu-1", registration_generation="gen-a")
    disabled_binding = ProjectBinding(
        "project-b", tmp_path / "b" / ".qexp", "gpu-1", registration_generation="gen-b", enabled=False
    )
    working_set = BindingWorkingSet(runtime, process_fence="proc-1")
    working_set.reconcile([enabled_binding, disabled_binding], revision=1)
    assert len(working_set._states) == 2
    for ident, state in working_set._states.items():
        state.state = "dormant"
        working_set._add_dormant_locked(ident)
    assert working_set.dormant_enabled_project_ids() == ["project-a"]
    assert working_set.resident_bindings() == []

    working_set.reconcile([enabled_binding, disabled_binding], revision=2)
    assert [b.project_id for b in working_set.resident_bindings()] == ["project-a"]
    assert working_set.dormant_enabled_project_ids() == []


def test_enabled_binding_stays_resident_until_snapshot_receipt_persists_and_survives_heartbeat_refresh(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from qqtools.plugins.qexp.agent import machine_snapshot_publication
    from qqtools.plugins.qexp.agent.control_plane import _MachineControlPlane
    from qqtools.plugins.qexp.agent.setup import initialize_machine
    from qqtools.plugins.qexp.agent.working_set import SERVICE_LANES, ActivationObservationIntent

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    bindings = [
        ProjectBinding(
            f"project-{name}",
            tmp_path / f"proj-{name}" / ".qexp",
            "gpu-1",
            registration_generation=f"gen-{name}",
            runtime_instance_id=runtime.instance_id,
            runtime_root=str(runtime.root),
        )
        for name in ("alpha", "beta", "old")
    ]
    monkeypatch.setattr(runtime, "load_registry_snapshot", lambda: (1, tuple(bindings)))
    working_set = runtime.working_set
    working_set.reconcile(bindings, revision=1)
    plane = _MachineControlPlane(
        runtime,
        instance_id="agent-1",
        loop_interval=1.0,
        started_at="2026-12-13T00:00:00Z",
        available_gpus=[0],
    )
    assert plane._publish_project_heartbeats() == "queued"
    initial_intent = runtime.machine_snapshot_intent()
    assert initial_intent is not None
    assert {b.project_id for b in initial_intent.bindings} == {"project-alpha", "project-beta", "project-old"}

    # Register all consumers, observe empty checkpoints, and acknowledge every lane.
    working_set.apply_activation_registrations(
        bindings,
        {b.project_id: {"outcome": "registered", "acknowledgement": None} for b in bindings},
    )
    obs_intents = [ActivationObservationIntent(b, None, 0, None) for b in bindings]
    working_set.apply_activation_observations(
        obs_intents,
        {b.project_id: {"outcome": "observed", "checkpoint": None, "replay": None} for b in bindings},
    )
    for binding in bindings:
        for lane in SERVICE_LANES:
            turn = working_set.begin_turn(binding, lane)
            assert not working_set.acknowledge(turn, quiescent=True)

    # Only beta and old persist a valid local snapshot receipt; alpha's write fails first.
    now_monotonic = [100.0]
    pub = machine_snapshot_publication.MachineSnapshotPublication(
        runtime,
        SimpleNamespace(
            record_snapshot_evidence=lambda *_args, **_kwargs: None,
        ),
        lambda: now_monotonic[0],
    )
    real_replace = machine_snapshot_publication.atomic_replace

    def fail_alpha_receipt(path: Path, value: object):
        if path.parent.name == "project-alpha" and path.name == "snapshot-observation.json":
            raise OSError("receipt write failed")
        return real_replace(path, value)

    monkeypatch.setattr(machine_snapshot_publication, "atomic_replace", fail_alpha_receipt)
    for binding in bindings:
        ident = SimpleNamespace(
            runtime_id=runtime.instance_id,
            project_id=binding.project_id,
            registration_generation=binding.registration_generation,
        )
        pub._record_snapshot_observation(ident, "agent-1", "2026-12-13T00:00:01Z", 1.0)

    # Final empty-checkpoint confirmation runs: beta & old enter dormant, alpha stays resident.
    working_set.apply_activation_observations(
        obs_intents,
        {b.project_id: {"outcome": "observed", "checkpoint": None, "replay": None} for b in bindings},
    )
    assert working_set.dormant_enabled_project_ids() == ["project-beta", "project-old"]
    assert [b.project_id for b in working_set.resident_bindings()] == ["project-alpha"]

    # Refreshing heartbeat intent must still retain alpha.
    plane._publish_project_heartbeats()
    refreshed_intent = runtime.machine_snapshot_intent()
    assert refreshed_intent is not None
    assert [b.project_id for b in refreshed_intent.bindings] == ["project-alpha"]

    # Once alpha's receipt write succeeds, alpha transitions cleanly to dormant.
    monkeypatch.setattr(machine_snapshot_publication, "atomic_replace", real_replace)
    alpha_ident = SimpleNamespace(
        runtime_id=runtime.instance_id,
        project_id="project-alpha",
        registration_generation="gen-alpha",
    )
    pub._record_snapshot_observation(alpha_ident, "agent-1", "2026-12-13T00:00:02Z", 1.0)
    due = working_set.select_activation_observations(limit=16)
    assert [item.binding.project_id for item in due] == ["project-alpha"]
    working_set.apply_activation_observations(
        due,
        {"project-alpha": {"outcome": "observed", "checkpoint": None, "replay": None}},
    )
    assert working_set.dormant_enabled_project_ids() == ["project-alpha", "project-beta", "project-old"]
    assert working_set.resident_bindings() == []

    # A new agent instance invalidates old snapshot receipts and wakes dormant bindings.
    working_set.begin_snapshot_instance("agent-2")
    assert {b.project_id for b in working_set.resident_bindings()} == {"project-alpha", "project-beta", "project-old"}
    assert working_set.dormant_enabled_project_ids() == []


def test_snapshot_required_bindings_excludes_disabled_and_dormant_progress_prunes_while_waiting_validation(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from qqtools.plugins.qexp.agent.machine_snapshot_publication import MachineSnapshotPublication
    from qqtools.plugins.qexp.agent.machine_snapshot_publication_health import SnapshotPublicationHealth
    from qqtools.plugins.qexp.agent.project_io.protocol import ValidationIdentity
    from qqtools.plugins.qexp.agent.setup import initialize_machine

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    alpha = ProjectBinding(
        "project-alpha",
        tmp_path / "alpha" / ".qexp",
        "gpu-1",
        registration_generation="gen-alpha",
        runtime_instance_id=runtime.instance_id,
        runtime_root=str(runtime.root),
    )
    beta = ProjectBinding(
        "project-beta",
        tmp_path / "beta" / ".qexp",
        "gpu-1",
        registration_generation="gen-beta",
        runtime_instance_id=runtime.instance_id,
        runtime_root=str(runtime.root),
    )
    disabled_old = replace(
        ProjectBinding(
            "project-old",
            tmp_path / "old" / ".qexp",
            "gpu-1",
            registration_generation="gen-old",
            runtime_instance_id=runtime.instance_id,
            runtime_root=str(runtime.root),
        ),
        enabled=False,
    )

    working_set = runtime.working_set
    working_set.begin_snapshot_instance("agent-1")
    working_set.reconcile([alpha, beta, disabled_old], revision=4)
    assert [b.project_id for b in working_set.snapshot_required_bindings()] == ["project-alpha", "project-beta"]

    now = [100.0]
    health = SnapshotPublicationHealth(
        monotonic=lambda: now[0],
        utc_clock=lambda: "2026-12-13T00:00:00Z",
        max_retry_seconds=60.0,
    )
    health.reset_instance("agent-1")
    pub = MachineSnapshotPublication(runtime, health, lambda: now[0])
    beta_identity = ValidationIdentity(
        runtime.instance_id,
        "epoch-1",
        beta.project_id,
        str(beta.shared_root),
        beta.machine_name,
        beta.registration_generation or "",
        str(beta.runtime_root),
        4,
    )
    assert health.report_request(beta_identity, "agent-1", 1.0, "req-beta", stage="consumed")
    assert health.report_request(beta_identity, "agent-1", 1.0, "req-beta", stage="published")
    assert len(health.view()["items"]) == 1

    # Alpha is in intent.bindings and unvalidated while beta is already dormant and omitted.
    runtime.publish_machine_snapshot_intent(
        bindings=(alpha,),
        registry_revision=4,
        instance_id="agent-1",
        pid=123,
        visible_gpu_ids=[0],
        reservations=[],
        heartbeat_interval_seconds=1.0,
        started_at="2026-12-13T00:00:00Z",
        gpu_policy={"mode": "auto"},
    )
    advance_calls: list[object] = []
    controller = SimpleNamespace(
        prune_machine_snapshot_observations=lambda _registered: None,
        prune_machine_snapshot_progress=pub.prune_machine_snapshot_progress,
        is_binding_validated=lambda _candidate, _rev: False,
        advance_machine_snapshot_publications=lambda *args, **kwargs: advance_calls.append((args, kwargs)),
    )
    dispatch_loop._advance_machine_snapshot_publications(
        runtime,
        controller,
        (),
        registry_snapshot=(4, [alpha, beta, disabled_old]),
    )
    assert advance_calls == []
    now[0] = 110.0
    assert health.view()["items"] == []


def test_resident_enabled_binding_invalidates_prior_lane_acks_on_registry_revision_advance(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.agent.setup import initialize_machine
    from qqtools.plugins.qexp.agent.working_set import SERVICE_LANES, ActivationObservationIntent

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    alpha = ProjectBinding(
        "project-alpha",
        tmp_path / "alpha" / ".qexp",
        "gpu-1",
        registration_generation="gen-alpha",
        runtime_instance_id=runtime.instance_id,
        runtime_root=str(runtime.root),
    )
    old = ProjectBinding(
        "project-old",
        tmp_path / "old" / ".qexp",
        "gpu-1",
        registration_generation="gen-old",
        runtime_instance_id=runtime.instance_id,
        runtime_root=str(runtime.root),
    )

    working_set = runtime.working_set
    working_set.reconcile([alpha, old], revision=3)
    working_set.apply_activation_registrations(
        [alpha, old],
        {"project-alpha": {"outcome": "registered", "acknowledgement": None}},
    )
    working_set.apply_activation_observations(
        [ActivationObservationIntent(alpha, None, 0, None)],
        {"project-alpha": {"outcome": "observed", "checkpoint": None, "replay": None}},
    )
    turns = [working_set.begin_turn(alpha, lane) for lane in SERVICE_LANES]
    for turn in turns:
        assert not working_set.acknowledge(turn, quiescent=True)

    # Registry revision advances while alpha is still resident; prior turns/acks must be invalidated.
    working_set.reconcile([alpha], revision=4)
    assert [b.project_id for b in working_set.resident_bindings()] == ["project-alpha"]
    working_set.apply_activation_observations(
        [ActivationObservationIntent(alpha, None, 0, None)],
        {"project-alpha": {"outcome": "observed", "checkpoint": None, "replay": None}},
    )
    assert working_set.dormant_enabled_project_ids() == []
    assert [b.project_id for b in working_set.resident_bindings()] == ["project-alpha"]
    # Prior-revision turn can no longer acknowledge after the revision advance.
    assert not working_set.acknowledge(turns[0], quiescent=True)
