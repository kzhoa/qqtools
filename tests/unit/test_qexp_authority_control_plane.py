"""Deterministic control-plane scheduling tests; no daemon or training process."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.agent import control_plane, helpers
from qqtools.plugins.qexp.agent.deadlines import advance_deadline
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.waits = []
        self.stopped = False

    def monotonic(self):
        return self.now

    def wait(self, seconds):
        self.waits.append(seconds)
        self.now += seconds
        return self.stopped

    def is_set(self):
        return self.stopped

    def set(self):
        self.stopped = True


@pytest.fixture
def plane_factory(monkeypatch, tmp_path):
    def factory(project_ids=("a", "b", "c"), *, interval=0.25):
        calls = []
        created = []
        clock = FakeClock()
        bindings = [
            SimpleNamespace(
                project_id=name,
                enabled=True,
                registration_generation="generation-1",
                shared_root=tmp_path / name / ".qexp",
                machine_name="machine-1",
            )
            for name in project_ids
        ]

        class WorkingSet:
            def reconcile(self, registered, *, revision):
                assert revision >= 0
                assert list(registered) == bindings

            def resident_bindings(self):
                return list(bindings)

            def begin_turn(self, binding, lane):
                assert lane == "authority"
                return binding

            def acknowledge(self, turn, *, quiescent):
                assert turn in bindings
                assert isinstance(quiescent, bool)
                return True

            def select_registration_renewals(self, *, limit, heartbeat_interval_seconds):
                assert limit == 64
                assert heartbeat_interval_seconds == interval
                return tuple(bindings), heartbeat_interval_seconds * 2

        class FakeController(ProjectIOController):
            def __init__(self):
                pass

            def machine_snapshot_health_view(self, *, limit: int = 8):
                return {"total": 0, "omitted_count": 0, "items": []}

            def registration_renewal_health_view(self, *, limit: int = 8):
                return {"total": 0, "omitted_count": 0, "items": []}

        runtime = SimpleNamespace(
            root=tmp_path / "machine",
            instance_id="runtime-instance",
            working_set=WorkingSet(),
            project_io_controller=FakeController(),
            load_registry_snapshot=lambda: (1, tuple(bindings)),
            registration_status=lambda binding: {"state": "eligible"},
            binding_write_eligible=lambda binding, **kwargs: True,
            reactivate_binding=lambda binding: True,
            project_paths=lambda project_id: {"root": tmp_path / project_id},
        )
        runtime.machine_snapshot_intents = []
        runtime.publish_machine_snapshot_intent = lambda **intent: runtime.machine_snapshot_intents.append(intent)
        runtime.registration_renewal_intents = []
        runtime._registration_renewal_intent = None

        def publish_registration_renewal_intent(**intent):
            runtime.registration_renewal_intents.append(intent)
            runtime._registration_renewal_intent = SimpleNamespace(**intent)

        def complete_registration_renewal_intent(intent):
            if runtime._registration_renewal_intent is not intent:
                return False
            runtime._registration_renewal_intent = None
            return True

        runtime.publish_registration_renewal_intent = publish_registration_renewal_intent
        runtime.registration_renewal_intent = lambda: runtime._registration_renewal_intent
        runtime.complete_registration_renewal_intent = complete_registration_renewal_intent

        monkeypatch.setattr(control_plane, "time", SimpleNamespace(monotonic=clock.monotonic))
        plane = control_plane._MachineControlPlane(
            runtime,
            instance_id="test-instance",
            loop_interval=interval,
            started_at="2026-09-17T00:00:00+00:00",
            available_gpus=[],
        )
        runtime.authority_ready_generations = {name: "generation-1" for name in project_ids}
        monkeypatch.setattr(plane, "_supervised_bindings", lambda: bindings)
        return SimpleNamespace(
            plane=plane, bindings=bindings, runtime=runtime, calls=calls, created=created, clock=clock
        )

    return factory


@pytest.mark.parametrize(
    ("scheduled", "period", "finished", "expected", "skipped"),
    [
        (0.0, 1.0, 0.2, 1.0, 0),
        (0.0, 1.0, 1.0, 2.0, 1),
        (0.0, 0.25, 0.6, 0.75, 2),
        (1.0, 0.1, 1.05, 1.1, 0),
        (0.0, 1.0, 1_000_000.1, 1_000_001.0, 1_000_000),
    ],
)
def test_deadline_skips_missed_slots(scheduled, period, finished, expected, skipped):
    actual, count = advance_deadline(scheduled, period, finished)
    assert actual == pytest.approx(expected)
    assert count == skipped
    assert actual > finished


@pytest.mark.parametrize("interval", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_period_is_rejected(interval):
    with pytest.raises(ValueError, match="finite and positive"):
        advance_deadline(0.0, interval, 0.0)
    with pytest.raises(ValueError, match="finite and positive"):
        control_plane._MachineControlPlane(
            SimpleNamespace(), instance_id="test", loop_interval=interval, started_at="unused", available_gpus=[]
        )


@pytest.mark.parametrize("timestamp", [float("nan"), float("inf"), -float("inf")])
def test_invalid_monotonic_timestamp_is_rejected(timestamp):
    with pytest.raises(ValueError, match="timestamps"):
        advance_deadline(timestamp, 1.0, 0.0)
    with pytest.raises(ValueError, match="timestamps"):
        advance_deadline(0.0, 1.0, timestamp)


@pytest.mark.parametrize(
    ("work", "starts", "waits"),
    [(0.1, [0, 0.25, 0.5], [0.15, 0.15]), (0.6, [0, 0.75, 1.5], [0.15, 0.15])],
)
def test_authority_deadlines_are_anchored_and_overruns_are_paced(plane_factory, monkeypatch, work, starts, waits):
    case = plane_factory(project_ids=())
    observed_starts = []
    case.plane._stop_event = case.clock

    def cycle():
        observed_starts.append(case.clock.now)
        case.clock.now += work
        if len(observed_starts) == 3:
            case.clock.set()
        return 0.25

    monkeypatch.setattr(case.plane, "_run_authority_cycle", cycle)
    case.plane._run_authority_loop()
    assert observed_starts == pytest.approx(starts)
    assert case.clock.waits == pytest.approx(waits)
    timing = case.plane._authority_snapshot["schedule"]
    assert timing["cycle_seconds"] == pytest.approx(work)
    assert timing["observed_wait_seconds"] == pytest.approx(waits[-1])
    assert timing["skipped_intervals_total"] == (6 if work == 0.6 else 0)


def test_interval_change_takes_effect_on_next_deadline(plane_factory, monkeypatch):
    case = plane_factory(project_ids=())
    case.plane._stop_event = case.clock
    periods = iter([1.0, 0.1, 0.1])
    starts = []

    def cycle():
        starts.append(case.clock.now)
        case.clock.now += 0.01
        if len(starts) == 3:
            case.clock.set()
        return next(periods)

    monkeypatch.setattr(case.plane, "_run_authority_cycle", cycle)
    case.plane._run_authority_loop()
    assert starts == pytest.approx([0.0, 1.0, 1.1])


def test_stop_during_wait_does_not_start_a_cycle(plane_factory, monkeypatch):
    case = plane_factory(project_ids=())
    case.plane._stop_event = case.clock
    calls = []
    monkeypatch.setattr(case.clock, "wait", lambda seconds: True)
    case.plane._run_deadline_loop(lambda: calls.append("ran"), initial_delay=1.0)
    assert calls == []


def test_heartbeat_uses_same_overrun_arithmetic(plane_factory):
    case = plane_factory(project_ids=())
    case.plane._stop_event = case.clock
    starts = []

    def operation():
        starts.append(case.clock.now)
        case.clock.now += 0.6
        if len(starts) == 3:
            case.clock.set()

    case.plane._run_deadline_loop(operation)
    assert starts == pytest.approx([0.0, 0.75, 1.5])
    assert case.clock.waits == pytest.approx([0.15, 0.15])


def test_run_authority_cycle_requires_project_io_controller(plane_factory):
    case = plane_factory()
    case.runtime.project_io_controller = None
    with pytest.raises(RuntimeError, match="ProjectIOController"):
        case.plane._run_authority_cycle()


def test_each_project_leads_once_without_legacy_supervisors(plane_factory):
    case = plane_factory()
    assert not hasattr(case.plane, "_supervisors")
    orders = []
    for _ in range(3):
        case.plane._run_authority_cycle()
        orders.append([item["project_id"] for item in case.plane._authority_snapshot["projects"]])
    assert orders == [["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"]]
    assert all(
        item["observation_status"] == "dispatch_owner" and item["ready"] is True
        for item in case.plane._authority_snapshot["projects"]
    )


def test_rotation_survives_removal_empty_registry_and_new_binding(plane_factory):
    case = plane_factory()
    case.plane._run_authority_cycle()
    case.bindings[:] = [case.bindings[0], case.bindings[2]]
    case.plane._run_authority_cycle()
    assert [item["project_id"] for item in case.plane._authority_snapshot["projects"]] == ["a", "c"]
    added = copy.copy(case.bindings[0])
    added.project_id = "new"
    case.bindings.clear()
    case.plane._run_authority_cycle()
    assert case.plane._next_authority_project is None
    case.bindings.append(added)
    case.plane._run_authority_cycle()
    assert [item["project_id"] for item in case.plane._authority_snapshot["projects"]] == ["new"]


def test_unavailable_registry_is_unknown_not_an_empty_success(plane_factory, monkeypatch):
    case = plane_factory()
    case.plane._run_authority_cycle()
    assert case.runtime.authority_ready_generations

    def unavailable():
        raise OSError("registry unavailable")

    monkeypatch.setattr(case.plane, "_supervised_bindings", unavailable)
    case.plane._run_authority_cycle()
    sample = case.plane._authority_snapshot
    assert sample["observation_status"] == "registry_unavailable"
    assert sample["project_count"] is None
    assert not case.runtime.authority_ready_generations


def test_completed_snapshots_are_not_mutated_by_later_cycles(plane_factory):
    case = plane_factory()
    case.plane._run_authority_cycle()
    previous = case.plane._authority_snapshot
    saved = copy.deepcopy(previous)
    case.plane._run_authority_cycle()
    assert previous == saved
    assert case.plane._authority_snapshot is not previous
    assert previous["diagnostic_only"] is True
    assert previous["instance_id"] == "test-instance"


def test_diagnostic_writes_are_local_throttled_and_best_effort(plane_factory, monkeypatch):
    case = plane_factory(project_ids=())
    writes = []

    def write(path, value):
        writes.append((path, copy.deepcopy(value)))
        if len(writes) > 1:
            raise OSError("injected local storage error")

    monkeypatch.setattr(control_plane, "atomic_replace", write)
    case.plane._publish_authority_diagnostics()
    assert writes == []
    case.plane._run_authority_cycle()
    case.plane._publish_authority_diagnostics()
    case.clock.now = 0.9
    case.plane._publish_authority_diagnostics()
    assert len(writes) == 1
    case.clock.now = 1.0
    case.plane._publish_authority_diagnostics()
    case.plane._publish_authority_diagnostics()
    assert len(writes) == 2
    assert writes[0][0] == case.runtime.root / "authority_control_plane.json"
    assert writes[0][1]["authority_control_plane"]["diagnostic_only"] is True


def test_diagnostics_publish_even_when_shared_heartbeat_registry_is_unreadable(plane_factory, monkeypatch):
    case = plane_factory(project_ids=())
    writes = []
    case.plane._run_authority_cycle()
    monkeypatch.setattr(control_plane, "atomic_replace", lambda path, value: writes.append(path))

    def unavailable():
        raise OSError("unreadable registry")

    monkeypatch.setattr(case.plane, "_supervised_bindings", unavailable)
    case.plane._publish_heartbeat()
    assert writes == [case.runtime.root / "authority_control_plane.json"]


@pytest.mark.parametrize("heartbeat_fails", [False, True])
def test_heartbeat_publication_precedes_optional_diagnostics(plane_factory, monkeypatch, heartbeat_fails):
    case = plane_factory(project_ids=())
    order = []

    def publish():
        order.append("heartbeat")
        if heartbeat_fails:
            raise OSError("injected heartbeat failure")

    monkeypatch.setattr(case.plane, "_publish_project_heartbeats", publish)
    monkeypatch.setattr(case.plane, "_publish_authority_diagnostics", lambda: order.append("diagnostics"))
    if heartbeat_fails:
        with pytest.raises(OSError, match="injected heartbeat failure"):
            case.plane._publish_heartbeat()
    else:
        case.plane._publish_heartbeat()
    assert order == ["heartbeat", "diagnostics"]


def test_registry_discovery_never_reads_shared_status(plane_factory):
    case = plane_factory()
    case.runtime.load_registry_snapshot = lambda: (1, tuple(case.bindings))

    def shared_read(_binding):
        raise AssertionError("registry discovery performed project I/O")

    case.runtime.registration_status = shared_read
    assert control_plane._MachineControlPlane._supervised_bindings(case.plane) == case.bindings


def test_heartbeat_queues_snapshot_without_resident_project_io(plane_factory, monkeypatch):
    case = plane_factory(("a", "b"))
    case.plane._run_authority_cycle()
    case.plane._registry_revision = 1
    authority_sample = copy.deepcopy(case.plane._authority_snapshot)
    writes = []
    monkeypatch.setattr(control_plane, "atomic_replace", lambda path, value: writes.append(copy.deepcopy(value)))
    monkeypatch.setattr(control_plane, "_read_pid", lambda _runtime: 123)
    monkeypatch.setattr(control_plane, "reservation_snapshot", lambda _root: SimpleNamespace(reservations=[]))
    policy = SimpleNamespace(visible_gpu_ids=(0, 1), to_dict=lambda: {"mode": "auto"})
    monkeypatch.setattr(case.plane, "_gpu_policy_view", lambda _reserved: policy)
    case.runtime.binding_write_eligible = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("resident eligibility must be isolated")
    )
    monkeypatch.setattr(
        helpers,
        "_binding_config",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("resident config must be isolated")),
    )
    case.plane._publish_heartbeat()
    heartbeat = writes[0]["authority_control_plane"]["heartbeat"]
    assert heartbeat["sequence"] == 1
    assert heartbeat["observation_status"] == "queued"
    assert len(case.runtime.machine_snapshot_intents) == 1
    assert len(case.runtime.registration_renewal_intents) == 1
    renewal = case.runtime.registration_renewal_intents[0]
    assert renewal == {
        "bindings": tuple(case.bindings),
        "registry_revision": 1,
        "renewal_horizon_seconds": 0.5,
        "heartbeat_interval_seconds": 0.25,
    }
    intent = case.runtime.machine_snapshot_intents[0]
    assert intent["bindings"] == case.bindings
    assert intent["registry_revision"] == 1
    assert intent["instance_id"] == "test-instance"
    assert intent["pid"] == 123
    assert intent["visible_gpu_ids"] == (0, 1)
    assert intent["reservations"] == []
    assert intent["heartbeat_interval_seconds"] == 1.0
    assert intent["gpu_policy"] == {"mode": "auto"}
    assert case.plane._authority_snapshot == authority_sample

    def unavailable():
        raise OSError("registry unavailable")

    monkeypatch.setattr(case.plane, "_supervised_bindings", unavailable)
    case.clock.now = 1.0
    case.plane._publish_heartbeat()
    failed = writes[1]["authority_control_plane"]["heartbeat"]
    assert failed["sequence"] == 2
    assert failed["observation_status"] == "registry_unavailable"
    assert failed["operations"]["counters"] == {}
    assert len(case.runtime.machine_snapshot_intents) == 1
    assert len(case.runtime.registration_renewal_intents) == 1


def test_heartbeat_does_not_advance_dormant_renewal_batch_until_completion(plane_factory, monkeypatch):
    case = plane_factory(("a", "b"))
    case.plane._run_authority_cycle()
    case.plane._registry_revision = 1
    monkeypatch.setattr(control_plane, "reservation_snapshot", lambda _root: SimpleNamespace(reservations=[]))
    monkeypatch.setattr(control_plane, "_read_pid", lambda _runtime: 123)
    policy = SimpleNamespace(visible_gpu_ids=(), to_dict=lambda: {"mode": "auto"})
    monkeypatch.setattr(case.plane, "_gpu_policy_view", lambda _reserved: policy)

    case.plane._publish_heartbeat()
    retained = case.runtime.registration_renewal_intent()
    case.plane._publish_heartbeat()

    assert retained is case.runtime.registration_renewal_intent()
    assert len(case.runtime.registration_renewal_intents) == 1

    assert case.runtime.complete_registration_renewal_intent(retained)
    case.plane._publish_heartbeat()
    assert len(case.runtime.registration_renewal_intents) == 2
