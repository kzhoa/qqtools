import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from qqtools.plugins.qexp.agent import dispatch_loop
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.project_io.drivers.scheduler_dispatch import SchedulerDispatchDriver
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.runtime.locks import exclusive
from qqtools.plugins.qexp.runtime.paths import local_paths
from qqtools.plugins.qexp.runtime.resources import cpu_lane, reservations
from qqtools.plugins.qexp.runtime.store import atomic_replace, iter_json, read_json


def seed(root, directory, name, **fields):
    path = local_paths(root)[directory] / f"{name}.json"
    atomic_replace(path, {"reservation": {"reservation_id": name, **fields}})
    return path


@pytest.mark.parametrize("operation", ["snapshot", "reconcile", "reserve_cpu", "reserve_gpu", "capacity", "primary"])
def test_each_required_directory_and_record_is_read_once(tmp_path, monkeypatch, operation):
    cpu_lane.set_cpu_lane_capacity(tmp_path, capacity=3)
    paths = local_paths(tmp_path)
    controller = SimpleNamespace(runtime=SimpleNamespace(root=tmp_path))
    cpu = ["cpu_active", "cpu_provisional"]
    gpu = ["active", "provisional"]
    files = {}
    for directories in (cpu, gpu):
        for i, key in enumerate(directories):
            slots = {"cpu_slots": 1} if directories == cpu else {"gpu_ids": [i]}
            files[key] = seed(tmp_path, key, key, state=("active", "provisional")[i], **slots)
    scans, reads = Counter(), Counter()

    def scan(directory):
        scans[directory] += 1
        return iter_json(directory)

    def read(path):
        reads[path] += 1
        return read_json(path)

    for module in (cpu_lane, reservations):
        monkeypatch.setattr(module, "iter_json", scan)
        monkeypatch.setattr(module, "read_json", read)
    if operation == "reserve_cpu":
        required = cpu
        cpu_lane.reserve_cpu(tmp_path, "last", 1)
    elif operation == "capacity":
        required = cpu
        cpu_lane.set_cpu_lane_capacity(tmp_path, capacity=2)
    elif operation == "reserve_gpu":
        required = gpu
        reservations.reserve(tmp_path, "last", [2])
    elif operation == "primary":
        required = cpu + gpu
        driver = SimpleNamespace(_services=controller)
        digest, usage = SchedulerDispatchDriver.primary_capacity_snapshot(driver)
        records = [read_json(files[key])["reservation"] for key in sorted(files)]
        encoded = json.dumps({"cpu_capacity": 3, "reservations": records}, sort_keys=True, separators=(",", ":"))
        assert (digest, usage) == (hashlib.sha256(encoded.encode()).hexdigest(), {})
    else:
        required = cpu + gpu
        collect = reservations.reconcile_snapshot if operation == "reconcile" else reservations.reservation_snapshot
        snapshot = collect(tmp_path)
        assert snapshot.reserved_gpu_ids == {0, 1}
        assert {item["reservation_id"] for item in snapshot.reservations} == set(files)
    assert scans == Counter(paths[key] for key in required)
    assert {path: reads[path] for path in files.values()} == {files[key]: int(key in required) for key in files}
    assert reads[paths["cpu_policy"]] == int("cpu_active" in required)


PAST = "2000-01-01T00:00:00Z"


@pytest.mark.parametrize(
    ("entry", "cpu_cleanup", "gpu_cleanup"),
    [("default", True, False), ("read_only", False, False), ("reconcile", True, True)],
)
def test_snapshot_cleanup_effects(tmp_path, entry, cpu_cleanup, gpu_cleanup):
    sources = [
        seed(tmp_path, key, "offer", state="provisional", expires_at=PAST) for key in ("cpu_provisional", "provisional")
    ]
    if entry == "reconcile":
        snapshot = reservations.reconcile_snapshot(tmp_path)
    elif entry == "read_only":
        snapshot = reservations.reservation_snapshot(tmp_path, reconcile_expired=False)
    else:
        snapshot = reservations.reservation_snapshot(tmp_path)
    assert snapshot.reservations == ()
    for source, cleanup in zip(sources, (cpu_cleanup, gpu_cleanup)):
        archive = source.parent.parent / "released" / source.name
        assert source.exists() == (not cleanup)
        assert archive.exists() == cleanup
        if cleanup:
            assert read_json(archive)["reservation"]["release_reason"] == "provisional_expired"


@pytest.mark.parametrize("operation", ["reconcile_cpu", "reconcile_gpu", "reserve_gpu"])
def test_expiry_between_cleanup_and_projection(tmp_path, monkeypatch, operation):
    cpu = operation == "reconcile_cpu"
    module = cpu_lane if cpu else reservations
    times = iter([1999, 2001, 2001])

    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return datetime(next(times), 1, 1, tzinfo=timezone.utc)

    monkeypatch.setattr(module, "datetime", Clock)
    source = seed(
        tmp_path,
        "cpu_provisional" if cpu else "provisional",
        "offer",
        state="provisional",
        expires_at=PAST,
        **({"cpu_slots": 1} if cpu else {"gpu_ids": [0]}),
    )
    if operation == "reserve_gpu":
        assert reservations.reserve(tmp_path, "next", [0])["reservation"]["gpu_ids"] == [0]
    else:
        assert reservations.reconcile_snapshot(tmp_path).reservations == ()
    assert source.exists()
    assert not (source.parent.parent / "released" / source.name).exists()


@pytest.mark.parametrize("cpu", [False, True])
@pytest.mark.parametrize("failure", ["archive", "unlink"])
def test_interrupted_expiry_can_be_retried(tmp_path, monkeypatch, cpu, failure):
    source = seed(tmp_path, "cpu_provisional" if cpu else "provisional", "offer", state="provisional", expires_at=PAST)
    archive = source.parent.parent / "released" / source.name

    def fail(*args, **kwargs):
        raise OSError("injected failure")

    with monkeypatch.context() as patch:
        if failure == "archive":
            patch.setattr(cpu_lane if cpu else reservations, "atomic_replace", fail)
        else:
            patch.setattr(Path, "unlink", fail)
        with pytest.raises(OSError, match="injected failure"):
            reservations.reconcile_snapshot(tmp_path)
    assert source.exists()
    assert archive.exists() == (failure == "unlink")
    assert reservations.reconcile_snapshot(tmp_path).reservations == ()
    assert not source.exists()
    assert read_json(archive)["reservation"]["state"] == "released"


@pytest.mark.parametrize("lock", ["cpu-lane.lock", "gpu-reservations.lock"])
def test_nonblocking_observation_reports_contention(tmp_path, lock):
    with exclusive(local_paths(tmp_path)["locks"] / lock):
        with pytest.raises(BlockingIOError):
            reservations.reservation_snapshot(tmp_path, blocking=False, reconcile_expired=False)


def test_controller_digest_uses_filtered_records_and_rechecks_policy(tmp_path):
    cpu_lane.set_cpu_lane_capacity(tmp_path, capacity=1)
    controller = SimpleNamespace(runtime=SimpleNamespace(root=tmp_path))
    driver = SimpleNamespace(_services=controller)
    observe = lambda: SchedulerDispatchDriver.primary_capacity_snapshot(driver)
    before = observe()
    seed(tmp_path, "cpu_active", "uncertain", cpu_slots=1)
    assert observe() == before
    assert cpu_lane.cpu_reservation_snapshot(tmp_path)[1][0]["cpu_slots"] == 1
    with pytest.raises(ValueError, match="uncertain"):
        reservations.reservation_snapshot(tmp_path, reconcile_expired=False)
    with pytest.raises(ValueError, match="insufficient"):
        cpu_lane.reserve_cpu(tmp_path, "next", 1)
    cpu_lane.set_cpu_lane_capacity(tmp_path, capacity=2)
    assert observe() != before


@pytest.mark.parametrize(
    ("action", "slots", "expected"),
    [
        ("existing", 1, False),
        ("existing", None, False),
        ("existing", True, False),
        ("existing", -1, False),
        ("existing", 0.5, False),
        ("release", 1, True),
        ("acquire", None, False),
        ("gpu_failure", None, False),
        ("early_failure", None, False),
        ("late_failure", None, False),
    ],
)
def test_cpu_probe_uses_complete_fresh_capacity(tmp_path, monkeypatch, action, slots, expected):
    cpu_lane.set_cpu_lane_capacity(tmp_path, capacity=1)
    if action == "existing":
        seed(tmp_path, "cpu_active", "incomplete", **({} if slots is None else {"cpu_slots": slots}))
    expired = seed(tmp_path, "cpu_provisional", "expired", state="provisional", expires_at=PAST)
    runtime = dispatch_loop.MachineRuntime(tmp_path)
    coordinator = MagicMock(spec=dispatch_loop.AttemptSupervisionCoordinator)
    runtime.attempt_supervision_coordinator = coordinator
    controller = MagicMock(spec=ProjectIOController)
    controller.executor = MagicMock(spec=ProjectIOExecutor)
    controller.executor.unresolved_requests.return_value = ()
    controller.scheduler_is_quiescent.return_value = False
    binding = SimpleNamespace(project_id="project", registration_generation="generation", enabled=True)
    events = []
    current = None
    original = cpu_lane.cpu_reservation_snapshot

    def early(root, **kwargs):
        nonlocal current
        events.append("early")
        if action == "early_failure":
            raise OSError("early collection failed")
        if action == "release":
            current = cpu_lane.reserve_cpu(root, "other", 1)["reservation"]["reservation_id"]
        if action == "acquire" and current:
            cpu_lane.release_cpu(root, current)
        return original(root, **kwargs)

    def observe(*args, **kwargs):
        nonlocal current
        events.append("gpu")
        assert not expired.exists()
        assert (local_paths(tmp_path)["cpu_released"] / expired.name).is_file()
        for lock in ("gpu-reservations.lock", "cpu-lane.lock"):
            with exclusive(local_paths(tmp_path)["locks"] / lock, blocking=False) as acquired:
                assert acquired
        if action == "gpu_failure":
            raise OSError("GPU observation failed")
        if action == "release":
            assert cpu_lane.release_cpu(tmp_path, current)
        if action == "acquire":
            current = cpu_lane.reserve_cpu(tmp_path, "other", 1)["reservation"]["reservation_id"]
        return None, SimpleNamespace(visible_gpu_ids=[], visible_status="available", revision=1)

    def late(root):
        events.append("late")
        if action == "late_failure":
            raise OSError("late collection failed")
        return original(root)

    class ReachedCpuProbe(Exception):
        pass

    def observations(bindings, revision, *, lane, admission_role, **_kwargs):
        if lane == "cpu" and admission_role == "primary":
            assert bindings == ([binding] if expected else [])
            raise ReachedCpuProbe
        return {}

    monkeypatch.setattr(cpu_lane, "cpu_reservation_snapshot", early)
    monkeypatch.setattr(dispatch_loop, "cpu_reservation_snapshot", late)
    monkeypatch.setattr(dispatch_loop, "_observe_gpu_policy", observe)
    controller.advance_scheduler_observations.side_effect = observations
    with pytest.raises(ReachedCpuProbe):
        dispatch_loop._dispatch_isolated_machine_cycle(
            runtime,
            controller=controller,
            bindings=[binding],
            registered_bindings=[binding],
            validated_configs={"project": object()},
            registry_revision=1,
            launch_batch=None,
            available_gpus=[],
            instance_id="instance",
            omitted_dormant_enabled=False,
        )
    order = (
        ["early"]
        if action == "early_failure"
        else ["early", "gpu"]
        if action == "gpu_failure"
        else ["early", "gpu", "late"]
    )
    assert events == order * 3
