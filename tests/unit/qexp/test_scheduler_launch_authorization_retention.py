"""Unit tests for authorized_reservations retention across transient cache expiry."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from qqtools.plugins.qexp.agent.bindings import ProjectBinding
from qqtools.plugins.qexp.agent.project_io.drivers.scheduler_dispatch import SchedulerDispatchDriver
from qqtools.plugins.qexp.agent.project_io.protocol import ValidationIdentity
from qqtools.plugins.qexp.runtime.resources.reservations import ReservationIdentity


def _make_driver(binding: ProjectBinding, *, validated: bool) -> SchedulerDispatchDriver:
    identity = ValidationIdentity(
        runtime_id="runtime-1",
        executor_epoch="epoch-1",
        project_id=binding.project_id,
        shared_root=str(binding.shared_root),
        machine_name=binding.machine_name,
        registration_generation=binding.registration_generation,
        runtime_root=str(binding.runtime_root),
        registry_revision=1,
    )
    services = SimpleNamespace(
        poll_admission=lambda: ({"envelope": "healthy", "executor_epoch": "epoch-1"}, ()),
        observed_executor_epoch="epoch-1",
        binding_identity=lambda _b, _rev, _epoch: identity,
        validated={identity} if validated else set(),
        started_requests=set(),
        request_identity=lambda _req: identity,
        service_retry_due=lambda _key: False,
        record_service_failure=lambda _key: None,
        clear_service_failure=lambda _key: None,
        start_request=lambda *_a, **_kw: None,
        executor=SimpleNamespace(),
        runtime=SimpleNamespace(root=Path("/tmp/nonexistent-qexp-runtime")),
        max_retained_intents=64,
        monotonic=lambda: 100.0,
        can_start=lambda _status: False,
    )
    return SchedulerDispatchDriver(services)


def _make_reservation(binding: ProjectBinding) -> ReservationIdentity:
    return ReservationIdentity(
        reservation_id="res-1",
        acquisition_id="acq-1",
        project_id=binding.project_id,
        task_id="task-1",
        attempt_id="task-1-attempt-1",
        fencing_token=1,
        gpu_ids=(0,),
        cpu_slots=None,
        shared_root=str(binding.shared_root),
        registration_generation=binding.registration_generation,
    )


def test_authorized_reservations_retained_while_active_on_disk_during_reconciliation_recheck() -> None:
    binding = ProjectBinding.from_canonical_paths("proj-1", Path("/shared/proj-1/.qexp"), "gpu-1")
    reservation = _make_reservation(binding)
    driver = _make_driver(binding, validated=True)
    driver.authorized_reservations.add(reservation)

    # Reconciliation recheck temporarily omits the reservation from `reservations`,
    # while `active_reservation_ids` proves it is still active on disk.
    driver.advance_scheduler_launch_authorizations(
        [binding],
        1,
        reservations=[],
        active_reservation_ids={"res-1"},
    )
    assert reservation in driver.authorized_reservations

    # Once the reservation leaves disk (`active_reservation_ids` is empty), it is pruned.
    driver.advance_scheduler_launch_authorizations(
        [binding],
        1,
        reservations=[],
        active_reservation_ids=set(),
    )
    assert reservation not in driver.authorized_reservations


def test_authorized_reservations_retained_when_binding_validation_temporarily_pending() -> None:
    binding = ProjectBinding.from_canonical_paths("proj-1", Path("/shared/proj-1/.qexp"), "gpu-1")
    reservation = _make_reservation(binding)
    driver = _make_driver(binding, validated=False)
    driver.authorized_reservations.add(reservation)

    # Even without active_reservation_ids, an unvalidated registered binding keeps its entry.
    driver.advance_scheduler_launch_authorizations([binding], 1, reservations=[])
    assert reservation in driver.authorized_reservations
