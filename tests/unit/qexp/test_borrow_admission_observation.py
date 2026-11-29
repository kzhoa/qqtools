import pytest

from tests.helpers.qexp.borrow_admission import admission_outcome, verified_borrow


@pytest.mark.parametrize(
    ("verified", "elapsed", "expected"),
    [
        (True, 30.0, "within"),
        (True, 30.001, "late"),
        (False, 30.001, "unverified"),
    ],
)
def test_observation_distinguishes_verified_late_and_missing(verified, elapsed, expected):
    assert admission_outcome(verified, elapsed) == expected


def test_borrow_observation_requires_the_claims_matching_active_reservation():
    role = {"worker_scheduling_role": "borrow", "admitted_as_borrow": True}
    claim = {**role, "reservation_id": "owned"}
    reservation = {"task_id": "task", "project_id": "project", "reservation_id": "owned", "admission": role}
    key = {"task_id": "task", "project_id": "project"}
    assert verified_borrow(claim, [reservation], **key)
    for invalid in (
        [],
        [reservation, reservation],
        [{**reservation, "task_id": "other"}],
        [{**reservation, "project_id": "other"}],
        [{**reservation, "reservation_id": "stale"}],
        [{**reservation, "admission": {**role, "admitted_as_borrow": False}}],
    ):
        assert not verified_borrow(claim, invalid, **key)
