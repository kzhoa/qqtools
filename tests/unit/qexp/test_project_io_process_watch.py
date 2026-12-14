from __future__ import annotations

import pytest

from qqtools.plugins.qexp.agent.project_io.supervision.process_watch import parse_exit_observation

_ATTEMPT_ID = "task-a-attempt-1"
_TASK_ID = "task-a"


@pytest.mark.parametrize("exit_code", [0, 1, -9, 255])
@pytest.mark.parametrize("task_id_value", [None, _TASK_ID, "__omit__"])
@pytest.mark.parametrize("protocol_version", [1, "__omit__"])
def test_parse_exit_observation_accepts_valid_envelopes(exit_code, task_id_value, protocol_version):
    observation: dict[str, object] = {
        "attempt_id": _ATTEMPT_ID,
        "observed_exit_code": exit_code,
    }
    if task_id_value != "__omit__":
        observation["task_id"] = task_id_value
    if protocol_version != "__omit__":
        observation["protocol_version"] = protocol_version

    assert parse_exit_observation({"exit_observation": observation}, _ATTEMPT_ID, _TASK_ID) == exit_code


@pytest.mark.parametrize(
    "envelope", [None, [], "invalid", 123, {}, {"exit_observation": None}, {"exit_observation": []}]
)
def test_parse_exit_observation_rejects_invalid_envelope_shape(envelope):
    assert parse_exit_observation(envelope, _ATTEMPT_ID, _TASK_ID) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"observed_exit_code": True},
        {"observed_exit_code": False},
        {"observed_exit_code": None},
        {"observed_exit_code": "0"},
        {"observed_exit_code": 0.0},
        {"observed_exit_code": []},
        {"protocol_version": 2},
        {"protocol_version": 0},
        {"protocol_version": "1"},
        {"protocol_version": None},
        {"protocol_version": True},
        {"protocol_version": 1.0},
        {"attempt_id": "task-a-attempt-2"},
        {"attempt_id": None},
        {"attempt_id": 1},
        {"task_id": "task-b"},
        {"task_id": 123},
        {"task_id": ["task-a"]},
        {"task_id": {"id": "task-a"}},
    ],
)
def test_parse_exit_observation_rejects_invalid_fields(changes):
    observation = {"attempt_id": _ATTEMPT_ID, "observed_exit_code": 0, **changes}
    assert parse_exit_observation({"exit_observation": observation}, _ATTEMPT_ID, _TASK_ID) is None


@pytest.mark.parametrize("missing_key", ["attempt_id", "observed_exit_code"])
def test_parse_exit_observation_rejects_missing_required_fields(missing_key):
    observation = {"attempt_id": _ATTEMPT_ID, "observed_exit_code": 0}
    del observation[missing_key]
    assert parse_exit_observation({"exit_observation": observation}, _ATTEMPT_ID, _TASK_ID) is None
