"""Exercise Idle Job status writes independently of policy and ownership."""

from __future__ import annotations

import json

import pytest

from qqtools.plugins.qexp.agent import idle_job_reporting as reporting
from qqtools.plugins.qexp.agent.idle_job_diagnostics import (
    DEMAND_DETAIL_MEMBER,
    INTERVAL_DETAIL_MEMBER,
    MAX_STATUS_BYTES,
)
from qqtools.plugins.qexp.agent.idle_job_interval import IdleInterval
from qqtools.plugins.qexp.agent.idle_job_observation import DemandObservation
from qqtools.plugins.qexp.agent.idle_job_status import _default_status, status_path

UNKNOWN = DemandObservation("unknown", "authority_unready")
STATUS = _default_status("runtime-a", state="waiting", reason="unknown_demand")
FIRST = "1970-01-01T00:01:40Z"
SECOND = "1970-01-01T00:01:45Z"


@pytest.fixture
def report(tmp_path):
    wall = [100.0]
    reporter = reporting.IdleJobReporter(tmp_path, lambda: 50.0, lambda: wall[0])
    return reporter, status_path(tmp_path), wall


def _stage(reporter, **changes):
    reporter.begin_turn(
        UNKNOWN,
        {"code": UNKNOWN.check, "project_count": 0, "projects": [], **changes},
        agent_instance_id="agent-a",
    )


def _read(path):
    return json.loads(path.read_bytes())


def test_exact_payload_and_permit_path(report):
    reporter, path, _ = report
    expected = {
        "version": 1,
        "state": "waiting",
        "reason": "preparing",
        "runtime_id": "runtime-a",
        "configured_gpu_ids": [-1],
        "resolved_gpu_ids": [3],
        "process": {"pid": 321, "extra": [1]},
        "started_at": FIRST,
        "last_exit_reason": "command_failed",
        "next_retry_at": 101.0,
        "log_path": "/machine/command.log",
        "config_revision": 2,
        "supervision_active": False,
        "failure_count": 1,
    }
    _stage(reporter)
    status = {**expected, "process": {"pid": 321, "extra": [1]}}
    permit_result = reporter.without_publication(status)
    assert permit_result == expected
    assert not path.exists()
    permit_result["process"]["extra"].append(3)
    assert reporter.publish(status, interval=IdleInterval()) == expected
    assert _read(path) == {"idle_job_status": expected}
    reporter.publish(STATUS, interval=IdleInterval())
    assert DEMAND_DETAIL_MEMBER not in _read(path)


def test_only_current_decisive_detail_is_published(report):
    reporter, path, wall = report
    _stage(reporter)
    reporter.publish(STATUS, interval=IdleInterval())
    assert _read(path)[DEMAND_DETAIL_MEMBER] == {
        "code": UNKNOWN.check,
        "project_count": 0,
        "projects": [],
        "agent_instance_id": "agent-a",
        "observed_at": FIRST,
        "since": FIRST,
    }
    _stage(reporter)
    wall[0] += 5
    reporter.publish(dict(STATUS, state="stopping"), interval=IdleInterval())
    detail = _read(path)[DEMAND_DETAIL_MEMBER]
    assert detail["observed_at"] == detail["since"] == FIRST

    _stage(reporter)
    reporter.observe_demand(DemandObservation("unknown", "bindings_unknown"), None)
    reporter.publish(STATUS, interval=IdleInterval())
    assert DEMAND_DETAIL_MEMBER not in _read(path)

    _stage(reporter)
    reporter.publish(dict(STATUS, state="blocked", reason="ownership_reconciliation_failed"), interval=IdleInterval())
    assert DEMAND_DETAIL_MEMBER not in _read(path)
    _stage(reporter)
    reporter.end_turn()
    reporter.publish(STATUS, interval=IdleInterval())
    assert DEMAND_DETAIL_MEMBER not in _read(path)
    _stage(reporter)
    reporter.publish(STATUS, interval=IdleInterval())
    assert _read(path)[DEMAND_DETAIL_MEMBER]["since"] == SECOND


def test_oversized_demand_detail_leaves_interval_and_base(report):
    reporter, path, wall = report
    projects = [
        {
            "project_id": f"project-{index}",
            "migration": None,
            "phase": None,
            "state": None,
            "last_progress_at": None,
            "detail_command": "字" * 8_000,
        }
        for index in range(3)
    ]
    _stage(reporter, project_count=3, projects=projects)
    interval = IdleInterval("key", 40.0)
    payload = reporter.publish(STATUS, interval=interval)
    assert path.stat().st_size <= MAX_STATUS_BYTES
    assert _read(path) == {
        "idle_job_status": payload,
        INTERVAL_DETAIL_MEMBER: {"idle_elapsed_seconds": 10.0, "last_reset": None, "last_stop": None},
    }
    wall[0] += 5
    _stage(reporter, project_count=3, projects=[{**project, "detail_command": None} for project in projects])
    reporter.publish(STATUS, interval=interval)
    assert _read(path)[DEMAND_DETAIL_MEMBER]["since"] == SECOND


@pytest.mark.parametrize("fail_base", [False, True])
def test_failed_enrichment_retries_base_and_breaks_continuity(report, monkeypatch, fail_base):
    reporter, path, wall = report
    _stage(reporter)
    expected = reporter.publish(STATUS, interval=IdleInterval())
    previous = path.read_bytes()
    attempts = []
    write = reporting.atomic_replace

    def fail(destination, envelope):
        attempts.append((destination, envelope))
        if len(attempts) == 1 or fail_base:
            raise OSError("injected status write failure")
        return write(destination, envelope)

    wall[0] += 2
    _stage(reporter)
    with monkeypatch.context() as patch:
        patch.setattr(reporting, "atomic_replace", fail)
        assert reporter.publish(STATUS, interval=IdleInterval()) == expected
    assert len(attempts) == 2
    assert attempts[0][0] == path
    assert attempts[0][1][DEMAND_DETAIL_MEMBER]["since"] == FIRST
    assert attempts[1] == (path, {"idle_job_status": expected})
    if fail_base:
        assert path.read_bytes() == previous
    else:
        assert _read(path) == {"idle_job_status": expected}

    wall[0] += 3
    _stage(reporter)
    reporter.publish(STATUS, interval=IdleInterval())
    assert _read(path)[DEMAND_DETAIL_MEMBER]["since"] == SECOND


def test_first_stop_and_reset_history_survive_later_turns(report):
    reporter, path, wall = report
    reporter.publish(STATUS, interval=IdleInterval("key", 10.0))
    reporter.history.record_reset(10.0, "busy", previous_key="key")
    reporter.history.record_stop("instance-a", "busy")
    wall[0] += 5
    reporter.history.record_stop("instance-a", "agent_stop")
    _stage(reporter)
    reporter.publish(STATUS, interval=IdleInterval())
    assert _read(path)[INTERVAL_DETAIL_MEMBER] == {
        "idle_elapsed_seconds": 0.0,
        "last_reset": {"check": "busy", "elapsed_seconds": 40.0, "reset_at": FIRST},
        "last_stop": {"check": "busy", "instance_id": "instance-a", "stopped_at": FIRST},
    }
    reporter.history.record_stop("instance-b", "agent_stop")
    reporter.publish(STATUS, interval=IdleInterval())
    assert _read(path)[INTERVAL_DETAIL_MEMBER]["last_stop"] == {
        "check": "agent_stop",
        "instance_id": "instance-b",
        "stopped_at": SECOND,
    }
