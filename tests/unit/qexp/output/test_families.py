from __future__ import annotations

import json
from pathlib import Path

import pytest

from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render


def _gpu_policy_view() -> dict[str, object]:
    return {
        "mode": "auto",
        "source": "discovery",
        "revision": 0,
        "configured_gpu_ids": None,
        "discovered_gpu_ids": [0],
        "visible_gpu_ids": [0],
        "undiscovered_configured_gpu_ids": [],
        "reserved_gpu_ids": [],
        "unreserved_gpu_ids": [0],
        "draining_gpu_ids": [],
        "discovery_status": "available",
        "visible_status": "available",
        "warnings": [],
        "agent_running": False,
    }


def _project_io_isolation(**overrides: object) -> dict[str, object]:
    isolation: dict[str, object] = {
        "protocol_version": 1,
        "executor_epoch": "a" * 32,
        "capacity": 4,
        "active_worker_count": 0,
        "overdue_worker_count": 0,
        "exit_unverified_worker_count": 0,
        "unreaped_worker_count": 0,
        "free_slot_count": 4,
        "supported_hang_limit": 2,
        "envelope": "healthy",
        "oldest_overdue_at": None,
        "blocking_project_ids": [],
    }
    isolation.update(overrides)
    return isolation


def test_submission_result_fixtures_satisfy_json_and_human_contracts() -> None:
    fixtures = json.loads(
        (Path(__file__).parents[3] / "fixtures" / "qexp" / "submission_results.json").read_text(encoding="utf-8")
    )

    for payload in fixtures.values():
        output = CliOutput(OutputKind.SUBMISSION, payload)
        assert json.loads(render(output, "json")) == payload
        assert render(output, "human")

    aborted = render(CliOutput(OutputKind.SUBMISSION, fixtures["publication_failure"]), "human")
    assert "Submission rejected:" in aborted
    assert "subset cap exceeded in ready_v3" in aborted
    preview = render(CliOutput(OutputKind.SUBMISSION, fixtures["preview"]), "human")
    assert "placement gpu-1" in preview


def test_cpu_lane_human_output_requires_and_renders_policy_fields() -> None:
    rendered = render(
        CliOutput(
            OutputKind.CPU_LANE,
            {
                "action": "shown",
                "machine_runtime_root": "/machine-runtime",
                "cpu_lane": {"capacity": 3, "revision": 7},
            },
        ),
        "human",
    )

    assert rendered.splitlines() == [
        "Outcome: shown",
        "MachineRuntime root: /machine-runtime",
        "Capacity: 3",
        "Revision: 7",
    ]

    with pytest.raises((TypeError, ValueError), match="capacity"):
        render(
            CliOutput(
                OutputKind.CPU_LANE,
                {"action": "shown", "machine_runtime_root": "/machine-runtime", "cpu_lane": {"revision": 7}},
            ),
            "human",
        )


def test_upgrade_registry_and_advance_render_their_distinct_project_shapes() -> None:
    registry = {
        "projects": [
            {
                "project_id": "nested-project",
                "upgrade": {
                    "phase": "backfill",
                    "state": "pending",
                    "pending": True,
                    "admission_blocked": False,
                    "blockers": [],
                },
            }
        ],
        "inaccessible_projects": [],
        "aggregate_state": "pending",
        "pending_project_ids": ["nested-project"],
        "all_roots_complete": False,
        "discovery_source": "machine_registry",
        "discovery_boundary": "locally_registered_bindings",
    }
    advance = {
        "projects": [
            {
                "project_id": "flat-project",
                "phase": "audit",
                "state": "runnable",
                "pending": True,
                "admission_blocked": True,
                "blockers": ["waiting"],
            }
        ],
        "slices": 1,
        "pending_project_ids": ["flat-project"],
        "worker_state": "runnable",
        "discovery_source": "machine_registry",
    }

    nested = render(CliOutput(OutputKind.UPGRADE_REGISTRY_STATUS, registry), "human")
    flat = render(CliOutput(OutputKind.UPGRADE_ADVANCE, advance), "human")

    assert "nested-project" in nested
    assert "backfill" in nested
    assert "pending" in nested
    assert "flat-project" in flat
    assert "audit" in flat
    assert "runnable" in flat
    assert "waiting" in flat


@pytest.mark.parametrize("output_format", ["human", "json"])
def test_agent_operation_rejects_an_action_without_its_required_payload(output_format: str) -> None:
    output = CliOutput(OutputKind.AGENT_OPERATION, {"action": "project_added"})

    with pytest.raises((TypeError, ValueError), match="project_id"):
        render(output, output_format)


def test_agent_status_accepts_nested_gpu_policy_view_without_runtime_root() -> None:
    payload = {
        "action": "status",
        "machine_runtime_root": "/machine-runtime",
        "agent_state": "stopped",
        "pid": None,
        "registry_revision": 0,
        "projects": [],
        "upgrade": {"projects": []},
        "gpu_policy": _gpu_policy_view(),
    }

    assert json.loads(render(CliOutput(OutputKind.AGENT_STATUS, payload), "json")) == payload


def test_agent_status_separates_project_io_health_from_activity() -> None:
    base = {
        "action": "status",
        "machine_runtime_root": "/machine-runtime",
        "agent_state": "active",
        "pid": 17,
        "registry_revision": 0,
        "projects": [],
        "upgrade": {"projects": []},
    }
    isolation = _project_io_isolation(
        active_worker_count=1,
        overdue_worker_count=1,
        free_slot_count=3,
        supported_hang_limit=2,
        envelope="degraded",
        oldest_overdue_at="2026-09-28T00:00:00Z",
        blocking_project_ids=["project-a"],
    )

    degraded = render(CliOutput(OutputKind.AGENT_STATUS, {**base, "project_io_isolation": isolation}), "human")
    active = render(
        CliOutput(
            OutputKind.AGENT_STATUS,
            {
                **base,
                "project_io_isolation": _project_io_isolation(
                    active_worker_count=4,
                    free_slot_count=0,
                ),
            },
        ),
        "human",
    )
    empty = render(
        CliOutput(OutputKind.AGENT_STATUS, {**base, "project_io_isolation": _project_io_isolation()}),
        "human",
    )

    assert "Project I/O isolation is degraded." in degraded
    assert "project-a" in degraded
    assert "qexp --machine-runtime-root /machine-runtime agent diagnostics active" in degraded
    assert "Project I/O isolation is degraded" not in active
    assert "Project I/O isolation is degraded" not in empty
    assert "qexp agent restart" not in active
    assert "qexp agent restart" not in empty


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"executor_epoch": None}, "executor_epoch"),
        (
            {
                "overdue_worker_count": 1,
                "oldest_overdue_at": "2026-09-28T00:00:00Z",
            },
            "healthy",
        ),
        ({"exit_unverified_worker_count": 1, "free_slot_count": 3}, "healthy"),
        ({"unreaped_worker_count": 1, "free_slot_count": 3}, "healthy"),
        ({"blocking_project_ids": ["project-a"]}, "healthy"),
        ({"envelope": "degraded", "overdue_worker_count": 1, "free_slot_count": 3}, "oldest_overdue_at"),
        (
            {
                "envelope": "degraded",
                "oldest_overdue_at": "2026-09-28T00:00:00Z",
            },
            "oldest_overdue_at",
        ),
        (
            {
                "envelope": "exceeded",
                "overdue_worker_count": 2,
                "oldest_overdue_at": "2026-09-28T00:00:00Z",
                "free_slot_count": 2,
            },
            "exceeded",
        ),
        (
            {
                "envelope": "degraded",
                "overdue_worker_count": 3,
                "oldest_overdue_at": "2026-09-28T00:00:00Z",
                "free_slot_count": 1,
            },
            "supported_hang_limit",
        ),
        (
            {
                "envelope": "degraded",
                "exit_unverified_worker_count": 1,
                "free_slot_count": 3,
            },
            "exit_unverified_worker_count",
        ),
        ({"active_worker_count": 2, "free_slot_count": 3}, "occupied"),
        (
            {
                "envelope": "unknown",
                "active_worker_count": 1,
                "exit_unverified_worker_count": 1,
                "free_slot_count": 3,
            },
            "occupied",
        ),
        (
            {
                "envelope": "degraded",
                "overdue_worker_count": 2,
                "oldest_overdue_at": "2026-09-28T00:00:00Z",
                "free_slot_count": 3,
            },
            "overdue_worker_count",
        ),
        (
            {
                "envelope": "degraded",
                "unreaped_worker_count": 2,
                "free_slot_count": 3,
            },
            "unreaped_worker_count",
        ),
    ],
)
def test_agent_status_rejects_inconsistent_project_io_isolation(
    overrides: dict[str, object],
    message: str,
) -> None:
    payload = {
        "action": "status",
        "machine_runtime_root": "/machine-runtime",
        "agent_state": "active",
        "pid": 17,
        "registry_revision": 0,
        "projects": [],
        "upgrade": {"projects": []},
        "project_io_isolation": _project_io_isolation(**overrides),
    }

    with pytest.raises(ValueError, match=message):
        render(CliOutput(OutputKind.AGENT_STATUS, payload), "json")


@pytest.mark.parametrize(
    ("scheduler_reason", "explanation"),
    [
        ("probe_data_unavailable", "Probe data unavailable."),
        ("publication_budget_exhausted", "The scheduler diagnostic publication budget was exhausted."),
    ],
)
def test_agent_status_groups_diagnostics_for_human_scanning(scheduler_reason: str, explanation: str) -> None:
    payload = {
        "action": "status",
        "machine_runtime_root": "/machine-runtime",
        "agent_state": "active",
        "pid": 17,
        "registry_revision": 0,
        "projects": [],
        "upgrade": {"projects": []},
        "diagnostics": {
            "instance_id": "current-instance",
            "state": "available",
            "log_path": "/tmp/agent.log",
            "log_available": True,
            "capture_mode": "detached",
            "capture_health": "healthy",
            "summary": {"startup_outcome": "started", "signal_attempts": "none"},
            "last_exit": {
                "reason": "stopped_by_signal",
                "handled_signal": 15,
                "cleanup_outcome": "succeeded",
                "instance_id": "previous-instance",
                "cleanup_steps": {"control_plane_stop": "outcome=succeeded"},
            },
            "last_exit_source": "last_exit",
            "last_exit_stale": True,
            "coverage": {"evicted_count": 0, "unresolved_evicted_through": 0},
        },
        "scheduler_diagnostics": {
            "schema_version": 1,
            "status": "available",
            "coverage": "incomplete",
            "truncated": False,
            "reason": scheduler_reason,
            "observed_at": "2026-10-05T01:42:07Z",
            "active_count": 0,
        },
        "control_plane_health": {
            "instance_id": "current-instance",
            "state": "degraded",
            "heartbeat": {
                "state": "retrying",
                "thread_alive": True,
                "last_success_at": "2026-10-05T01:41:57Z",
                "last_failure_at": "2026-10-05T01:42:07Z",
                "consecutive_failures": 2,
                "last_failure": {
                    "reason_code": "registry_unavailable",
                    "cycle_sequence": 8,
                    "sanitized": True,
                },
                "effective_stale_after_seconds": 15.0,
            },
            "authority": {"state": "healthy"},
            "snapshot_batch_error": "ValueError",
            "project_registration_renewals": {
                "total": 1,
                "omitted_count": 0,
                "items": [
                    {
                        "project_id": "project-b",
                        "registration_generation": "generation-b",
                        "last_outcome": "request_prepare_failed",
                        "blocking_reason": "request_prepare_failed",
                        "cause": "OSError",
                        "next_retry_at": "2026-10-05T01:42:22Z",
                    }
                ],
            },
            "project_snapshot_publications": {
                "total": 1,
                "omitted_count": 0,
                "items": [
                    {
                        "runtime_id": "runtime-1",
                        "agent_instance_id": "current-instance",
                        "registry_revision": 7,
                        "executor_epoch": "executor-1",
                        "project_id": "project-a",
                        "registration_generation": "registration-1",
                        "operation_kind": "machine_snapshot_publish",
                        "request_id": "request-1",
                        "stage": "backoff",
                        "last_attempt_at": "2026-10-05T01:42:07Z",
                        "last_published_at": "2026-10-05T01:41:57Z",
                        "consecutive_failures": 2,
                        "retry_at": "2026-10-05T01:42:12Z",
                        "reason_code": "worker_start_failed",
                        "worker_elapsed_seconds": None,
                        "overdue": True,
                        "effective_stale_after_seconds": 15.0,
                    }
                ],
            },
        },
    }

    rendered = render(CliOutput(OutputKind.AGENT_STATUS, payload), "human")

    assert rendered.startswith("qexp agent · running · PID 17\n")
    assert "Control plane heartbeat is retrying." in rendered
    assert "Registry unavailable." in rendered
    assert "Project snapshot publication is overdue." in rendered
    assert "project-a: backoff (worker_start_failed)" in rendered
    for field in ("project-b", "generation-b", "OSError", "2026-10-05T01:42:22Z", "ValueError"):
        assert field in rendered
    assert "Scheduler diagnostic coverage is incomplete." in rendered
    assert explanation in rendered
    assert rendered.count("qexp --machine-runtime-root /machine-runtime agent diagnostics active") == 1
    assert "agent restart" not in rendered
    assert "Capture health" not in rendered
    assert "Current startup" not in rendered
    assert "Previous exit" not in rendered
    assert "Last cycle started" not in rendered
    assert json.loads(render(CliOutput(OutputKind.AGENT_STATUS, payload), "json")) == payload


def test_agent_status_omits_previous_exit_section_without_exit_evidence() -> None:
    payload = {
        "action": "status",
        "machine_runtime_root": "/machine-runtime",
        "agent_state": "active",
        "pid": 17,
        "registry_revision": 0,
        "projects": [],
        "upgrade": {"projects": []},
        "diagnostics": {"state": "available", "last_exit": None, "last_exit_source": None},
    }

    rendered = render(CliOutput(OutputKind.AGENT_STATUS, payload), "human")

    assert rendered == "qexp agent · running · PID 17"
    assert "Previous exit" not in rendered
    assert "Full details" not in rendered


def test_standalone_gpu_policy_still_requires_runtime_root() -> None:
    with pytest.raises((TypeError, ValueError), match="machine_runtime_root"):
        render(CliOutput(OutputKind.GPU_POLICY, {"action": "shown", **_gpu_policy_view()}), "json")

    payload = {"action": "shown", "machine_runtime_root": "/machine-runtime", **_gpu_policy_view()}
    assert json.loads(render(CliOutput(OutputKind.GPU_POLICY, payload), "json")) == payload


def test_agent_status_renders_idle_job_backoff_attention_and_running_info() -> None:
    base = {
        "action": "status",
        "machine_runtime_root": "/machine-runtime",
        "agent_state": "active",
        "pid": 17,
        "registry_revision": 0,
        "projects": [],
        "upgrade": {"projects": []},
    }

    backoff = render(
        CliOutput(
            OutputKind.AGENT_STATUS,
            {
                **base,
                "idle_job": {
                    "state": "backoff",
                    "reason": "ownership_released",
                    "failure_count": 2,
                    "next_retry_at": 12345.0,
                },
            },
        ),
        "human",
    )
    assert "Idle Job: backoff" in backoff

    running = render(
        CliOutput(
            OutputKind.AGENT_STATUS,
            {
                **base,
                "idle_job": {
                    "state": "running",
                    "reason": "running",
                    "process": {"pid": 4242},
                    "resolved_gpu_ids": [0, 1],
                },
            },
        ),
        "human",
    )
    assert "Idle Job: running (PID 4242 · GPUs 0,1)" in running
    assert "Next retry at" not in running
    assert "Failure count" not in running
