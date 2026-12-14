from __future__ import annotations

import json

from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render


def test_committed_submission_reports_activation_failure_and_recovery() -> None:
    payload = {
        "schema_version": 1,
        "mode": "command",
        "outcome": "committed",
        "project": {"path": "/work/project", "source": "cli"},
        "group": {"name": None, "source": "none", "disposition": "none"},
        "operation": {"id": "op-1", "state": "committed"},
        "idempotency_key": "key-1",
        "task_ids": ["task-1"],
        "preview": None,
        "error": {"code": "activation_failed", "message": "agent unavailable"},
        "activation": {
            "outcome": "failed",
            "follow_up_command": "qexp agent start",
        },
    }

    output = CliOutput(OutputKind.SUBMISSION, payload)
    human = render(output, "human")

    assert json.loads(render(output, "json")) == payload
    assert "submitted" in human.splitlines()[0].lower()
    assert "Do not submit again." in human
    assert "activation failed" in human.lower()
    assert "agent unavailable" in human
    assert "qexp agent start" in human
    assert "task-1" in human


def test_batch_mutation_retry_supersession_renders_warning_and_risk() -> None:
    payload = {
        "schema_version": 1,
        "project_id": "proj-1",
        "action": "retry",
        "accepted": [{"task_id": "task-1", "reason": "queued_next_attempt"}],
        "skipped": [],
        "failed": [],
        "superseded_attempt_id": "att-1",
        "terminate_old_process": False,
        "duplicate_execution_risk": True,
        "warning": "Abandoned qexp ownership without signalling the process; external outputs may duplicate.",
    }

    human = render(CliOutput(OutputKind.BATCH_MUTATION, payload), "human")

    assert "Retried 1 task:" in human
    assert "Superseded Attempt: att-1" in human
    assert "Duplicate execution risk: yes" in human
    assert "Abandoned qexp ownership" in human


def test_group_retry_reports_counts_skips_and_zero_eligible() -> None:
    retried = {
        "action": "retry",
        "outcome": "completed",
        "group": "training",
        "retried_task_ids": ["task-1"],
        "retried_count": 1,
        "skipped": {"blocked": ["task-2"], "orphaned": [], "other": []},
        "follow_up_command": "qexp group show training --project /work",
    }
    empty = {
        **retried,
        "outcome": "no_change",
        "retried_task_ids": [],
        "retried_count": 0,
        "skipped": {"blocked": [], "orphaned": [], "other": []},
    }

    rendered = render(CliOutput(OutputKind.GROUP_RETRY, retried), "human")
    empty_rendered = render(CliOutput(OutputKind.GROUP_RETRY, empty), "human")

    assert "Retried: 1" in rendered
    assert "Blocked: 1" in rendered
    assert "task-1" in rendered
    assert "No eligible failed Tasks" in empty_rendered


def test_group_async_operation_renders_reference_pending_and_follow_up() -> None:
    payload = {
        "action": "cancel",
        "outcome": "waiting",
        "group": "training",
        "pending_machines": ["gpu-1"],
        "reason": None,
        "operation_reference": "group_cancel:op-1",
        "follow_up_command": "qexp admin operation show group_cancel:op-1 --project /work",
    }

    human = render(CliOutput(OutputKind.GROUP_CANCEL, payload), "human")

    assert "gpu-1" in human
    assert "group_cancel:op-1" in human
    assert payload["follow_up_command"] in human


def test_task_queue_control_renders_placement_set_accepted_and_skipped_outcomes() -> None:
    payload = {
        "action": "placement_set",
        "dry_run": False,
        "accepted": [{"task_id": "task-1"}],
        "skipped": [{"task_id": "task-2", "reason": "no_change"}],
        "failed": [],
        "counts": {"accepted": 1, "skipped": 1, "failed": 0},
    }

    human = render(CliOutput(OutputKind.TASK_QUEUE_CONTROL, payload), "human")

    assert "placement_set: accepted=1 skipped=1 failed=0" in human
    assert "accepted task-1" in human
    assert "skipped task-2 (no_change)" in human


def test_upgrade_registry_distinguishes_inaccessible_only_from_empty() -> None:
    inaccessible = {
        "projects": [],
        "inaccessible_projects": [{"project_id": "p1", "reason": "permission denied"}],
        "aggregate_state": "inaccessible",
        "pending_project_ids": ["p1"],
        "all_roots_complete": False,
        "discovery_source": "machine_registry",
        "discovery_boundary": "locally_registered_bindings",
    }

    human = render(CliOutput(OutputKind.UPGRADE_REGISTRY_STATUS, inaccessible), "human")

    assert "inaccessible" in human.lower()
    assert "p1" in human
    assert "permission denied" in human
    assert "No results." not in human
