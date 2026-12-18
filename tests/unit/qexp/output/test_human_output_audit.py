from __future__ import annotations

import json
import shlex
from datetime import datetime, timedelta, timezone

import pytest

from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from tests.unit.qexp.output.test_families import _gpu_policy_view, _project_io_isolation


@pytest.fixture(params=[80, 120])
def columns(request, monkeypatch) -> int:
    monkeypatch.setenv("COLUMNS", str(request.param))
    return request.param


def render_plain(kind, payload, columns, **presentation):
    output = CliOutput(kind, payload, {"terminal_width": columns, "color": False, **presentation})
    human = render(output, "human")
    assert "\x1b" not in human
    assert max(map(len, human.splitlines())) <= columns
    assert json.loads(render(output, "json")) == payload
    return human


@pytest.mark.parametrize(
    ("state", "eligible", "line", "action"),
    [
        ("converged", True, "enabled · converged · write eligible", "ps -p"),
        ("expired", False, "registration expired · writes unavailable", "up"),
        ("disabled", False, "disabled · registration expired · writes unavailable", None),
        ("runtime_mismatch", False, "registration ownership mismatch", None),
        ("conflict", False, "conflicting binding records", None),
    ],
)
def test_binding_summary_and_scoped_guidance(columns, state, eligible, line, action):
    payload = {
        "schema_version": 1,
        "machine_runtime_root": "/runtime",
        "machine_name": "g3",
        "runtime_id": "hidden-runtime",
        "project_id": "hidden-project",
        "project_root": "/shared/my project",
        "shared_root": "/shared/my project/.qexp",
        "local_registry": {"machine_name": "g2", "enabled": state != "disabled"},
        "local_inventory": {},
        "shared_registration": {"write_eligibility": "eligible" if eligible else "expired"},
        "convergence": {"status": state, "write_eligible": eligible, "reasons": []},
    }
    # Paths and the full remediation commands are kept copyable.
    human = render(CliOutput(OutputKind.PROJECT_BINDING, payload, {"default_runtime_root": "/runtime"}), "human")
    assert "bound as g2" in human
    assert line in human
    assert "hidden-" not in human and "offline" not in human
    assert "Next: qexp admin binding '/shared/my project' --json" in human
    assert ("Next: qexp up '/shared/my project' --yes" in human) == (action == "up")
    assert ("Next: qexp ps -p '/shared/my project'" in human) == (action == "ps -p")
    if state == "runtime_mismatch":
        assert "Verify the registration owner" in human
    if state == "conflict":
        assert "resolve the conflict" in human
    assert json.loads(render(CliOutput(OutputKind.PROJECT_BINDING, payload), "json")) == payload


def test_machine_list_discloses_age_without_stale_capacity(columns):
    past = (datetime.now(timezone.utc) - timedelta(hours=2, seconds=5)).isoformat()
    payload = [
        {
            "machine": {"machine_name": name},
            "state": {
                "freshness": state,
                "agent": {"agent": {"heartbeat_at": past, "observed_state": "active"}},
                "gpu": {"gpu": {"visible_gpu_ids": [0, 1], "free_gpu_ids": [1]}},
            },
        }
        for name, state in (("g2", "fresh"), ("g4", "stale"), ("g5", "stopped"))
    ]
    human = render_plain(OutputKind.MACHINES, payload, columns, project_path="/shared/my project")
    stale = next(line for line in human.splitlines() if line.startswith("g4 "))
    assert stale.split() == ["g4", "stale", "last", "seen", "2h", "00m", "ago", "—"]
    assert "1/2 unreserved" in human and human.count("unreserved") == 1
    assert "2 machines need attention (g4 is stale)." in human
    assert "Next: qexp machine show g4 --project '/shared/my project'" in human


def test_status_keeps_bounded_evidence_and_replays_selected_runtime(columns):
    payload = {
        "project": {"path": "/shared/proj", "project_id": "hidden-project"},
        "local_participation": {
            "state": "registered",
            "binding": {
                "enabled": True,
                "machine_name": "g2",
                "registration_generation": "hidden-generation",
                "write_eligibility": "eligible",
            },
        },
        "local_agent": {"state": "active", "machine_name": "g3", "heartbeat": {"freshness": "fresh"}},
        "task_observation": {"state": "active", "reason": None},
        "project_snapshot": {"freshness": "fresh"},
        "scheduling_readiness": {"diagnostic_coverage": {"state": "complete"}},
        "scheduler_diagnostics": {"status": "available", "coverage": "complete", "active_count": 0},
        "next_actions": [],
        "primary_action": None,
    }
    human = render_plain(
        OutputKind.STATUS, payload, columns, machine_runtime_root="/runtime", default_runtime_root="/runtime"
    )
    for field in (
        "bound as g2 · enabled",
        "Local enrollment: registered",
        "running on g3 (heartbeat fresh)",
        "Project snapshot: current",
        "Task index: ready",
        "Diagnostic coverage: complete",
    ):
        assert field in human
    assert "hidden-" not in human
    assert "Next: qexp ps --project /shared/proj" in human

    payload["primary_action"] = {
        "command": "qexp --machine-runtime-root /runtime agent status",
        "explanation": "Inspect the local agent.",
    }
    same = render_plain(OutputKind.STATUS, payload, columns, default_runtime_root="/runtime")
    other = render_plain(OutputKind.STATUS, payload, columns, default_runtime_root="/different")
    assert "Next: qexp agent status\n" in same
    assert "Next: qexp --machine-runtime-root /runtime agent status\n" in other


def test_agent_status_maps_projects_and_preserves_lock_and_log_evidence(columns):
    projects = [
        {
            "project_id": project_id,
            "shared_root": f"/shared/{project_id[-1]}/.qexp",
            "machine_name": name,
            "registration_generation": "hidden-generation",
            "enabled": enabled,
            "effective_enabled": enabled,
            "state": "enabled" if enabled else "disabled",
            "eligibility": {"state": "eligible"},
            "write_eligible": enabled,
        }
        for project_id, name, enabled in (("raw-project-a", "g2", True), ("raw-project-b", "g3", False))
    ]
    payload = {
        "action": "status",
        "machine_runtime_root": "/runtime",
        "agent_state": "active",
        "agent_name": "g3",
        "pid": 41820,
        "cli_version": "1.4.7",
        "agent_version": "1.4.7",
        "version_mismatch": False,
        "registry_revision": 1,
        "projects": projects,
        "upgrade": {"projects": []},
        "project_readiness": {
            "state": "observed",
            "enabled_count": 1,
            "checked_count": 1,
            "fresh_count": 1,
            "affected_projects": [],
            "reason": None,
        },
        "gpu_policy": _gpu_policy_view(),
        "diagnostics": {"log_path": "/runtime/process.log", "capture_health": "healthy"},
    }
    healthy = render_plain(OutputKind.AGENT_STATUS, payload, columns, default_runtime_root="/runtime")
    assert healthy.splitlines() == [
        "qexp agent v1.4.7 · running · PID 41820",
        "Machine g3 · GPUs 0 reserved, 1 unreserved · Projects 1 enabled",
        "",
        "  - /shared/a · bound as g2 · ready",
        "  - /shared/b · disabled for new work",
    ]
    payload["ready_scan_stalls"] = [
        {"project_id": "raw-project-a", "operation": "gpu", "scope": "shared", "stage": "scan"}
    ]
    payload["project_io_isolation"] = _project_io_isolation(
        lock_waits=[
            {
                "project_id": "raw-project-a",
                "operation": "scheduler_observe",
                "path": "/shared/a/.qexp/project.lock",
                "elapsed_seconds": 14.2,
                "holder": "unknown",
                "request_id": "scheduler-observation",
            },
        ]
    )
    human = render_plain(OutputKind.AGENT_STATUS, payload, columns, default_runtime_root="/runtime")
    assert "Ready scan stalled for /shared/a" in human and "raw-project-a" not in human
    assert "scheduler_observe waiting 14.2s on project lock for /shared/a" in human
    assert "holder unknown" in " ".join(human.split()) and "slow storage" not in human
    assert "Next: qexp agent diagnostics active" in human
    assert human.count("Next: ") == 1
    assert "Details: qexp agent status --details" in human
    assert "process.log" not in human
    details = render_plain(OutputKind.AGENT_STATUS, payload, columns, details=True, default_runtime_root="/runtime")
    assert "Process log: /runtime/process.log" in details
    assert "Lock path: /shared/a/.qexp/project.lock" in details


def test_resource_views_are_concise_when_redirected(columns, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("QEXP_MACHINE_RUNTIME_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    runtime = tmp_path / ".qqtools" / "qexp-machine"
    assert main(["--machine-runtime-root", str(runtime), "agent", "init", "--machine", "g3"]) == 0
    initialized = capsys.readouterr()
    assert "Next: qexp project init ." in initialized.out and "--machine-runtime-root" not in initialized.out

    from qqtools.plugins.qexp.cli import porcelain_handlers

    payload = {**_gpu_policy_view(), "draining_gpu_ids": [1]}
    monkeypatch.setattr(porcelain_handlers, "show_gpu_policy", lambda runtime: dict(payload))
    assert main(["gpus"]) == 0
    human = capsys.readouterr().out
    assert max(map(len, human.splitlines())) <= columns and "\x1b" not in human
    assert human.splitlines() == [
        "Machine: g3 (agent stopped)",
        "Discovered: 0 (mode: automatic)",
        "Visible for scheduling: — (pending agent startup)",
        "Draining: 1",
        "Next: qexp agent start",
    ]
    assert main(["gpus", "--details", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {**payload, "machine_runtime_root": str(runtime), "action": "shown"}
    with monkeypatch.context() as other:
        other.setenv("QEXP_MACHINE_RUNTIME_ROOT", str(tmp_path / "alternate"))
        assert main(["--machine-runtime-root", str(runtime), "gpus"]) == 0
        hint = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("Next: "))
        assert shlex.split(hint.removeprefix("Next: ")) == [
            "qexp",
            "--machine-runtime-root",
            str(runtime),
            "agent",
            "start",
        ]

    assert main(["cpus", "4"]) == 0
    assert capsys.readouterr().out.splitlines() == ["Machine: g3", "CPU capacity: 4 slots"]
    assert main(["cpus", "--details"]) == 0
    assert "Revision:" in capsys.readouterr().out
    assert main(["gpus", "invalid"]) == 2
    assert "GPU IDs must be" in capsys.readouterr().err
    assert main(["cpus", "-1"]) == 2
    assert "non-negative integer" in capsys.readouterr().err
    assert main(["agent", "init", "--machine", "new-name"]) == 2
    failure = capsys.readouterr()
    assert "requires --yes" in failure.err and "MachineRuntime root:" not in failure.err
    assert main(["agent", "init", "--machine", "new-name", "--json"]) == 1
    failure = capsys.readouterr()
    assert "MachineRuntime root:" in (failure.out + failure.err)


@pytest.mark.parametrize("complete", [True, False])
def test_project_check_keeps_emitted_issue_codes(columns, complete):
    payload = {
        "schema_version": 6,
        "tasks_checked": 14,
        "complete": complete,
        "healthy": False,
        "issues": [
            {
                "severity": "high",
                "code": "claim_attempt_missing",
                "path": "tasks/full-id.json",
                "message": "Claim has no live attempt",
            }
        ],
    }
    human = render_plain(OutputKind.DOCTOR_VERIFY, payload, columns, project_path="/shared/proj")
    assert ("incomplete" in human) is (not complete)
    assert "1 issue" in human and "14 tasks checked" in human
    assert "[high] claim_attempt_missing" in human and "tasks/full-id.json" in human
    assert "Next: qexp admin repair --project /shared/proj" in human
    assert "Next: qexp admin check --project /shared/proj --json" in human


@pytest.mark.parametrize("outcome", ["complete", "partial", "blocked"])
def test_project_repair_guidance_uses_the_slice_outcome(columns, outcome):
    payload = {
        "repaired": ["a", "b"],
        "blocked": ["c"] if outcome == "blocked" else [],
        "message": "internal report",
        "complete": outcome == "complete",
        "scope": {"kind": "full_audit", "capture_id": "hidden", "work_generation": "hidden"},
        "budget": {
            "semantic_items_consumed": 0,
            "operations_consumed": 0,
            "elapsed_ms": 0,
            "semantic_items_remaining": 1,
            "operations_remaining": 1,
            "exhaustion_reason": None,
        },
        "phase": "test",
        "cursor": {},
        "deferred_phases": [],
        "deferred_phase_count": 0,
        "next_due_at": None,
        "remaining_work": [],
    }
    human = render_plain(OutputKind.DOCTOR_REPAIR, payload, columns, project_path="/shared/proj", max_work_items=1)
    assert human.startswith(f"Repair {outcome} for /shared/proj (2 repair actions")
    assert "hidden" not in human
    if outcome == "complete":
        assert "Next: qexp project status -p /shared/proj" in human
    elif outcome == "partial":
        assert "remaining work in the next slice" in human
        assert "Next: qexp admin repair --project /shared/proj --max-work-items 1" in human
    else:
        assert "Inspect the recorded intervention before retrying with --retry-intervention." in human
        assert "Next: qexp admin repair --project /shared/proj --max-work-items 1 --json" in human


def test_clean_previews_exact_scope_and_explains_apply_outcomes(columns):
    eligible, blocked, pending = "df5bp2j6yn3x", "xh2bp8mj60vn", "k40wqzm8p3x7"
    payload = {
        "dry_run": True,
        "candidates": [eligible, blocked],
        "removed": [],
        "skipped": {blocked: ["active_claim"]},
        "blocked_task_ids": [blocked],
    }
    scope = {
        "project_path": "/shared/my project",
        "max_work_items": 2,
        "clean_options": ("--group", "my group", "--older-than", "23h", "--limit", "7"),
    }
    human = render(CliOutput(OutputKind.CLEAN, payload, scope), "human")
    assert f"  eligible  {eligible}\n  blocked   {blocked}\n    active_claim" in human
    assert "1 eligible candidate, 1 blocked. No metadata deleted." in human
    command = next(line.removeprefix("Next: ") for line in human.splitlines() if line.startswith("Next: "))
    assert shlex.split(command) == [
        "qexp",
        "admin",
        "clean",
        "--project",
        scope["project_path"],
        *scope["clean_options"],
        "--max-work-items",
        "2",
    ]

    payload.update(
        dry_run=False,
        removed_task_ids=[eligible],
        pending_task_ids=[pending],
        deletion_performed=True,
        operations={
            pending: {
                "state": "waiting_ack",
                "pending_machines": ["g4"],
                "follow_up_command": "qexp admin operation show opaque-ref --project /shared/proj",
            }
        },
    )
    human = render_plain(OutputKind.CLEAN, payload, columns)
    assert "1 removed, 1 pending, 1 blocked" in human
    assert f"  removed   {eligible}" in human and f"  pending   {pending}" in human
    assert f"  blocked   {blocked}\n    active_claim" in human
    assert "Awaiting acknowledgement from g4" in human
    assert "Follow-up: qexp admin operation show opaque-ref --project /shared/proj" in human
