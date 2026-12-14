"""Regression tests for bounded post-repair intake waiting in `qexp doctor --fix`."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.helpers import _pid_start_time_ticks, _publish_process_status
from qqtools.plugins.qexp.agent.intake import assess_machine as real_assess_machine
from qqtools.plugins.qexp.agent.setup import initialize_machine, initialize_project, register_projects
from qqtools.plugins.qexp.cli import lifecycle_doctor
from qqtools.plugins.qexp.cli.entrypoint import main


def _prepare_expired_project(tmp_path: Path, monkeypatch) -> tuple[MachineRuntime, Path, str]:
    runtime = MachineRuntime(tmp_path / "runtime")
    initialize_machine(runtime, "g1", agent_mode="daemon")
    project = tmp_path / "proj"
    initialize_project(project)
    register_projects(runtime, [project])
    monkeypatch.chdir(project)

    reg_path = project / ".qexp/machines/g1/registration.json"
    reg = json.loads(reg_path.read_text())
    reg["registration"]["eligibility_expires_at"] = "2020-01-01T00:00:00Z"
    reg_path.write_text(json.dumps(reg))

    def fake_apply_up_plan(plan, *, adopt_existing: bool = False, allow_agent_start: bool = True) -> dict[str, Any]:
        updated = json.loads(reg_path.read_text())
        updated["registration"]["eligibility_expires_at"] = "2099-01-01T00:00:00Z"
        reg_path.write_text(json.dumps(updated))
        pid = os.getpid()
        runtime.paths["pid"].write_text(str(pid))
        _publish_process_status(
            runtime,
            instance_id="test-instance",
            pid=pid,
            start_ticks=_pid_start_time_ticks(pid),
            waiting_for_first_registration=False,
            runtime_id=runtime.observe_instance_id(),
        )
        return {
            "action": "up",
            "status": "ready",
            "project_id": plan.project_id,
            "project": str(plan.project_directory),
            "machine_name": plan.machine_name,
            "agent_started": True,
            "steps": list(plan.steps),
            "reason": None,
            "projects": [],
            "affected_projects": [],
            "next_action": None,
        }

    monkeypatch.setattr(lifecycle_doctor, "apply_up_plan", fake_apply_up_plan)
    monkeypatch.setattr(lifecycle_doctor, "ask_yes_no", lambda *a, **kw: True)
    monkeypatch.setattr(lifecycle_doctor, "is_interactive_session", lambda args: not args.yes)

    baseline = real_assess_machine(runtime)
    project_id = baseline["projects"][0]["project_id"]
    return runtime, project, project_id


def _machine_snapshot(
    baseline: dict[str, Any],
    project_id: str,
    *,
    intake: str,
    reason: str | None = None,
    agent: str = "running",
    requires_action: bool = False,
) -> dict[str, Any]:
    snap = json.loads(json.dumps(baseline))
    snap["agent"] = agent
    snap["issues"] = []
    for item in snap["projects"]:
        if item["project_id"] == project_id:
            item["enabled"] = True
            item["intake"] = intake
            item["reason"] = reason
            item["requires_action"] = requires_action
    return snap


def test_doctor_fix_waits_for_transient_starting_and_unknown_intake(tmp_path, monkeypatch, capsys):
    runtime, project, project_id = _prepare_expired_project(tmp_path, monkeypatch)
    baseline = real_assess_machine(runtime)
    snapshots = iter(
        [
            _machine_snapshot(baseline, project_id, intake="starting", reason="Agent starting"),
            _machine_snapshot(baseline, project_id, intake="unknown", reason="Task intake not verified"),
            _machine_snapshot(baseline, project_id, intake="ready", reason=None),
        ]
    )
    assess_calls = 0
    sleep_calls: list[float] = []
    now = [100.0]

    def fake_assess(_runtime):
        nonlocal assess_calls
        assess_calls += 1
        return next(snapshots)

    def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(lifecycle_doctor, "assess_machine", fake_assess)
    monkeypatch.setattr(lifecycle_doctor.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(lifecycle_doctor.time, "sleep", fake_sleep)

    code = main(["--machine-runtime-root", str(runtime.root), "doctor", "--fix", "-p", str(project), "-y", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["status"] == "repaired"
    assert payload["repair"]["status"] == "applied"
    assert payload["findings"] == []
    assert assess_calls == 3
    assert len(sleep_calls) == 2


def test_doctor_fix_fails_immediately_on_explicit_blocked_intake(tmp_path, monkeypatch, capsys):
    runtime, project, project_id = _prepare_expired_project(tmp_path, monkeypatch)
    baseline = real_assess_machine(runtime)
    assess_calls = 0
    sleep_calls: list[float] = []

    def fake_assess(_runtime):
        nonlocal assess_calls
        assess_calls += 1
        return _machine_snapshot(baseline, project_id, intake="blocked", reason="Intake explicitly blocked")

    monkeypatch.setattr(lifecycle_doctor, "assess_machine", fake_assess)
    monkeypatch.setattr(lifecycle_doctor.time, "sleep", lambda seconds: sleep_calls.append(seconds))

    code = main(["--machine-runtime-root", str(runtime.root), "doctor", "--fix", "-p", str(project), "-y", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 1
    assert payload["status"] == "blocked"
    assert [f["code"] for f in payload["findings"]] == ["intake_unverified"]
    assert assess_calls == 1
    assert sleep_calls == []


def test_doctor_fix_fails_when_starting_intake_exceeds_deadline(tmp_path, monkeypatch, capsys):
    runtime, project, project_id = _prepare_expired_project(tmp_path, monkeypatch)
    baseline = real_assess_machine(runtime)
    assess_calls = 0
    sleep_calls: list[float] = []
    now = [100.0]

    def fake_assess(_runtime):
        nonlocal assess_calls
        assess_calls += 1
        return _machine_snapshot(baseline, project_id, intake="starting", reason="Agent still starting")

    def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(lifecycle_doctor, "assess_machine", fake_assess)
    monkeypatch.setattr(lifecycle_doctor, "DEFAULT_START_TIMEOUT_SECONDS", 0.12)
    monkeypatch.setattr(lifecycle_doctor.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(lifecycle_doctor.time, "sleep", fake_sleep)

    code = main(["--machine-runtime-root", str(runtime.root), "doctor", "--fix", "-p", str(project), "-y", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 1
    assert payload["status"] == "blocked"
    assert [f["code"] for f in payload["findings"]] == ["intake_unverified"]
    assert assess_calls == 4
    assert len(sleep_calls) == 3


def test_doctor_fix_post_repair_budget_starts_after_confirmation_and_repair(tmp_path, monkeypatch, capsys):
    runtime, project, project_id = _prepare_expired_project(tmp_path, monkeypatch)
    baseline = real_assess_machine(runtime)
    snapshots = iter(
        [
            _machine_snapshot(baseline, project_id, intake="starting", reason="Agent starting"),
            _machine_snapshot(baseline, project_id, intake="ready", reason=None),
        ]
    )
    assess_calls = 0
    sleep_calls: list[float] = []
    now = [100.0]

    def slow_confirm(*_args, **_kwargs) -> bool:
        now[0] += float(lifecycle_doctor.DEFAULT_START_TIMEOUT_SECONDS) + 15.0
        return True

    def fake_assess(_runtime):
        nonlocal assess_calls
        assess_calls += 1
        return next(snapshots)

    def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(lifecycle_doctor, "is_interactive_session", lambda _args: True)
    monkeypatch.setattr(lifecycle_doctor, "ask_yes_no", slow_confirm)
    monkeypatch.setattr(lifecycle_doctor, "assess_machine", fake_assess)
    monkeypatch.setattr(lifecycle_doctor.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(lifecycle_doctor.time, "sleep", fake_sleep)

    code = main(["--machine-runtime-root", str(runtime.root), "doctor", "--fix", "-p", str(project), "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["status"] == "repaired"
    assert payload["repair"]["status"] == "applied"
    assert payload["findings"] == []
    assert assess_calls == 2
    assert len(sleep_calls) == 1


def test_doctor_fix_fails_immediately_on_action_required_unknown_intake(tmp_path, monkeypatch, capsys):
    runtime, project, project_id = _prepare_expired_project(tmp_path, monkeypatch)
    baseline = real_assess_machine(runtime)
    assess_calls = 0
    sleep_calls: list[float] = []

    def fake_assess(_runtime):
        nonlocal assess_calls
        assess_calls += 1
        return _machine_snapshot(
            baseline,
            project_id,
            intake="unknown",
            reason="Project scheduling fault requires action",
            requires_action=True,
        )

    monkeypatch.setattr(lifecycle_doctor, "assess_machine", fake_assess)
    monkeypatch.setattr(lifecycle_doctor.time, "sleep", lambda seconds: sleep_calls.append(seconds))

    code = main(["--machine-runtime-root", str(runtime.root), "doctor", "--fix", "-p", str(project), "-y", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 1
    assert payload["status"] == "blocked"
    assert [f["code"] for f in payload["findings"]] == ["intake_unverified"]
    assert assess_calls == 1
    assert sleep_calls == []
