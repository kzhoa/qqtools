"""Human and JSON output contracts for machine-local checks."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .core import OutputContract, OutputKind
from .primitives import _mapping, _required_bool, _required_sequence, _sanitize


def _validate(value):
    report = _mapping(value, "machine assessment")
    if report.get("scope") not in {"machine", "project"} or report.get("intake") not in {
        "ready",
        "degraded",
        "starting",
        "unknown",
        "inactive",
        "blocked",
    }:
        raise ValueError("Invalid intake assessment")
    _required_bool(report, "requires_action", "assessment")
    for key in ("projects", "issues"):
        _required_sequence(report, key, "assessment")
    if report.get("kind") == "machine_doctor":
        if "project" in report or "check" in report:
            raise ValueError("machine_doctor must not include null project or check fields")
    if report["scope"] == "project":
        _mapping(report["project"], "project")
    if report.get("check") is not None:
        _required_bool(report["check"], "passed", "check")


def _render(report, presentation):
    machine = _sanitize(report["machine"] or "Local machine")
    current = report.get("project")
    check = report.get("check")
    projects = report["projects"]
    enabled = [p for p in projects if p["enabled"]]
    name_counts = Counter(Path(p["path"]).name for p in projects)

    def name(p):
        base = Path(p["path"]).name
        return _sanitize(p["path"] if name_counts[base] > 1 else base)

    target = current if report["scope"] == "project" else report
    target_label = name(current) if report["scope"] == "project" else machine
    ready_with_action = not check and target["intake"] == "ready" and target["requires_action"]
    lines = []
    if check:
        check_target = f"{name(current)} on {machine}" if report["scope"] == "project" else machine
        lines.extend(
            [
                f"{report['scope'].capitalize()} check: {'PASSED' if check['passed'] else 'FAILED'} · {check_target}",
                check["reason"],
            ]
        )
    else:
        lines.append(f"Machine  {machine} · {report['reason']}")
        if current:
            lines.append(f"Project  {name(current)} · {current['reason']}")
        if ready_with_action:
            lines.append("Action required")
        lines.append(f"Agent    {report['agent'].capitalize()}")
        if report.get("heartbeat_age_seconds") is not None:
            lines[-1] += f" · heartbeat {report['heartbeat_age_seconds']}s ago"
        if report.get("gpus"):
            lines.append(f"GPUs     {report['gpus']['visible']} visible to the agent (not a free GPU count)")
        if report["roster_known"]:
            lines.append(
                f"Projects {sum(p['intake'] == 'ready' for p in enabled)} ready · {len(enabled)} enabled · {len(projects) - len(enabled)} disabled"
            )
    if target["requires_action"] and not check and not ready_with_action:
        lines.append("Action required")
    for issue in report["issues"]:
        lines.append(_sanitize(issue["message"]))
        if issue.get("path"):
            lines.append("File: " + _sanitize(issue["path"]))
        if issue.get("impact"):
            lines.append(_sanitize(issue["impact"]))
        lines.append(_sanitize(issue["guidance"]))
    if report["scope"] == "machine":
        affected = [
            p
            for p in projects
            if (
                (p["enabled"] and report["agent"] == "running" and p["intake"] not in {"starting", "ready"})
                or (not p["enabled"] and p["requires_action"] and not report["issues"])
            )
            and (check or p != current)
        ]
        for p in affected[:3]:
            lines.append(f"{name(p)}: {p['reason']}")
        if len(affected) > 3:
            lines.append(f"And {len(affected) - 3} other projects need attention.")
    if target["intake"] == "unknown":
        if target["recovery"] in {"waiting", "retrying"} and not target["requires_action"]:
            lines.append(f"Waiting for fresh scheduling observations. Do not rely on {target_label} until verified.")
        else:
            lines.append(f"Do not rely on {target_label} for new work until verified.")
    elif target["intake"] == "starting":
        lines.append("Checking project readiness. No action needed yet.")
    elif report["roster_known"] and not projects and not report["issues"] and not check:
        lines.append("To join an existing project, run qexp up from its directory.")
    elif report["roster_known"] and projects and not enabled and not report["issues"] and not check:
        lines.append("This machine is not accepting new tasks.")
    if report.get("repair", {}).get("status") not in {None, "not_requested"}:
        lines.append("Repair: " + _sanitize(report["repair"]["status"].replace("_", " ")))
        if report["repair"].get("reason"):
            lines.append(_sanitize(report["repair"]["reason"]))
    if presentation.get("details"):
        lines.append("Machine runtime: " + _sanitize(report["machine_runtime_root"]))
        lines.append("Recovery: " + target["recovery"].replace("_", " "))
        for p in projects:
            lines.append(f"  {_sanitize(p['path'])}: {p['reason']}")
    if report.get("next_action"):
        label = (
            "To accept tasks for this project"
            if current
            and not current["enabled"]
            and target["intake"] in {"inactive", "ready"}
            and not target["requires_action"]
            and not report["issues"]
            else "Next"
        )
        lines.append(f"{label}: {_sanitize(report['next_action'])}")
    return "\n".join(lines)


CONTRACTS = {
    kind: OutputContract(validator=_validate, renderer=_render)
    for kind in (OutputKind.MACHINE_STATUS, OutputKind.MACHINE_DOCTOR)
}
