"""Run the dashboard acceptance stories through the public CLI on an isolated machine."""

import json
import re
import shlex
import sys
import time

import pytest

from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.cli.parser import build_parser

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.fixture
def cli(tmp_path, monkeypatch, capsys):
    project = tmp_path / "training project"
    project.mkdir()
    monkeypatch.chdir(project)
    parser = build_parser()

    def invoke(*argv, codes=(0,)):
        current = parser.parse_args(list(argv))
        deadline = time.monotonic() + 10
        while True:
            rc = main(list(argv))
            captured = capsys.readouterr()
            if (
                current.command_spec.handler != "porcelain_show"
                or rc != 1
                or "Task observation publication is in progress." not in captured.err
                or time.monotonic() >= deadline
            ):
                break
            time.sleep(0.05)
        assert rc in codes, f"{argv} returned {rc}\n{captured.out}\n{captured.err}"
        hints = []
        for line in (captured.out + "\n" + captured.err).splitlines():
            line = line.lstrip()
            if line.startswith("Next: "):
                command = line[6:]
                program, *args = shlex.split(command)
                assert program == "qexp"
                following = parser.parse_args(args)
                assert (
                    following.command_spec.handler,
                    getattr(following, "details", False),
                    getattr(following, "watch", False),
                ) != (
                    current.command_spec.handler,
                    getattr(current, "details", False),
                    getattr(current, "watch", False),
                ), command
                hints.append(args)
        return captured.out, hints

    _, init_hints = invoke("agent", "init", "--machine", "story")
    initialize = next(h for h in init_hints if parser.parse_args(h).command_spec.handler == "project_init")
    _, reg_hints = invoke(*initialize)
    register = next(h for h in reg_hints if parser.parse_args(h).command_spec.handler == "project_register")
    _, post_reg_hints = invoke(*register)
    overview = next(h for h in post_reg_hints if parser.parse_args(h).command_spec.handler == "porcelain_ps")
    invoke(*overview)
    try:
        yield invoke
    finally:
        main(["agent", "stop"])
        capsys.readouterr()


def test_first_task_from_fresh_machine(cli):
    cli("cpus", "1")
    output, actions = cli("run", "--cpu", "--", sys.executable, "-c", "print('first task output')")
    task_id = re.search(r"\b([a-z0-9]{12})\b", output).group(1)
    dashboard, _ = cli(
        *next(action for action in actions if build_parser().parse_args(action).command_spec.handler == "porcelain_ps")
    )
    assert dashboard.count("Project: ") == 1 and task_id in dashboard
    shown, _ = cli("show", "@last")
    assert task_id in shown
    cli("wait", "@last", "--timeout", "90s")
    logs, _ = cli("logs", "@last")
    assert "first task output" in logs
    for selector in ("@last", task_id[:8]):
        shown, _ = cli("show", selector)
        assert task_id in shown


def test_failure_diagnosis_missing_log_and_retry(cli, tmp_path):
    cli("cpus", "1")
    cli("run", "--cpu", "--", sys.executable, "-c", "print('training failed'); raise SystemExit(7)")
    cli("wait", "@last", "--timeout", "90s", codes=(1,))
    _, ps_hints = cli("ps")
    why = next(h for h in ps_hints if h[0] == "why")
    _, actions = cli(*why)
    task_id = why[1]
    assert actions == [["logs", task_id, "--tail", "100"], ["retry", task_id]]
    logs, _ = cli(*actions[0])
    assert "training failed" in logs
    (log,) = (tmp_path / "training project" / ".qexp" / "logs" / task_id).glob("*.log")
    log.unlink()
    _, missing_actions = cli(*why)
    assert missing_actions == [["show", task_id, "--details"], ["retry", task_id]]
    cli(*missing_actions[0])
    cli("cpus", "0")
    cli(*actions[1])
    ps_json, _ = cli("ps", "--json")
    assert json.loads(ps_json)["projects"][0]["counts"]["queued"] == 1


def test_stopped_agent_diagnostic_action(cli):
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.scheduler_diagnostics import SchedulerDiagnosticStore
    from tests.helpers.qexp.scheduler_recovery import overdue_identity

    runtime = MachineRuntime()
    _, [binding] = runtime.load_registry()
    identity = overdue_identity(runtime, binding.project_id, binding.registration_generation, 1)
    store = SchedulerDiagnosticStore(runtime)
    for _ in range(2):
        store.observe_finding(identity=identity, severity="fault", source_revision={"registry_revision": 1})
    output, hints = cli("project", "status")
    assert hints and len(hints) == len({tuple(hint) for hint in hints})
    assert not re.search(r"\b(fencing|generation|journal)\b", output, re.I)
    expanded, _ = cli("project", "status", "--details")
    assert output.count("Finding 1:") == 1 and "Finding 2:" not in output
    assert f"Project {binding.project_id}" not in output
    assert f"Project {binding.project_id}" in expanded
    cli(*hints[0])
