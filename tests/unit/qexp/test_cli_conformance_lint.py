"""Executable grammar and default-help contracts for the public qexp command tree."""

import argparse
import re

import pytest

from qqtools.plugins.qexp.cli.command_spec import CORE_COMMAND_FAMILIES, CommandAudience
from qqtools.plugins.qexp.cli.parser import _EVERYDAY_COMMANDS_ORDER, build_parser

# Established short aliases and required setup names, documented in Appendix A.
APPENDIX_A_ALLOWLIST = frozenset(
    {
        "qexp run: -f",
        "qexp run: -n",
        "qexp agent init: --machine",
        "qexp up: --machine",
        "qexp admin retire: --machine",
    }
)
_EVERYDAY = frozenset(_EVERYDAY_COMMANDS_ORDER)
_TIER3 = re.compile(
    r"\b(fencing|cas|tombstone|generation|writer_floor|journal|reconciliation|machineruntime|schema-6|control-plane|snapshot|activation|lease|idempotency|plumbing)\b",
    re.I,
)
_FLAGS = {
    **dict.fromkeys(["-p", "--project"], "project"),
    **dict.fromkeys(["-n", "--tail"], "tail"),
    "--format": "format",
    "--json": "json_flag",
    "--details": "details",
    **dict.fromkeys(["-q", "--quiet"], "quiet"),
    **dict.fromkeys(["-w", "--watch"], "watch"),
    **dict.fromkeys(["-f", "--follow"], "follow"),
    **dict.fromkeys(["-y", "--yes"], "yes"),
    "--no-input": "no_input",
}
# Legitimate command differences between single-Task and Group bulk actions.
_PAIR_DIFFERENCES = {
    ("cancel", "group cancel"): {"--group", "--supersede-attempt", "--yes", "--no-input"},
    ("retry", "group retry"): {"--group", "--quiet", "--supersede-attempt", "--yes", "--no-input"},
}


def _tree(parser):
    yield parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                yield from _tree(child)


def _violations(parser):
    findings = set()
    for node in _tree(parser):
        path = node.prog.split()[1:]
        text = node.format_help()
        if path and ("(Porcelain)" in text or "(Plumbing)" in text or "(Admin)" in text):
            findings.add(f"{node.prog}: heading")
        if path and path[0] in _EVERYDAY:
            prose = text.replace("--idempotency-key", "") if path in (["run"], ["clone"]) else text
            if _TIER3.search(prose):
                findings.add(f"{node.prog}: jargon")
        if path:
            for option in re.findall(r"--(?:expect-machine|runtime-root|machine-runtime-root|machine)(?![-\w])", text):
                findings.add(f"{node.prog}: {option}")
        if node.get_default("command_spec"):
            if not node.description or "Example: qexp " not in text:
                findings.add(f"{node.prog}: purpose/example")
        for flag, action in node._option_string_actions.items():
            if flag in _FLAGS:
                dest = _FLAGS[flag]
                kind = argparse._StoreAction if dest in {"project", "tail", "format"} else argparse._StoreTrueAction
                if action.dest != dest or type(action) is not kind:
                    findings.add(f"{node.prog}: {flag}")
            if re.search(r"-(seconds|days|ms)$", flag):
                findings.add(f"{node.prog}: {flag}")
        if path and (path[0] in {"agent", "gpus", "cpus"} or path == ["project", "list"]):
            if {"-p", "--project"} & node._option_string_actions.keys():
                findings.add(f"{node.prog}: ignored project")
    return findings


def test_parser_and_help_match_exact_allowlist():
    assert _violations(build_parser()) == APPENDIX_A_ALLOWLIST


def test_core_command_families_are_valid_unique_executable_leaves():
    root = build_parser()
    leaves: dict[tuple[str, ...], object] = {}
    for node in _tree(root):
        spec = node.get_default("command_spec")
        if spec is not None:
            leaves[tuple(node.prog.split()[1:])] = spec

    seen: set[tuple[str, ...]] = set()
    for family, commands in CORE_COMMAND_FAMILIES.items():
        assert commands, f"Core command family {family!r} must not be empty"
        for path in commands:
            assert path not in seen, f"Duplicate core command path: {' '.join(path)!r}"
            seen.add(path)
            assert path in leaves, f"Core command path not found in parser: {' '.join(path)!r}"
            spec = leaves[path]
            assert spec.audience is CommandAudience.NORMAL, f"Core command must be normal audience: {' '.join(path)!r}"


def _parity_violations(root):
    options = {node.prog[5:]: {f for f in node._option_string_actions if f.startswith("--")} for node in _tree(root)}
    return {pair for pair, allowed in _PAIR_DIFFERENCES.items() if options[pair[0]] ^ options[pair[1]] != allowed}


def test_operation_pairs_have_only_documented_differences():
    root = build_parser()
    assert not _parity_violations(root)
    retry = next(node for node in _tree(root) if node.prog == "qexp retry")
    retry.add_argument("--extra")
    assert _parity_violations(root) == {("retry", "group retry")}


def test_lint_detects_regressions_and_obsolete_exceptions():
    root = build_parser()
    ps = next(node for node in _tree(root) if node.prog == "qexp ps")
    ps.description = "Inspect the fencing journal. Everyday Commands (Porcelain)"
    ps._option_string_actions["--json"].dest = "quiet"
    findings = _violations(root)
    assert findings - APPENDIX_A_ALLOWLIST == {"qexp ps: heading", "qexp ps: jargon", "qexp ps: --json"}
    run = next(node for node in _tree(root) if node.prog == "qexp run")
    del run._option_string_actions["-n"]
    assert APPENDIX_A_ALLOWLIST - _violations(root) == {"qexp run: -n"}


@pytest.mark.parametrize(
    "args",
    [
        ["agent", "reservations", "--project", "x"],
        ["-p", "x", "cpus"],
        ["project", "-p", "x", "list"],
        ["cancel", "--queued"],
        ["retry", "--failed"],
        ["run", "--after", "x", "--", "true"],
        ["admin", "clean", "--older-than-days", "30"],
        ["project", "config", "set", "notifications"],
        ["ps", "--machine", "old"],
        ["run", "--offer-after-seconds", "10", "--", "true"],
        ["top"],
        ["notifications", "show"],
        ["resolve"],
        ["init", "--machine", "x"],
        ["status", "--verbose"],
        ["config", "show"],
        ["submit", "--", "true"],
        ["task", "show", "t1"],
        ["task", "cancel", "t1"],
        ["task", "retry", "t1"],
        ["task", "wait", "t1"],
        ["task", "log-read", "t1"],
        ["task", "attempts", "t1"],
        ["task", "attempt", "show", "t1", "1"],
        ["project", "binding"],
        ["admin", "ready", "inspect"],
        ["admin", "operation", "show", "op1"],
        ["admin", "machine", "retire", ".", "--machine", "m", "--plan"],
        ["admin", "recover", "p1"],
        ["admin", "recover-prelaunch", "t1", "--expected-target", "r.a"],
        ["agent", "config", "gpus", "show"],
        ["agent", "config", "cpu", "show"],
    ],
)
def test_retired_or_ignored_flags_exit_two(args):
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(args)
    assert error.value.code == 2


@pytest.mark.parametrize("args", [["--help-all"], ["help", "options"]])
def test_expert_option_reference(args, capsys):
    with pytest.raises(SystemExit) as result:
        build_parser().parse_args(args)
    assert result.value.code == 0
    help_text = capsys.readouterr().out
    assert all(option in help_text for option in ("--runtime-root", "--machine-runtime-root", "--expect-machine"))


def test_default_root_help_hides_expert_globals_and_groups_three_tiers(capsys):
    with pytest.raises(SystemExit) as result:
        build_parser().parse_args(["--help"])
    assert result.value.code == 0
    help_text = capsys.readouterr().out
    assert "schema-6" not in help_text
    for hidden in ("--runtime-root", "--machine-runtime-root", "--expect-machine"):
        assert hidden not in help_text
    for retired in ("(Porcelain)", "(Plumbing)", "(Admin)"):
        assert retired not in help_text
    for heading in ("Everyday Commands", "Management Commands", "Admin & Recovery Commands"):
        assert heading in help_text


@pytest.mark.parametrize(
    ("argv", "dest", "seconds"),
    [
        (["project", "config", "set", "lease", "--renew-interval", "1.5"], "renew_interval_seconds", 1.5),
        (["project", "config", "set", "progress", "--interval", "2h"], "interval_seconds", 7200),
        (["agent", "config", "idle-job", "set", "--idle-delay", "1d"], "idle_delay_seconds", 86400),
    ],
)
def test_duration_values_reach_handlers_in_seconds(argv, dest, seconds):
    assert getattr(build_parser().parse_args(argv), dest) == seconds


@pytest.mark.parametrize(
    ("command", "flags"),
    [
        (["agent", "config", "idle-job", "set"], ("--no-enabled", "--disable")),
    ],
)
def test_boolean_aliases_preserve_handler_input(command, flags):
    parser = build_parser()
    canonical, legacy = (parser.parse_args([*command, flag]) for flag in flags)
    assert vars(canonical) == vars(legacy)


def test_emitted_examples_and_next_hints_parse_cleanly():
    import shlex

    from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render

    parser = build_parser()
    for node in _tree(parser):
        if not node.get_default("command_spec"):
            continue
        text = node.format_help()
        match = re.search(r"^Example:\s+(qexp .+)$", text, flags=re.MULTILINE)
        assert match is not None, f"Missing Example in {node.prog}"
        argv = shlex.split(match.group(1))[1:]
        assert parser.parse_args(argv) is not None

    samples = [
        CliOutput(
            OutputKind.TASK_SHOW,
            {
                "task": {
                    "task_id": "task_abc",
                    "name": "train",
                    "group_name": None,
                    "depends_on_task_ids": [],
                    "spec": {"command": ["python", "train.py"], "requested_gpus": 1},
                    "placement": {"mode": "machines", "machines": ["gpu-1"]},
                    "scheduling": None,
                    "state": {"projection": "failed", "reason": "exit_nonzero"},
                    "control": {"cancellation_operation_id": None},
                    "attempt_control": {"current_attempt_id": "att-1"},
                },
                "attempts": [{"attempt": {"attempt_id": "att-1", "attempt_number": 1, "machine_name": "gpu-1"}}],
                "dependency_gate": {},
                "progress": {},
            },
            {"details": False, "project_root": "/tmp/proj"},
        ),
        CliOutput(
            OutputKind.TASK_SHOW,
            {
                "task": {
                    "task_id": "task_abc",
                    "name": "train",
                    "group_name": None,
                    "depends_on_task_ids": [],
                    "spec": {"command": ["python", "train.py"], "requested_gpus": 1},
                    "placement": {"mode": "machines", "machines": ["gpu-1"]},
                    "scheduling": {"queue_rank": 1, "paused": False, "paused_at": None, "gather": None},
                    "state": {"projection": "running", "reason": "running"},
                    "control": {"cancellation_operation_id": None},
                    "attempt_control": {"current_attempt_id": "att-1"},
                },
                "attempts": [{"attempt": {"attempt_id": "att-1", "attempt_number": 1, "machine_name": "gpu-1"}}],
                "dependency_gate": {},
                "progress": {},
            },
            {"details": True, "project_root": "/tmp/proj"},
        ),
        CliOutput(
            OutputKind.TASK_SHOW,
            {
                "task": {
                    "task_id": "task_abc",
                    "name": "train",
                    "group_name": None,
                    "depends_on_task_ids": [],
                    "spec": {"command": ["python", "train.py"], "requested_gpus": 1},
                    "placement": {"mode": "machines", "machines": ["gpu-1"]},
                    "scheduling": None,
                    "state": {"projection": "cancelled", "reason": "cancelled_by_user"},
                    "control": {"cancellation_operation_id": "op-c1"},
                    "attempt_control": {"current_attempt_id": "att-1"},
                },
                "attempts": [{"attempt": {"attempt_id": "att-1", "attempt_number": 1, "machine_name": "gpu-1"}}],
                "dependency_gate": {},
                "progress": {},
            },
            {"details": False, "project_root": "/tmp/proj"},
        ),
        CliOutput(
            OutputKind.TASK_ATTEMPTS,
            {
                "schema_version": 1,
                "task_id": "task_abc",
                "project_root": "/tmp/proj",
                "next_cursor": None,
                "total_observed": 1,
                "truncated": False,
                "items": [
                    {
                        "task_id": "task_abc",
                        "attempt_number": 1,
                        "attempt_id": "att-1",
                        "phase": "failed",
                        "machine_name": "gpu-1",
                        "lane": "gpu",
                        "assigned_gpus": [0],
                        "reservation_id": "r1",
                        "authority_mode": "holder_bound",
                        "current_fencing_token": 1,
                        "log_path": "/tmp/a.log",
                        "show_command": "qexp admin attempts task_abc 1 --project /tmp/proj",
                    }
                ],
            },
        ),
        CliOutput(
            OutputKind.PROJECT_BINDING,
            {
                "schema_version": 1,
                "machine_runtime_root": "/tmp/rt",
                "machine_name": "gpu-1",
                "runtime_id": "r" * 64,
                "project_id": "p1",
                "project_root": "/tmp/proj",
                "shared_root": "/tmp/proj/.qexp",
                "local_registry": {"machine_name": "gpu-1", "enabled": True},
                "local_inventory": {},
                "shared_registration": {"write_eligibility": "expired"},
                "convergence": {"status": "expired", "write_eligible": False, "reasons": []},
            },
        ),
        CliOutput(
            OutputKind.QUEUE,
            {
                "schema_version": 1,
                "scheduling_model": "ranked_queue_v1",
                "active_features": [],
                "project": {"path": "/tmp/my proj", "project_id": "p1", "source": "explicit"},
                "observed_at": "2026-12-13T01:45:00Z",
                "filters": {"worker": None, "group": None},
                "completeness": "complete",
                "observation_budget": {
                    "file_reads_consumed": 4,
                    "task_hydrations_consumed": 1,
                    "bytes_consumed": 512,
                    "elapsed_ms": 2,
                    "exhausted_reason": None,
                    "has_more_machines": False,
                },
                "summary": {
                    "machine_count": 1,
                    "stale_machine_count": 0,
                    "visible_gpus": 4,
                    "reserved_visible_gpus": 2,
                    "draining_gpus": 0,
                    "unreserved_gpus": 2,
                    "unknown_gpus": 0,
                    "queued_tasks": 1,
                    "dependency_waiting_tasks": 0,
                },
                "machines": [],
                "shared_pools": [],
                "dependency_waiting": [],
                "cpu_waiting": [],
                "next_actions": ["qexp why wt70v0tg7w1c -p '/tmp/my proj'"],
            },
        ),
    ]
    for sample in samples:
        rendered = render(sample, "human")
        next_lines = re.findall(r"^(?:Next|Continue with):\s+(.+)$", rendered, flags=re.MULTILINE)
        assert next_lines
        for line in next_lines:
            # Handle `Next: qexp ... | qexp ...` or `Next: cmd1, cmd2`
            for part in re.split(r"\s+(?:or|\|)\s+", line):
                part = part.strip()
                if part.startswith("qexp "):
                    parser.parse_args(shlex.split(part)[1:])
