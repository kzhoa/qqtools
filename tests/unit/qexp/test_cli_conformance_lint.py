"""Executable grammar and default-help contracts for the public qexp command tree."""

import argparse
import re

import pytest

from qqtools.plugins.qexp.cli.parser import build_parser

# Established short aliases and required setup names, documented in Appendix A.
APPENDIX_A_ALLOWLIST = frozenset(
    {
        "qexp run: -f",
        "qexp submit: -f",
        "qexp run: -n",
        "qexp submit: -n",
        "qexp init: --machine",
        "qexp up: --machine",
        "qexp project register: --machine",
        "qexp admin takeover: --machine",
        "qexp admin machine retire: --machine",
    }
)
_PORCELAIN = set(
    "ps history top run logs attach show why cancel retry wait gpus cpus notify use up down doctor".split()
)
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
# Legitimate surface-specific options on commands which share a Task operation.
_PAIR_DIFFERENCES = {
    **{(f"notify {action}", f"notifications {action}"): {"--no-input"} for action in ("setup", "show", "test")},
    ("run", "submit"): {"--cpu", "--no-input"},
    ("show", "task show"): {"--watch", "--interval", "--observer-attempt-id", "--no-input"},
    ("cancel", "group cancel"): {"--yes", "--no-input"},
    ("retry", "group retry"): {"--yes", "--no-input"},
    ("gpus", "agent config gpus show"): {"--details", "--no-input"},
    ("gpus", "agent config gpus set"): {"--details", "--no-input", "--none", "--visible", "--expected-revision"},
    ("gpus", "agent config gpus reset"): {"--details", "--no-input", "--expected-revision"},
    ("cpus", "agent config cpu show"): {"--details", "--no-input"},
    ("cpus", "agent config cpu set"): {"--details", "--no-input", "--capacity"},
    **{
        (f"notify {verb}", "notifications set"): {
            "--disabled",
            "--no-enabled",
            "--enabled",
            "--no-input",
            "--secret-env",
            "--timeout",
            "--unsigned",
            "--webhook-env",
            "--webhook-stdin",
        }
        for verb in ("enable", "disable")
    },
    ("cancel", "task cancel"): {"--all", "--yes", "--no-input"},
    ("retry", "task retry"): {"--quiet", "--supersede-attempt", "--yes", "--no-input"},
    ("wait", "task wait"): {"--group", "--interval", "--no-input"},
    ("logs", "task log-read"): {
        "--follow",
        "--interval",
        "--no-input",
        "--tail",
        "--offset",
        "--bytes",
        "--format",
        "--json",
    },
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
        if path and ("(Porcelain)" in text or "(Plumbing)" in text):
            findings.add(f"{node.prog}: heading")
        if path and path[0] in _PORCELAIN:
            prose = re.sub(r"^Plumbing: [^\n]+$", "", text, flags=re.MULTILINE)
            if _TIER3.search(prose):
                findings.add(f"{node.prog}: jargon")
            if node.get_default("command_spec") and "Plumbing: " not in text:
                findings.add(f"{node.prog}: missing equivalent")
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
        if path and (path[0] in {"agent", "gpus", "cpus", "init"} or path == ["project", "list"]):
            if {"-p", "--project"} & node._option_string_actions.keys():
                findings.add(f"{node.prog}: ignored project")
    return findings


def test_parser_and_help_match_exact_allowlist():
    assert _violations(build_parser()) == APPENDIX_A_ALLOWLIST


def _parity_violations(root):
    options = {node.prog[5:]: {f for f in node._option_string_actions if f.startswith("--")} for node in _tree(root)}
    return {pair for pair, allowed in _PAIR_DIFFERENCES.items() if options[pair[0]] ^ options[pair[1]] != allowed}


def test_operation_pairs_have_only_documented_differences():
    root = build_parser()
    assert not _parity_violations(root)
    cpu = next(node for node in _tree(root) if node.prog == "qexp agent config cpu set")
    cpu.add_argument("--extra")
    assert _parity_violations(root) == {("cpus", "agent config cpu set")}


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
        ["config", "set", "notifications"],
        ["ps", "--machine", "old"],
        ["submit", "--offer-after-seconds", "10", "--", "true"],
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
    for heading in ("(Porcelain)", "(Plumbing)", "(Admin)"):
        assert heading in help_text


@pytest.mark.parametrize(
    ("argv", "dest", "seconds"),
    [
        (["run", "--offer-after", "3m", "--", "true"], "offer_after_seconds", 180),
        (["config", "set", "lease", "--renew-interval", "1.5"], "renew_interval_seconds", 1.5),
        (["config", "set", "progress", "--interval", "2h"], "interval_seconds", 7200),
        (["agent", "config", "idle-job", "set", "--idle-delay", "1d"], "idle_delay_seconds", 86400),
    ],
)
def test_duration_values_reach_handlers_in_seconds(argv, dest, seconds):
    assert getattr(build_parser().parse_args(argv), dest) == seconds


@pytest.mark.parametrize(
    ("command", "flags"),
    [
        (["agent", "config", "idle-job", "set"], ("--no-enabled", "--disable")),
        (["notifications", "set"], ("--no-enabled", "--disabled")),
        (["config", "set", "progress"], ("--no-enabled", "--disabled")),
    ],
)
def test_boolean_aliases_preserve_handler_input(command, flags):
    parser = build_parser()
    canonical, legacy = (parser.parse_args([*command, flag]) for flag in flags)
    assert vars(canonical) == vars(legacy)
