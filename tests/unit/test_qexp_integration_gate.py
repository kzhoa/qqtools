from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from scripts import qexp_integration_gate


def _phase(name: str, status: str = "passed") -> dict[str, object]:
    return {"name": name, "status": status, "exit_code": 0 if status == "passed" else 1}


def _write_phase_evidence(report_dir: Path, name: str) -> None:
    nodeid = (
        qexp_integration_gate.REQUIRED_EPOCH_IO_BENCHMARK_NODEID
        if name == "epoch_io"
        else "tests/test_example.py::test_example"
    )
    (report_dir / f"{name}-junit.xml").write_text(
        '<testsuites><testsuite tests="1"><testcase name="test_example" /></testsuite></testsuites>\n',
        encoding="utf-8",
    )
    (report_dir / f"{name}-collection.txt").write_text(f"{nodeid}\n", encoding="utf-8")
    (report_dir / f"{name}-timing.json").write_text(
        json.dumps(
            {
                "exit_code": 0,
                "duration_seconds": 0.1,
                "has_skipped": False,
                "reports": [{"nodeid": nodeid, "when": "call", "outcome": "passed"}],
            }
        ),
        encoding="utf-8",
    )


def test_report_dir_removes_stale_gate_outputs_but_preserves_unowned_files(tmp_path: Path) -> None:
    (tmp_path / "ordinary-junit.xml").write_text("stale", encoding="utf-8")
    (tmp_path / "epoch_io-timing.json").write_text("stale", encoding="utf-8")
    (tmp_path / "lifecycle-stderr.log").write_text("stale", encoding="utf-8")
    (tmp_path / "summary.json").write_text("stale", encoding="utf-8")
    unrelated = tmp_path / "keep.txt"
    unrelated.write_text("keep", encoding="utf-8")

    assert qexp_integration_gate._report_dir(tmp_path) == tmp_path

    assert sorted(path.name for path in tmp_path.iterdir()) == ["keep.txt"]


def test_gate_runs_all_phases_and_writes_distinct_reports(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[str, list[str], Path, float]] = []

    def run_phase(name, command, report_dir, deadline):
        calls.append((name, command, report_dir, deadline))
        _write_phase_evidence(report_dir, name)
        return _phase(name)

    monkeypatch.setattr(qexp_integration_gate, "ensure_minimal_qexp_environment", lambda: None)
    monkeypatch.setattr(qexp_integration_gate, "_run_phase", run_phase)

    assert qexp_integration_gate.main(["--report-dir", str(tmp_path), "--durations=10"]) == 0

    assert [call[0] for call in calls] == ["ordinary", "epoch_io", "lifecycle"]
    assert calls[0][3] == calls[1][3] == calls[2][3]
    commands = [call[1] for call in calls]
    assert "--ignore=tests/integration/qexp/isolation/test_epoch_io.py" in commands[0]
    assert any("ordinary-junit.xml" in argument for argument in commands[0])
    assert any("epoch_io-junit.xml" in argument for argument in commands[1])
    assert commands[1][-2:] == ["-n", "0"] and "--dist" not in commands[1]
    assert any("lifecycle-junit.xml" in argument for argument in commands[2])
    assert all("--durations=10" in command for command in commands)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "passed"
    assert summary["budget_seconds"] == 600.0
    assert summary["hard_timeout_seconds"] == 1200.0


def test_epoch_io_phase_enforces_serial_execution_against_forwarded_xdist_args(tmp_path: Path) -> None:
    parsed = qexp_integration_gate._parse_args(
        [
            "--report-dir",
            str(tmp_path),
            "--numprocesses=2",
            "--numprocesses",
            "3",
            "-n2",
            "-n",
            "4",
            "--dist=load",
            "--dist",
            "worksteal",
            "--durations=10",
        ]
    )
    assert parsed.pytest_args == [
        "--numprocesses=2",
        "--numprocesses",
        "3",
        "-n2",
        "-n",
        "4",
        "--dist=load",
        "--dist",
        "worksteal",
        "--durations=10",
    ]
    phases = dict(qexp_integration_gate._phase_commands(parsed.pytest_args, tmp_path))
    epoch_cmd = phases["epoch_io"]
    assert "--durations=10" in epoch_cmd
    assert epoch_cmd[-2:] == ["-n", "0"]
    assert epoch_cmd.count("-n") == 1
    assert all(
        arg not in {"--numprocesses=2", "--numprocesses", "3", "-n2", "4", "--dist=load", "--dist", "worksteal"}
        for arg in epoch_cmd
    )

    parsed_with_sep = qexp_integration_gate._parse_args(
        ["--report-dir", str(tmp_path), "-n", "4", "--durations=10", "--"]
    )
    assert parsed_with_sep.pytest_args == ["-n", "4", "--durations=10", "--"]
    epoch_sep_cmd = dict(qexp_integration_gate._phase_commands(parsed_with_sep.pytest_args, tmp_path))["epoch_io"]
    assert epoch_sep_cmd[-4:] == ["--durations=10", "-n", "0", "--"]
    assert "4" not in epoch_sep_cmd


def test_epoch_io_evidence_rejects_missing_mandatory_benchmark(tmp_path: Path) -> None:
    other = "tests/integration/qexp/isolation/test_epoch_io.py::test_epoch_io_isolated_import_leaf"
    (tmp_path / "epoch_io-junit.xml").write_text(
        '<testsuites><testsuite tests="1"><testcase name="test_epoch_io_isolated_import_leaf" /></testsuite></testsuites>\n',
        encoding="utf-8",
    )
    (tmp_path / "epoch_io-collection.txt").write_text(f"{other}\n", encoding="utf-8")
    (tmp_path / "epoch_io-timing.json").write_text(
        json.dumps(
            {
                "exit_code": 0,
                "duration_seconds": 0.1,
                "has_skipped": False,
                "reports": [{"nodeid": other, "when": "call", "outcome": "passed"}],
            }
        ),
        encoding="utf-8",
    )
    errors = qexp_integration_gate._phase_evidence_errors("epoch_io", tmp_path)
    assert any(
        "collection manifest" in err and "test_epoch_io_cold_start_wall_time_under_105ms" in err for err in errors
    )
    assert any("call report" in err and "test_epoch_io_cold_start_wall_time_under_105ms" in err for err in errors)


def test_gate_preserves_failed_phase_even_when_later_phase_passes(tmp_path: Path, monkeypatch) -> None:
    results = iter((_phase("ordinary", "failed"), _phase("epoch_io"), _phase("lifecycle")))
    monkeypatch.setattr(qexp_integration_gate, "ensure_minimal_qexp_environment", lambda: None)
    monkeypatch.setattr(qexp_integration_gate, "_run_phase", lambda *_args: next(results))

    assert qexp_integration_gate.main(["--report-dir", str(tmp_path)]) == 1

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "test_failed"
    assert [phase["name"] for phase in summary["phases"]] == ["ordinary", "epoch_io", "lifecycle"]


def test_gate_prints_bounded_failed_phase_log_tails(tmp_path: Path, monkeypatch, capsys) -> None:
    results = iter((_phase("ordinary", "failed"), _phase("epoch_io"), _phase("lifecycle")))

    def run_phase(name, *_args):
        if name == "ordinary":
            (tmp_path / "ordinary-stdout.log").write_text(
                "discarded\n" + "x" * qexp_integration_gate.FAILURE_LOG_TAIL_BYTES + "\nfailed-test\n",
                encoding="utf-8",
            )
            (tmp_path / "ordinary-stderr.log").write_text("traceback\n", encoding="utf-8")
        return next(results)

    monkeypatch.setattr(qexp_integration_gate, "ensure_minimal_qexp_environment", lambda: None)
    monkeypatch.setattr(qexp_integration_gate, "_run_phase", run_phase)

    assert qexp_integration_gate.main(["--report-dir", str(tmp_path)]) == 1

    diagnostic = capsys.readouterr().err
    assert "discarded" not in diagnostic
    assert "failed-test" in diagnostic
    assert "traceback" in diagnostic


def test_gate_completes_all_phases_before_rejecting_soft_budget(tmp_path: Path, monkeypatch, capsys) -> None:
    times = iter((0.0, 2.0))
    calls: list[str] = []
    monkeypatch.setattr(qexp_integration_gate.time, "monotonic", lambda: next(times))

    def run_phase(name, *_args):
        calls.append(name)
        _write_phase_evidence(tmp_path, name)
        return _phase(name)

    monkeypatch.setattr(qexp_integration_gate, "ensure_minimal_qexp_environment", lambda: None)
    monkeypatch.setattr(qexp_integration_gate, "_run_phase", run_phase)

    assert qexp_integration_gate.main(["--budget-seconds", "1", "--report-dir", str(tmp_path)]) == 1
    assert calls == ["ordinary", "epoch_io", "lifecycle"]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "budget_exceeded"
    assert summary["budget_overrun_seconds"] == 1.0
    assert "qexp integration gate budget_exceeded" in capsys.readouterr().err


def test_gate_stops_after_hard_timeout(tmp_path: Path, monkeypatch) -> None:
    results = iter((_phase("ordinary", "hard_timeout"), _phase("epoch_io"), _phase("lifecycle")))
    monkeypatch.setattr(qexp_integration_gate, "ensure_minimal_qexp_environment", lambda: None)
    monkeypatch.setattr(qexp_integration_gate, "_run_phase", lambda *_args: next(results))

    assert qexp_integration_gate.main(["--report-dir", str(tmp_path)]) == 1

    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "hard_timeout"
    assert [phase["name"] for phase in summary["phases"]] == ["ordinary"]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--budget-seconds", "nan"], "finite and positive"),
        (["--budget-seconds", "10", "--hard-timeout-seconds", "10"], "must be greater"),
        (["--hard-timeout-seconds", "inf"], "must be greater"),
    ],
)
def test_gate_rejects_invalid_time_limits(arguments: list[str], message: str) -> None:
    with pytest.raises(SystemExit, match=message):
        qexp_integration_gate.main(arguments)


def test_ensure_minimal_qexp_environment_succeeds_when_rich_is_absent(monkeypatch) -> None:
    monkeypatch.setattr(qexp_integration_gate.importlib.util, "find_spec", lambda name: None)

    assert qexp_integration_gate.ensure_minimal_qexp_environment() is None


def test_ensure_minimal_qexp_environment_fails_closed_when_rich_is_importable(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        qexp_integration_gate.importlib.util,
        "find_spec",
        lambda name: object() if name == "rich" else None,
    )

    with pytest.raises(SystemExit) as exc_info:
        qexp_integration_gate.ensure_minimal_qexp_environment()

    assert exc_info.value.code == 1
    assert "rich" in capsys.readouterr().err


def test_gate_main_fails_closed_before_creating_reports_when_rich_is_importable(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    report_dir = tmp_path / "reports"
    monkeypatch.setattr(
        qexp_integration_gate.importlib.util,
        "find_spec",
        lambda name: object() if name == "rich" else None,
    )
    monkeypatch.setattr(
        qexp_integration_gate,
        "_run_phase",
        lambda *_args: pytest.fail("phases must not start when rich is importable"),
    )

    with pytest.raises(SystemExit) as exc_info:
        qexp_integration_gate.main(["--report-dir", str(report_dir)])

    assert exc_info.value.code == 1
    assert "rich" in capsys.readouterr().err
    assert not report_dir.exists()


def test_gate_check_minimal_env_validates_without_running_phases_and_rejects_extra_args(monkeypatch) -> None:
    monkeypatch.setattr(qexp_integration_gate.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(
        qexp_integration_gate,
        "_run_phase",
        lambda *_args: pytest.fail("phases must not run during --check-minimal-env"),
    )

    assert qexp_integration_gate.main(["--check-minimal-env"]) == 0

    for invalid_argv in (
        ["--check-minimal-env", "-k", "li01"],
        ["--budget-seconds", "600", "--check-minimal-env"],
    ):
        with pytest.raises(SystemExit, match="must be invoked alone without other arguments"):
            qexp_integration_gate.main(invalid_argv)


def test_run_phase_rejects_success_without_complete_evidence(tmp_path: Path) -> None:
    result = qexp_integration_gate._run_phase(
        "ordinary",
        [sys.executable, "-c", "pass"],
        tmp_path,
        time.monotonic() + 10,
    )

    assert result["status"] == "evidence_failed"
    assert len(result["evidence_errors"]) == 3


@pytest.mark.parametrize("junit", ["<testsuites />", "<not-junit><testcase /></not-junit>"])
def test_run_phase_rejects_empty_or_non_junit_xml(tmp_path: Path, junit: str) -> None:
    _write_phase_evidence(tmp_path, "ordinary")
    (tmp_path / "ordinary-junit.xml").write_text(junit, encoding="utf-8")

    result = qexp_integration_gate._run_phase(
        "ordinary",
        [sys.executable, "-c", "pass"],
        tmp_path,
        time.monotonic() + 10,
    )

    assert result["status"] == "evidence_failed"
    assert result["evidence_errors"] == [f"incomplete JUnit report {tmp_path / 'ordinary-junit.xml'}"]


def test_run_phase_hard_timeout_kills_sigterm_ignoring_descendant(tmp_path: Path) -> None:
    pid_path = tmp_path / "child.pid"
    child_code = (
        "import os,signal,sys,time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
        "time.sleep(60)\n"
    )
    leader_code = (
        "import subprocess,sys,time\n"
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}, sys.argv[1]])\n"
        "while True: time.sleep(0.1)\n"
    )

    result = qexp_integration_gate._run_phase(
        "ordinary",
        [sys.executable, "-c", leader_code, str(pid_path)],
        tmp_path,
        time.monotonic() + 1,
    )

    assert result["status"] == "hard_timeout"
    child_pid = int(pid_path.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        stat_path = Path(f"/proc/{child_pid}/stat")
        try:
            stat_text = stat_path.read_text(encoding="utf-8")
        except (FileNotFoundError, ProcessLookupError):
            break
        if stat_text.split()[2] == "Z":
            break
        time.sleep(0.01)
    else:
        os.kill(child_pid, 9)
        pytest.fail(f"hard-timeout descendant {child_pid} remained alive")


def test_run_phase_rejects_skipped_tests_and_reports_nodeids(tmp_path: Path, capsys) -> None:
    _write_phase_evidence(tmp_path, "ordinary")
    (tmp_path / "ordinary-timing.json").write_text(
        json.dumps(
            {
                "exit_code": 0,
                "has_skipped": True,
                "reports": [
                    {"nodeid": "tests/integration/qexp/test_example.py::test_ok", "outcome": "passed"},
                    {"nodeid": "tests/integration/qexp/test_example.py::test_skip_a", "outcome": "skipped"},
                    {"nodeid": "tests/integration/qexp/test_example.py::test_skip_a", "outcome": "skipped"},
                    {"nodeid": "tests/integration/qexp/test_example.py::test_skip_b", "outcome": "skipped"},
                ],
            }
        ),
        encoding="utf-8",
    )

    result = qexp_integration_gate._run_phase(
        "ordinary",
        [sys.executable, "-c", "pass"],
        tmp_path,
        time.monotonic() + 10,
    )

    assert result["status"] == "evidence_failed"
    assert result["evidence_errors"] == [
        "skipped test reports are forbidden in qexp integration gate (2): "
        "tests/integration/qexp/test_example.py::test_skip_a, "
        "tests/integration/qexp/test_example.py::test_skip_b"
    ]

    qexp_integration_gate._print_failure_log_tails([result], tmp_path)
    err = capsys.readouterr().err
    assert "--- qexp ordinary evidence errors ---" in err
    assert "tests/integration/qexp/test_example.py::test_skip_a" in err
    assert "tests/integration/qexp/test_example.py::test_skip_b" in err
