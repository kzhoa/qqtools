"""Run qexp integration phases (parallel ordinary, serial epoch_io, lifecycle) with a soft budget and hard timeout."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ci.test_workers import resolve_worker_count, xdist_args  # noqa: E402

DEFAULT_BUDGET_SECONDS = 600.0
DEFAULT_HARD_TIMEOUT_SECONDS = 1200.0
REPORT_ENV = "QEXP_GATE_REPORT_DIR"
FAILURE_LOG_TAIL_BYTES = 40_000


FORBIDDEN_MINIMAL_MODULES = (
    "rich",
    "torch",
    "scipy",
    "numpy",
    "sklearn",
    "lmdb",
    "prompt_toolkit",
    "tqdm",
    "triton",
)
FORBIDDEN_MINIMAL_DIST_NAMES = frozenset({"qqtools", "rich", "torch", "triton"})
FORBIDDEN_MINIMAL_DIST_PREFIXES = ("nvidia-", "cuda-")


def ensure_minimal_qexp_environment() -> None:
    """Fail closed if optional rich is importable in a minimal qexp environment."""
    if importlib.util.find_spec("rich") is not None:
        print(
            "qexp minimal integration environment forbids optional dependency 'rich'; "
            "run inside the isolated qexp-integration or qexp-shard tox environment.",
            file=sys.stderr,
        )
        raise SystemExit(1)


def ensure_minimal_qexp_unit_environment() -> None:
    """Fail closed if forbidden non-minimal modules are importable in the qexp-unit environment."""
    present = [name for name in FORBIDDEN_MINIMAL_MODULES if importlib.util.find_spec(name) is not None]
    if present:
        formatted = ", ".join(repr(name) for name in present)
        print(
            f"qexp minimal unit environment forbids non-minimal dependencies ({formatted}); "
            "run inside the isolated qexp-unit tox environment.",
            file=sys.stderr,
        )
        raise SystemExit(1)


def _normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def ensure_minimal_qexp_distributions() -> None:
    """Fail closed if forbidden distributions (including installed qqtools metadata) exist outside repo src."""
    source_paths = {
        os.path.realpath(REPO_ROOT),
        os.path.realpath(REPO_ROOT / "src"),
    }
    search_paths = [entry for entry in sys.path if entry and os.path.realpath(entry) not in source_paths]
    forbidden: list[str] = []
    for dist in importlib.metadata.distributions(path=search_paths):
        raw_name = dist.metadata.get("Name") if dist.metadata is not None else None
        if not raw_name:
            continue
        normalized = _normalize_dist_name(raw_name)
        if normalized in FORBIDDEN_MINIMAL_DIST_NAMES or normalized.startswith(FORBIDDEN_MINIMAL_DIST_PREFIXES):
            forbidden.append(normalized)
    if forbidden:
        formatted = ", ".join(repr(name) for name in sorted(set(forbidden)))
        print(
            f"qexp minimal environment forbids installed distributions ({formatted}); "
            "source imports must come from PYTHONPATH=src without installed package metadata.",
            file=sys.stderr,
        )
        raise SystemExit(1)


_GATE_FLAG_OPTIONS = frozenset({"--check-minimal-env", "--check-minimal-unit-env", "-h", "--help"})
_GATE_VALUE_OPTIONS = frozenset({"--budget-seconds", "--hard-timeout-seconds", "--report-dir"})


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-minimal-env", action="store_true")
    parser.add_argument("--check-minimal-unit-env", action="store_true")
    parser.add_argument("--budget-seconds", type=float, default=DEFAULT_BUDGET_SECONDS)
    parser.add_argument("--hard-timeout-seconds", type=float, default=DEFAULT_HARD_TIMEOUT_SECONDS)
    parser.add_argument("--report-dir", type=Path, default=None)

    gate_argv: list[str] = []
    pytest_args: list[str] = []
    idx = 0
    while idx < len(argv):
        arg = argv[idx]
        if arg == "--":
            pytest_args.extend(argv[idx:])
            break
        if arg in _GATE_FLAG_OPTIONS:
            gate_argv.append(arg)
            idx += 1
            continue
        if arg in _GATE_VALUE_OPTIONS:
            gate_argv.append(arg)
            if idx + 1 < len(argv):
                gate_argv.append(argv[idx + 1])
                idx += 2
            else:
                idx += 1
            continue
        if any(arg.startswith(f"{opt}=") for opt in _GATE_VALUE_OPTIONS):
            gate_argv.append(arg)
            idx += 1
            continue
        pytest_args.append(arg)
        idx += 1

    args = parser.parse_args(gate_argv)
    args.pytest_args = pytest_args
    return args


def _report_dir(value: Path | None) -> Path:
    directory = value or Path(os.environ.get(REPORT_ENV, "qexp-gate-reports"))
    directory.mkdir(parents=True, exist_ok=True)
    for name in (
        "ordinary-junit.xml",
        "ordinary-stdout.log",
        "ordinary-stderr.log",
        "ordinary-collection.txt",
        "ordinary-timing.json",
        "epoch_io-junit.xml",
        "epoch_io-stdout.log",
        "epoch_io-stderr.log",
        "epoch_io-collection.txt",
        "epoch_io-timing.json",
        "lifecycle-junit.xml",
        "lifecycle-stdout.log",
        "lifecycle-stderr.log",
        "lifecycle-collection.txt",
        "lifecycle-timing.json",
        "summary.json",
    ):
        path = directory / name
        if path.is_file():
            path.unlink()
    return directory


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _print_failure_log_tails(phases: list[dict[str, object]], report_dir: Path) -> None:
    """Expose bounded pytest diagnostics when CI cannot retain report files."""

    for phase in phases:
        if phase.get("status") == "passed":
            continue
        name = phase.get("name")
        if not isinstance(name, str):
            continue
        evidence_errors = phase.get("evidence_errors")
        if isinstance(evidence_errors, list) and evidence_errors:
            print(f"--- qexp {name} evidence errors ---", file=sys.stderr)
            for error in evidence_errors:
                print(f"  - {error}", file=sys.stderr)
        for stream in ("stdout", "stderr"):
            path = report_dir / f"{name}-{stream}.log"
            try:
                with path.open("rb") as handle:
                    handle.seek(0, os.SEEK_END)
                    size = handle.tell()
                    handle.seek(max(0, size - FAILURE_LOG_TAIL_BYTES))
                    content = handle.read(FAILURE_LOG_TAIL_BYTES).decode("utf-8", errors="replace")
            except OSError as exc:
                print(f"--- qexp {name} {stream} unavailable: {exc} ---", file=sys.stderr)
                continue
            print(f"--- qexp {name} {stream} tail ---", file=sys.stderr)
            print(content, file=sys.stderr, end="" if content.endswith("\n") else "\n")


REQUIRED_EPOCH_IO_BENCHMARK_NODEID = (
    "tests/integration/qexp/isolation/test_epoch_io.py::test_epoch_io_cold_start_wall_time_under_105ms"
)


def _epoch_io_serial_args(extra: list[str]) -> list[str]:
    """Strip forwarded xdist flags before ``--`` and enforce ``-n 0`` before any ``--`` separator."""
    if "--" in extra:
        sep_idx = extra.index("--")
        before_sep = extra[:sep_idx]
        sep_and_after = extra[sep_idx:]
    else:
        before_sep = extra
        sep_and_after = []

    cleaned: list[str] = []
    idx = 0
    while idx < len(before_sep):
        arg = before_sep[idx]
        if arg in {"-n", "--numprocesses", "--dist"}:
            idx += 2
            continue
        if arg.startswith(("--numprocesses=", "--dist=")) or (arg.startswith("-n") and len(arg) > 2):
            idx += 1
            continue
        cleaned.append(arg)
        idx += 1
    return [*cleaned, "-n", "0", *sep_and_after]


def _phase_evidence_errors(name: str, report_dir: Path) -> list[str]:
    errors: list[str] = []
    junit_path = report_dir / f"{name}-junit.xml"
    collection_path = report_dir / f"{name}-collection.txt"
    timing_path = report_dir / f"{name}-timing.json"
    try:
        junit_root = ET.parse(junit_path).getroot()
        root_tag = junit_root.tag.rpartition("}")[2]
        has_testcase = any(element.tag.rpartition("}")[2] == "testcase" for element in junit_root.iter())
        if root_tag not in {"testsuite", "testsuites"} or not has_testcase:
            errors.append(f"incomplete JUnit report {junit_path}")
    except (ET.ParseError, OSError) as exc:
        errors.append(f"invalid JUnit report {junit_path}: {exc}")
    collection_nodeids: set[str] = set()
    try:
        collection_lines = [
            line.strip() for line in collection_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        if not collection_lines:
            errors.append(f"empty collection manifest {collection_path}")
        else:
            collection_nodeids = set(collection_lines)
    except OSError as exc:
        errors.append(f"invalid collection manifest {collection_path}: {exc}")
    try:
        timing = json.loads(timing_path.read_text(encoding="utf-8"))
        if not isinstance(timing, dict):
            errors.append(f"incomplete timing report {timing_path}")
        else:
            reports = timing.get("reports")
            skipped_nodeids: list[str] = []
            passed_call_nodeids: set[str] = set()
            if isinstance(reports, list):
                seen_skipped: set[str] = set()
                for entry in reports:
                    if not isinstance(entry, dict):
                        continue
                    nodeid = entry.get("nodeid")
                    outcome = entry.get("outcome")
                    if outcome == "skipped":
                        if isinstance(nodeid, str) and nodeid not in seen_skipped:
                            seen_skipped.add(nodeid)
                            skipped_nodeids.append(nodeid)
                    elif isinstance(nodeid, str) and entry.get("when") == "call" and outcome == "passed":
                        passed_call_nodeids.add(nodeid)
            if timing.get("has_skipped") or skipped_nodeids:
                if skipped_nodeids:
                    preview = ", ".join(skipped_nodeids[:10])
                    suffix = f" (+{len(skipped_nodeids) - 10} more)" if len(skipped_nodeids) > 10 else ""
                    errors.append(
                        f"skipped test reports are forbidden in qexp integration gate ({len(skipped_nodeids)}): "
                        f"{preview}{suffix}"
                    )
                else:
                    errors.append(f"skipped test reports are forbidden in qexp integration gate ({timing_path})")
            if timing.get("exit_code") != 0 or not reports:
                errors.append(f"incomplete timing report {timing_path}")
            if name == "epoch_io":
                if REQUIRED_EPOCH_IO_BENCHMARK_NODEID not in collection_nodeids:
                    errors.append(
                        f"missing mandatory epoch_io benchmark in collection manifest: {REQUIRED_EPOCH_IO_BENCHMARK_NODEID}"
                    )
                if REQUIRED_EPOCH_IO_BENCHMARK_NODEID not in passed_call_nodeids:
                    errors.append(
                        f"missing passed call report for mandatory epoch_io benchmark: {REQUIRED_EPOCH_IO_BENCHMARK_NODEID}"
                    )
    except (json.JSONDecodeError, OSError) as exc:
        errors.append(f"invalid timing report {timing_path}: {exc}")
    return errors


def _terminate_process_group(process: subprocess.Popen[str]) -> None:
    """Terminate and reap a detached process group while shielded from repeated SIGINT/SIGTERM."""
    saved_handlers: dict[int, object] = {}
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            saved_handlers[sig] = signal.signal(sig, signal.SIG_IGN)
    try:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            if process.poll() is None:
                process.wait()
            return
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if process.poll() is None:
            process.wait()
    finally:
        for sig, prev in saved_handlers.items():
            signal.signal(sig, prev)


def _phase_commands(extra: list[str], report_dir: Path) -> list[tuple[str, list[str]]]:
    ordinary_workers = resolve_worker_count(cap=4)
    lifecycle_workers = resolve_worker_count(cap=4)
    ordinary = [
        sys.executable,
        "-m",
        "pytest",
        "tests/integration/qexp",
        "-q",
        "--ignore=tests/integration/qexp/test_agent_lifecycle_independence.py",
        "--ignore=tests/integration/qexp/isolation/test_epoch_io.py",
        *xdist_args(ordinary_workers, dist="load"),
        f"--junitxml={report_dir / 'ordinary-junit.xml'}",
        f"--qexp-collection-manifest={report_dir / 'ordinary-collection.txt'}",
        f"--qexp-timing-json={report_dir / 'ordinary-timing.json'}",
        *extra,
    ]
    epoch_io = [
        sys.executable,
        "-m",
        "pytest",
        "tests/integration/qexp/isolation/test_epoch_io.py",
        "-q",
        f"--junitxml={report_dir / 'epoch_io-junit.xml'}",
        f"--qexp-collection-manifest={report_dir / 'epoch_io-collection.txt'}",
        f"--qexp-timing-json={report_dir / 'epoch_io-timing.json'}",
        *_epoch_io_serial_args(extra),
    ]
    lifecycle = [
        sys.executable,
        "-m",
        "pytest",
        "--lifecycle-gate=full",
        "tests/integration/qexp/test_agent_lifecycle_independence.py",
        *xdist_args(lifecycle_workers, dist="load"),
        "-q",
        f"--junitxml={report_dir / 'lifecycle-junit.xml'}",
        f"--qexp-collection-manifest={report_dir / 'lifecycle-collection.txt'}",
        f"--qexp-timing-json={report_dir / 'lifecycle-timing.json'}",
        *extra,
    ]
    return [("ordinary", ordinary), ("epoch_io", epoch_io), ("lifecycle", lifecycle)]


def _run_phase(
    name: str,
    command: list[str],
    report_dir: Path,
    hard_deadline: float,
) -> dict[str, object]:
    started = time.monotonic()
    stdout_path = report_dir / f"{name}-stdout.log"
    stderr_path = report_dir / f"{name}-stderr.log"
    result: dict[str, object] = {"name": name, "command": command, "started_at": started}
    previous_handlers: dict[int, object] = {}
    pending_signals: list[int] = []
    raise_on_signal = False
    try:
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:

                def _signal_handler(signum: int, _frame: object) -> None:
                    pending_signals.append(signum)
                    if raise_on_signal:
                        if signum == getattr(signal, "SIGINT", -1):
                            raise KeyboardInterrupt
                        raise SystemExit(128 + signum)

                previous_handlers[sig] = signal.signal(sig, _signal_handler)

        with (
            stdout_path.open("w", encoding="utf-8") as stdout,
            stderr_path.open("w", encoding="utf-8") as stderr,
        ):
            # Defer signal raising across Popen so a created child is always captured for group termination.
            process = subprocess.Popen(
                command,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
                text=True,
            )
            try:
                raise_on_signal = True
                if pending_signals:
                    sig = pending_signals[0]
                    if sig == getattr(signal, "SIGINT", -1):
                        raise KeyboardInterrupt
                    raise SystemExit(128 + sig)
                return_code = process.wait(timeout=max(0.01, hard_deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                _terminate_process_group(process)
                result["exit_code"] = 124
                result["status"] = "hard_timeout"
                return result
            except BaseException:
                _terminate_process_group(process)
                raise
        result["exit_code"] = return_code
        evidence_errors = _phase_evidence_errors(name, report_dir)
        if evidence_errors:
            result["evidence_errors"] = evidence_errors
        if return_code != 0:
            result["status"] = "failed"
        elif evidence_errors:
            result["status"] = "evidence_failed"
        else:
            result["status"] = "passed"
        return result
    except OSError as error:
        result["exit_code"] = 127
        result["status"] = "spawn_failed"
        result["error"] = str(error)
        return result
    finally:
        for sig, prev in previous_handlers.items():
            signal.signal(sig, prev)
        result["finished_at"] = time.monotonic()
        result["duration_seconds"] = result["finished_at"] - started


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = _parse_args(raw_argv)
    if args.check_minimal_env:
        if raw_argv != ["--check-minimal-env"]:
            raise SystemExit("--check-minimal-env must be invoked alone without other arguments")
        ensure_minimal_qexp_environment()
        return 0
    if args.check_minimal_unit_env:
        if raw_argv != ["--check-minimal-unit-env"]:
            raise SystemExit("--check-minimal-unit-env must be invoked alone without other arguments")
        ensure_minimal_qexp_unit_environment()
        ensure_minimal_qexp_distributions()
        return 0
    if not math.isfinite(args.budget_seconds) or args.budget_seconds <= 0:
        raise SystemExit("--budget-seconds must be finite and positive")
    if not math.isfinite(args.hard_timeout_seconds) or args.hard_timeout_seconds <= args.budget_seconds:
        raise SystemExit("--hard-timeout-seconds must be greater than --budget-seconds")
    ensure_minimal_qexp_environment()
    report_dir = _report_dir(args.report_dir)
    started = time.monotonic()
    hard_deadline = started + args.hard_timeout_seconds
    phases: list[dict[str, object]] = []
    phase_commands = _phase_commands(args.pytest_args, report_dir)
    for name, command in phase_commands:
        phase = _run_phase(name, command, report_dir, hard_deadline)
        phases.append(phase)
        if phase.get("status") == "hard_timeout":
            break
    finished = time.monotonic()
    duration_seconds = finished - started
    statuses = {phase.get("status") for phase in phases}
    if "hard_timeout" in statuses or len(phases) != len(phase_commands):
        overall_status = "hard_timeout"
    elif "spawn_failed" in statuses:
        overall_status = "spawn_failed"
    elif statuses != {"passed"}:
        overall_status = "test_failed"
    elif duration_seconds > args.budget_seconds:
        overall_status = "budget_exceeded"
    else:
        overall_status = "passed"
    summary = {
        "status": overall_status,
        "budget_seconds": args.budget_seconds,
        "hard_timeout_seconds": args.hard_timeout_seconds,
        "budget_overrun_seconds": max(0.0, duration_seconds - args.budget_seconds),
        "started_at": started,
        "finished_at": finished,
        "duration_seconds": duration_seconds,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "git_sha": os.environ.get("GITHUB_SHA"),
        "phases": phases,
    }
    _write_json(report_dir / "summary.json", summary)
    if overall_status != "passed":
        print(
            f"qexp integration gate {overall_status}: {duration_seconds:.2f}s elapsed; "
            f"soft budget {args.budget_seconds:.2f}s; hard timeout {args.hard_timeout_seconds:.2f}s; "
            f"reports: {report_dir}",
            file=sys.stderr,
        )
        _print_failure_log_tails(phases, report_dir)
    return 0 if overall_status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
