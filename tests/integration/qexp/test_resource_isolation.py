from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.helpers.qexp.resources import TestResourceScope

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def test_resource_scope_isolates_child_environment(qexp_resource_scope: TestResourceScope) -> None:
    parent = {"PATH": "test-path", "TMUX": "/outside/server.sock,123,0", "TMUX_PANE": "%7"}
    environment = qexp_resource_scope.child_environment(parent)

    assert environment["PATH"] == "test-path"
    assert environment["TMPDIR"] == str(qexp_resource_scope.local_temp_root)
    assert environment["HOME"] == str(qexp_resource_scope.home_root)
    assert environment["QEXP_MACHINE_RUNTIME_ROOT"] == str(qexp_resource_scope.runtime_root)
    assert "TMUX" not in environment
    assert "TMUX_PANE" not in environment
    assert parent["TMUX"] == "/outside/server.sock,123,0"


def test_integration_fixture_does_not_inherit_a_tmux_server():
    assert "TMUX" not in os.environ
    assert "TMUX_PANE" not in os.environ


def test_resource_scope_records_test_owned_resources_and_cleanup_diagnostics(
    qexp_resource_scope: TestResourceScope,
) -> None:
    resource = qexp_resource_scope.record_resource("participant-intent", {"pid": 1234})
    diagnostic = qexp_resource_scope.record_cleanup_diagnostic("timeout", {"pid": 1234})

    assert json.loads(resource.read_text(encoding="utf-8")) == {
        "resource": {"identity": {"pid": 1234}, "kind": "participant-intent"}
    }
    assert json.loads(diagnostic.read_text(encoding="utf-8")) == {
        "consumed": False,
        "diagnostic": {"pid": 1234},
    }
    assert any(
        "unconsumed cleanup diagnostic" in violation
        for violation in TestResourceScope.cleanup_violations(qexp_resource_scope.root)
    )
    qexp_resource_scope.consume_cleanup_diagnostic(diagnostic)


def test_resource_scope_ignores_runtime_diagnostics(
    qexp_resource_scope: TestResourceScope,
) -> None:
    runtime_diagnostic = qexp_resource_scope.runtime_root / "diagnostics" / "scheduler-cycle.json"
    runtime_diagnostic.parent.mkdir(parents=True, exist_ok=True)
    runtime_diagnostic.write_text('{"scheduler_diagnostic": {}}', encoding="utf-8")

    assert TestResourceScope.cleanup_violations(qexp_resource_scope.root) == []


def test_machine_participants_use_distinct_frozen_authority_roots(tmp_path: Path) -> None:
    first_scope = TestResourceScope.create(tmp_path, "first")
    second_scope = TestResourceScope.create(tmp_path, "second")
    source_root = Path(__file__).parents[3] / "src"
    participant = """
import json
import sys
from pathlib import Path
from qqtools.plugins.qexp.agent.context import MachineRuntime

runtime = MachineRuntime(sys.argv[1])
result = Path(sys.argv[2])
with runtime.scheduler_authority(blocking=False) as acquired:
    result.write_text(json.dumps({"acquired": acquired}), encoding="utf-8")
    if acquired:
        sys.stdin.readline()
"""

    processes: list[subprocess.Popen[str]] = []
    result_paths = []
    for scope in (first_scope, second_scope):
        result_path = scope.root / "result.json"
        environment = scope.child_environment()
        environment["PYTHONPATH"] = str(source_root)
        processes.append(
            subprocess.Popen(
                [sys.executable, "-c", participant, str(scope.runtime_root), str(result_path)],
                env=environment,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
        result_paths.append(result_path)

    try:
        deadline = time.monotonic() + 2.0
        while any(not path.exists() for path in result_paths) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert all(path.exists() for path in result_paths)
        acquired = [json.loads(path.read_text(encoding="utf-8"))["acquired"] for path in result_paths]
        assert acquired == [True, True]
    finally:
        for process in processes:
            if process.stdin is not None:
                process.stdin.close()
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=1.0)


def test_isolated_authority_allows_only_one_runtime_at_a_time(tmp_path: Path) -> None:
    source_root = Path(__file__).parents[3] / "src"
    shared_tmpdir = tmp_path / "shared-authority-tmp"
    shared_tmpdir.mkdir()
    participant = """
import json
import sys
from qqtools.plugins.qexp.agent.context import MachineRuntime

runtime = MachineRuntime(sys.argv[1])
with runtime.scheduler_authority(blocking=False) as acquired:
    print(json.dumps({"acquired": acquired}), flush=True)
    if acquired:
        sys.stdin.readline()
"""

    def start(scope: TestResourceScope) -> subprocess.Popen[str]:
        environment = scope.child_environment()
        environment.update(
            {
                "PYTHONPATH": str(source_root),
                "TMPDIR": shared_tmpdir,
                "TMP": shared_tmpdir,
                "TEMP": shared_tmpdir,
            }
        )
        process = subprocess.Popen(
            [sys.executable, "-c", participant, str(scope.runtime_root)],
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        scope.record_resource(
            "participant",
            {"pid": process.pid, "process_group_id": process.pid},
        )
        return process

    def response(process: subprocess.Popen[str]) -> dict[str, object]:
        assert process.stdout is not None
        ready, _, _ = select.select([process.stdout], [], [], 2.0)
        if not ready:
            stderr = "participant is still running"
            if process.stderr is not None and process.poll() is not None:
                stderr = process.stderr.read()
            pytest.fail(f"authority participant did not respond within 2 seconds: {stderr}")
        line = process.stdout.readline()
        if not line:
            stderr = "stderr unavailable"
            if process.stderr is not None:
                stderr = process.stderr.read()
            pytest.fail(f"authority participant exited before responding: {stderr}")
        return json.loads(line)

    first_scope = TestResourceScope.create(tmp_path, "first")
    second_scope = TestResourceScope.create(tmp_path, "second")
    third_scope = TestResourceScope.create(tmp_path, "third")
    processes: list[tuple[TestResourceScope, subprocess.Popen[str]]] = [(first_scope, start(first_scope))]
    try:
        first = processes[0][1]
        assert response(first)["acquired"] is True
        second = start(second_scope)
        processes.append((second_scope, second))
        assert response(second)["acquired"] is False

        assert first.stdin is not None
        first.stdin.close()
        assert first.wait(timeout=2.0) == 0

        third = start(third_scope)
        processes.append((third_scope, third))
        assert response(third)["acquired"] is True
    finally:
        for _scope, process in processes:
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2.0)


def test_cleanup_violations_checks_participant_ledgers_and_diagnostics(tmp_path: Path) -> None:
    import shutil

    isolated_root = tmp_path / "isolated"
    participant_scope = TestResourceScope.create(isolated_root / "participants", "participant-one")
    participant_scope.record_resource("participant", {"pid": 0, "process_group_id": 0})
    participant_scope.record_cleanup_diagnostic("leak-check", {"reason": "unconsumed"})

    try:
        violations = TestResourceScope.cleanup_violations(isolated_root)

        assert any("participant ledger has invalid pid" in item for item in violations)
        assert any("participant ledger has invalid process group" in item for item in violations)
        assert any("unconsumed cleanup diagnostic" in item for item in violations)
    finally:
        shutil.rmtree(isolated_root, ignore_errors=True)


def test_cleanup_violations_detects_and_terminates_leaked_runtime_process(tmp_path: Path) -> None:
    isolated_root = tmp_path / "isolated"
    scope = TestResourceScope.create(isolated_root / "qexp-resources", "leaked-process-case")
    environment = scope.child_environment()
    leaked = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        violations = TestResourceScope.cleanup_violations(
            isolated_root,
            runtime_root=scope.runtime_root,
            grace_seconds=0.05,
        )
        assert any(f"leaked process pid {leaked.pid}" in item for item in violations)
        assert leaked.wait(timeout=2.0) is not None
    finally:
        if leaked.poll() is None:
            leaked.kill()
            leaked.wait(timeout=2.0)
