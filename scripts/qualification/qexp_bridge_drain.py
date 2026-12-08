"""Exercise installed schema 6 maintenance and target wheels on one disposable two-machine Project."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from qexp_historical_activation import _installed_identity


def snapshot(roots):
    return {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        for root in roots
        for path in root.rglob("*")
    }


def wait_for(predicate, description):
    deadline = time.monotonic() + 90
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError(description)
        time.sleep(0.25)


def qualify(bridge, target, root):
    project = root / "project"
    shared = project / ".qexp"
    machines = {name: root / name for name in ("one", "two")}
    environments = {}
    for name in machines:
        scratch = root / f"tmp-{name}"
        scratch.mkdir()
        environments[name] = {**os.environ, "TMPDIR": str(scratch), "TMUX_TMPDIR": str(scratch)}

    def command(binary, name, *args, expected=0):
        result = subprocess.run(
            [binary, "--machine-runtime-root", machines[name], *args, "--json"],
            cwd=root,
            env=environments[name],
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode == expected, (args, result.stdout, result.stderr)
        return json.loads(result.stdout)

    def python(name, program, *args):
        return subprocess.run(
            [bridge.with_name("python"), "-I", "-c", program, machines[name], *args],
            cwd=root,
            env=environments[name],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def start_agent(name):
        python(
            name,
            "from qqtools.plugins.qexp.agent.lifecycle import start_machine_agent; "
            "import sys; start_machine_agent(sys.argv[1], available_gpus=[0], loop_interval=.1)",
        )

    command(bridge, "one", "init", "--machine", "one", "--yes")
    command(bridge, "one", "project", "init", project)
    command(bridge, "two", "init", "--machine", "two", "--yes")
    for name in machines:
        command(bridge, name, "project", "register", project, "--machine", name)
        command(bridge, name, "project", "enable", project)

    launched, release = root / "launched", root / "release"
    try:
        for name in machines:
            start_agent(name)

        def prepared():
            return all(
                json.loads((shared / f"machines/{name}/registration.json").read_text())["registration"].get(
                    "recovery_protocol"
                )
                for name in machines
            )

        wait_for(prepared, "recovery registration")
        command(bridge, "two", "project", "disable", project)
        program = """import sys,time
from pathlib import Path
Path(sys.argv[1]).touch()
while not Path(sys.argv[2]).exists(): time.sleep(.1)
print('original runner finished',flush=True)
"""
        run = subprocess.run(
            [
                bridge,
                "--machine-runtime-root",
                machines["one"],
                "--project",
                project,
                "submit",
                "--no-tmux",
                "--no-activate",
                "--json",
                "--",
                sys.executable,
                "-c",
                program,
                launched,
                release,
            ],
            cwd=root,
            env=environments["one"],
            check=True,
            capture_output=True,
            timeout=30,
        )
        assert json.loads(run.stdout)["outcome"] == "committed"
        wait_for(launched.exists, "original runner")
        disabled = command(bridge, "one", "project", "disable", project)
        assert disabled["drain"]["state"] == "draining"
        assert disabled["drain"]["counts"]["active"] == 1
        subprocess.run(
            [
                bridge,
                "--machine-runtime-root",
                machines["one"],
                "--project",
                project,
                "submit",
                "--no-activate",
                "--",
                "true",
            ],
            cwd=root,
            env=environments["one"],
            check=True,
            capture_output=True,
            timeout=30,
        )
        release.touch()
        wait_for(
            lambda: any(
                json.loads(p.read_text())["task"]["state"]["projection"] == "succeeded"
                for p in (shared / "tasks").glob("*.json")
            ),
            "terminal publication",
        )
        for name in machines:
            assert command(bridge, name, "project", "drain", project, "--wait", "--timeout", "60")["state"] == "drained"
    finally:
        release.touch()
        for name in machines:
            command(bridge, name, "agent", "stop")

    # Seed already-proven handoffs as left by an interrupted cleanup sweep.
    python(
        "one",
        """
import sys
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.runtime.responsibility import responsibility_root
from qqtools.plugins.qexp.runtime.responsibility_cleanup import CLEANUP_FORMAT
from qqtools.plugins.qexp.runtime.responsibility_store import Ledger
runtime = MachineRuntime(sys.argv[1])
binding, = runtime.load_registry_uncached()[1]
ledger = Ledger(responsibility_root(runtime.project_paths(binding.project_id)["root"]))
for n in range(95):
    task = f"historical{n}"
    attempt = f"{task}-attempt-1"
    generation = ledger.capture_local(attempt, {"task_id":task, "attempt_number":1})
    ledger.handoff(attempt, generation, cleanup_receipt={"format":CLEANUP_FORMAT, "task_id":task,
                   "attempt_id":attempt, "basis":"terminal_attempt"})
""",
    )
    command(bridge, "one", "project", "register", project, "--machine", "one")
    batch = command(bridge, "one", "project", "drain", project, expected=2)
    assert 0 < batch["cleanup"]["retired"] < 95

    def remaining():
        observed = python(
            "one",
            """
import json, sys
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.bridge_maintenance import local_state
runtime = MachineRuntime(sys.argv[1])
binding, = runtime.load_registry_uncached()[1]
print(json.dumps(local_state(runtime, binding)))
""",
        )
        state = json.loads(observed.stdout)
        return state["counts"].get("recovery_responsibilities", 0) if state["inspection_complete"] else 95

    try:
        start_agent("one")
        wait_for(lambda: remaining() < 95 - batch["cleanup"]["retired"], "disabled agent cleanup")
    finally:
        command(bridge, "one", "agent", "stop")
    outstanding = remaining()
    result = command(bridge, "one", "project", "drain", project, "--wait", "--timeout", "60")
    assert result["cleanup"]["retired"] == outstanding
    assert result["state"] == "drained"

    roots = [shared, *machines.values()]
    project_id = json.loads((shared / "project/identity.json").read_text())["project"]["project_id"]
    damaged = {
        machines["one"] / "cpu-reservations/active/preflight.json": {
            "reservation": {"reservation_id": "preflight", "project_id": project_id, "task_id": "example"}
        },
        shared / "schema/group-ready-members-upgrade.json": {
            "group_ready_members_upgrade": {"phase": "building", "activation_id": "same-session"}
        },
        shared / "operations/group-control/active/removal.json": {
            "group_control": {
                "operation_type": "worker_remove_v2",
                "state": "blocked",
                "operation_id": "removal",
                "group_name": "experiment",
                "blocked_reason": "membership_provenance_invalid: not certified",
            }
        },
        next((shared / "attempts").glob("*/*.json")): {"attempt": {"phase": "running"}},
    }
    originals = {path: path.read_bytes() if path.exists() else None for path in damaged}
    for path, document in damaged.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document))
    blocked_snapshot = snapshot(roots)
    for binary, args in [(bridge, ["migrate-preflight", project]), (target, ["migrate", project, "--dry-run"])]:
        blocked = command(binary, "one", "admin", *args, expected=1)
        failures = {item["category"]: item for item in blocked["checks"] if item["status"] == "blocked"}
        assert {"local_drain", "group_ready_members_upgrade", "operations", "attempts"} <= failures.keys()
        assert "same-session" in failures["group_ready_members_upgrade"]["reason"]
        assert "abandon-worker-removal" in failures["operations"]["reason"]
        assert snapshot(roots) == blocked_snapshot
    for path, original in originals.items():
        if original is None:
            path.unlink()
        else:
            path.write_bytes(original)

    before = snapshot(roots)
    for name in machines:
        assert command(bridge, name, "admin", "migrate-preflight", project)["state"] == "ready"
    assert command(target, "one", "admin", "migrate", project, "--dry-run")["state"] == "ready"
    assert snapshot(roots) == before
    command(target, "one", "admin", "migrate", project, "--machines-drained", "--exclusive-storage")
    assert command(target, "one", "admin", "migrate", project, "--dry-run")["state"] == "current"
    states = sorted(
        json.loads(path.read_text())["task"]["state"]["projection"] for path in (shared / "tasks").glob("*.json")
    )
    assert states == ["queued", "succeeded"] and len(list((shared / "attempts").glob("*/*.json"))) == 1
    assert any(
        b"original runner finished" in path.read_bytes() for path in (shared / "logs").rglob("*") if path.is_file()
    )
    print(
        json.dumps(
            {"machines": list(machines), "historical_handoffs_retired": 95, "states": states, "cutover": "current"}
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    args = parser.parse_args()
    for executable in (args.bridge, args.target):
        _installed_identity(executable)
    with tempfile.TemporaryDirectory(prefix="qexp-bridge-drain-") as directory:
        qualify(args.bridge.absolute(), args.target.absolute(), Path(directory))
