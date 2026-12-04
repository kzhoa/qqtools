"""Qualify drained Project activation against installed source and candidate wheels."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

# Use the released initializer and registry writer for each input.
_CREATE_PROJECT = """
from importlib.metadata import version
from pathlib import Path
import sys

root, release = Path(sys.argv[1]), sys.argv[2]
assert version("qqtools") == release
if release == "1.2.30":
    from qqtools.plugins.qexp.layout import init_shared_root
else:
    from qqtools.plugins.qexp.machine_config import init_shared_root
cfg = init_shared_root(root / "project" / ".qexp", "gpu1", runtime_root=root / "runtime")
if release == "1.2.30":
    import hashlib, json, os, subprocess
    from qqtools.plugins.qexp.commands.task import submit
    from qqtools.plugins.qexp.scheduler import claim_task
    from qqtools.plugins.qexp.runner import run_attempt
    task = submit(cfg, [sys.executable, "-c", "import os; os.write(1,bytes([255,0,10]))"])
    attempt = claim_task(cfg, task.task_id, [0])
    witness = []
    def observe_launch(*args, stdout, **kwargs):
        # Pin the actual runner-supplied descriptor before the child starts.
        witness.append(open(f"/proc/self/fd/{stdout.fileno()}", "rb"))
        return subprocess.Popen(*args, stdout=stdout, **kwargs)
    assert run_attempt(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, popen_factory=observe_launch) == 0
    project_id = json.loads((cfg.shared_root / "project/identity.json").read_text())["project"]["project_id"]
    directory = root / "grants" / project_id
    directory.mkdir(mode=0o700, parents=True)
    with witness[0] as log:
        info = os.fstat(log.fileno())
        grant = {"version": 1, "authorization": "publish_standard_stdout_stderr",
                 "project_id": project_id, "shared_root": str(cfg.shared_root), "task_id": task.task_id,
                 "attempt_id": attempt.attempt_id, "machine": cfg.machine_name,
                 "host_id": Path("/etc/machine-id").read_text().strip(),
                 "source": os.readlink(f"/proc/self/fd/{log.fileno()}"),
                 "file_identity": [info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns],
                 "sha256": hashlib.file_digest(log, "sha256").hexdigest()}
    file = directory / f"{attempt.attempt_id}.json"
    file.write_text(json.dumps(grant))
    file.chmod(0o600)
    (root / "task-id").write_text(task.task_id)
if release == "1.3.7":
    import subprocess
    from qqtools.plugins.qexp import submit
    from qqtools.plugins.qexp.authority import AuthoritySupervisor
    from qqtools.plugins.qexp.scheduler import claim_task, authorize_launch
    from qqtools.plugins.qexp.runtime.tasks import load_task
    task = submit(cfg, [sys.executable, "-c", "print('historical process')"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    claim = load_task(cfg, task.task_id).claim_control["active_claim"]
    subprocess.run([sys.executable, "-m", "qqtools.plugins.qexp.runner", "--shared-root", str(cfg.shared_root),
                    "--machine", cfg.machine_name, "--runtime-root", str(cfg.runtime_root), "--task-id", task.task_id,
                    "--attempt-id", attempt.attempt_id, "--fencing-token", str(attempt.current_fencing_token),
                    "--launch-id", claim["launch_id"]], check=True)
    AuthoritySupervisor(cfg).tick()
    assert load_task(cfg, task.task_id).state["projection"] == "succeeded"
    (root / "task-id").write_text(task.task_id)
if release not in {"1.2.30", "1.3.7"}:
    from qqtools.plugins.qexp.machine_runtime import MachineRuntime
    MachineRuntime(root / "machine").add_binding(cfg.shared_root, cfg.machine_name)
"""


_START_ACTIVATION = """
from importlib.metadata import version
from pathlib import Path
import sys
from qqtools.plugins.qexp.layout import load_root_config
from qqtools.plugins.qexp.schema6_upgrade import start_schema6_upgrade

assert version("qqtools") == "1.3.15"
root = Path(sys.argv[1])
cfg = load_root_config(root / "project" / ".qexp", "gpu1", root / "runtime")
print(start_schema6_upgrade(cfg, machine_runtime_root=root / "machine")["activation_id"])
"""


_START_MEMBER_ACTIVATION = """
from importlib.metadata import version
from pathlib import Path
import sys
from qqtools.plugins.qexp.layout import load_root_config
from qqtools.plugins.qexp.schema6_upgrade import start_schema6_upgrade, attest_schema6_upgrade, resume_schema6_upgrade
from qqtools.plugins.qexp.group_ready_members_upgrade import start_group_ready_members_upgrade, attest_group_ready_members_upgrade

assert version("qqtools") == "1.3.17"
root = Path(sys.argv[1])
cfg = load_root_config(root / "project" / ".qexp", "gpu1", root / "runtime", require_initialized=False)
runtime = {"machine_runtime_root": root / "machine"}
session = start_schema6_upgrade(cfg, **runtime)
attest_schema6_upgrade(cfg, activation_id=session["activation_id"], machine_name="gpu1", **runtime)
resume_schema6_upgrade(cfg, activation_id=session["activation_id"], **runtime)
member = start_group_ready_members_upgrade(cfg)
attest_group_ready_members_upgrade(cfg, activation_id=member["activation_id"], machine_name="gpu1")
print(member["activation_id"])
"""


def bridge_ready(project: Path, status: dict) -> bool:
    root = project / ".qexp"
    capabilities = json.loads((root / "schema/version.json").read_text())["schema"]["required_capabilities"]
    return (
        status["attempt_logs"]["state"] == "ready"
        and not status["pending"]
        and "submission-group-publication-v1" in capabilities
        and "group-working-set-v1" in capabilities
        and (not any((root / "groups-v2").glob("*.json")) or "group-service-v1" in capabilities)
    )


def exercise(
    source_python: Path,
    release: str,
    candidate: Path,
    root: Path,
    schema6_python: Path,
    rolling_source: Path,
    post_bridge: Path | None = None,
) -> dict:
    initializer = schema6_python if release in {"1.3.15", "1.3.17"} else source_python
    source_release = "1.3.14" if release in {"1.3.15", "1.3.17"} else release
    subprocess.run(
        [initializer, "-I", "-c", _CREATE_PROJECT, root, source_release],
        cwd=root,
        timeout=90,
        check=True,
        capture_output=True,
        text=True,
    )
    activation_id = None
    if release == "1.3.15":
        original = subprocess.run(
            [source_python, "-I", "-c", _START_ACTIVATION, root],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        activation_id = original.stdout.strip()
    member_activation_id = None
    if release == "1.3.17":
        old = subprocess.run(
            [source_python, "-I", "-c", _START_MEMBER_ACTIVATION, root],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        member_activation_id = old.stdout.strip()
    environment = {
        **os.environ,
        "TMPDIR": str(root),
        "TMUX_TMPDIR": str(root),
        "QEXP_LOG_PUBLICATION_ROOT": str(root / "grants"),
    }
    project = root / "project"
    machine = root / "machine"

    def run(*args: str, should_succeed: bool = True, project_scope: bool = True) -> dict:
        command = [str(candidate), "--machine-runtime-root", str(machine)]
        if project_scope:
            command.extend(["--project", str(project)])
        command.extend([*args, "--format=json"])
        result = subprocess.run(command, cwd=root, env=environment, capture_output=True, text=True, timeout=60)
        if (result.returncode == 0) != should_succeed:
            raise RuntimeError(f"{command} exited {result.returncode}: {result.stdout} {result.stderr}")
        return json.loads(result.stdout)

    def finish_bridge():
        deadline = time.monotonic() + 360
        while time.monotonic() < deadline:
            status = run("admin", "upgrade", "status")
            if bridge_ready(project, status):
                return
            if status["pending"]:
                run("admin", "upgrade", "advance")
            else:
                time.sleep(1)
        raise RuntimeError(f"Bridge activation did not converge for {release}: {status}")

    if release == "1.2.30":
        run("init", "--machine", "gpu1", "--yes", project_scope=False)
        legacy = ["--machine", "gpu1", "--runtime-root", str(root / "runtime")]
        convert = ["admin", "migrate", "schema", "--to-schema", "6", *legacy]
        grant = next((root / "grants").glob("*/*.json"))
        parked = grant.with_suffix(".pending")
        grant.rename(parked)
        denied = run(*convert, should_succeed=False)
        assert "Attempt" in str(denied["blockers"]) and not list((project / ".qexp/logs").rglob("*.log"))
        parked.rename(grant)
        # Interrupt the installed CLI in the gap between the two root renames.
        crash = """import os, sys
from pathlib import Path
from qqtools.plugins.qexp.cli.entrypoint import main
rename = os.rename
def interrupt(source, destination, *args, **kwargs):
    rename(source, destination, *args, **kwargs)
    if ".schema5-backup-" in Path(destination).name:
        os._exit(81)
os.rename = interrupt
sys.exit(main(sys.argv[1:]))
"""
        interrupted = subprocess.run(
            [
                candidate.with_name("python"),
                "-I",
                "-c",
                crash,
                "--machine-runtime-root",
                machine,
                "--project",
                project,
                *convert,
                "--format=json",
            ],
            cwd=root,
            env=environment,
            capture_output=True,
            timeout=60,
        )
        assert interrupted.returncode == 81 and not (project / ".qexp").exists(), interrupted
        assert run(*convert)["phase"] == "committed"
        assert run(*convert)["phase"] == "already_current"
    if release in {"1.2.30", "1.3.7"}:
        if release == "1.3.7":
            run("init", "--machine", "gpu1", "--yes", project_scope=False)
        legacy = ["--machine", "gpu1", "--runtime-root", str(root / "runtime")]
        imported = run("admin", "migrate", "agent", *legacy)
        assert imported["migration_state"] == "active" and imported["outcome"] == "waiting"

    migrate = ["admin", "migrate", "schema6"]
    status = run(*migrate, "status")
    if release == "1.3.17":
        completed = status
        assert completed["phase"] == "completed"
    else:
        if release == "1.3.15":
            assert status["activation_id"] == activation_id
        else:
            assert status["phase"] == "legacy" and not run(*migrate, "check")["blockers"]
            status = run(*migrate, "start")
        activation = ["--activation-id", status["activation_id"]]
        blocked = run(*migrate, "resume", *activation, should_succeed=False)
        assert "missing attestations" in blocked["error"]["message"]
        assert status["participants"] == ["gpu1"]
        run(*migrate, "attest", *activation, "--machine", "gpu1", "--confirm-clients-stopped")
        completed = run(*migrate, "resume", *activation)
        assert completed["phase"] == "completed" and completed == run(*migrate, "resume", *activation)
    members = ["--group-ready-members"]
    assert not run(*migrate, "check", *members)["blockers"]
    member_session = run(*migrate, "start", *members)
    if member_activation_id:
        assert member_session["activation_id"] == member_activation_id
    member_id = ["--activation-id", member_session["activation_id"]]
    assert (
        "missing attestations"
        in run(*migrate, "resume", *members, *member_id, should_succeed=False)["error"]["message"]
    )
    run(*migrate, "attest", *members, *member_id, "--machine", "gpu1", "--confirm-clients-stopped")
    for _ in range(128):
        built = run(*migrate, "resume", *members, *member_id)
        if built["phase"] == "completed":
            break
    assert built["phase"] == "completed" and built["projection"]["state"] == "active", built
    for _ in range(128):
        verified = run("admin", "check")
        if verified["complete"] and verified["healthy"] and verified["ready_index"]["state"] == "active":
            if release in {"1.2.30", "1.3.7"}:
                result = subprocess.run(
                    [
                        candidate,
                        "--project",
                        project,
                        "--machine-runtime-root",
                        machine,
                        "logs",
                        (root / "task-id").read_text(),
                        "--attempt",
                        "1",
                    ],
                    capture_output=True,
                    cwd=root,
                    env=environment,
                    timeout=30,
                )
                expected = bytes([255, 0, 10]) if release == "1.2.30" else b"historical process\n"
                assert (result.returncode, result.stdout) == (0, expected), result
                if release == "1.3.7":
                    task_id = (root / "task-id").read_text()
                    path = project / ".qexp/attempts" / task_id / "1.json"
                    before = json.loads(path.read_text())["attempt"]
                    try:
                        run("agent", "start", project_scope=False)
                        after = json.loads(path.read_text())["attempt"]
                        assert after["attempt_id"] == before["attempt_id"] and after["phase"] == "succeeded"
                        assert after["process"]["wrapper_pid"] == before["process"]["wrapper_pid"]
                        assert [item.name for item in path.parent.glob("*.json")] == ["1.json"]
                    finally:
                        run("agent", "stop", project_scope=False)
            if release in {"1.3.14", "1.3.15", "1.3.17"}:
                # The drained source registry predates MachineRuntime identities.
                # Archive it in place and enroll from a fresh machine-local root.
                machine = root / "bridge-machine"
                run("init", "--machine", "gpu1", "--yes", project_scope=False)
                run("project", "register", str(project), "--machine", "gpu1", project_scope=False)
            if release == "1.3.17":
                exercise_unfinished_registration(rolling_source, candidate, machine, project, environment)
            run("agent", "start", project_scope=False)
            try:
                finish_bridge()
                result = subprocess.run(
                    [
                        candidate,
                        "--project",
                        project,
                        "--machine-runtime-root",
                        machine,
                        "submit",
                        "--no-activate",
                        "--format=json",
                        "--",
                        "true",
                    ],
                    cwd=root,
                    env=environment,
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                assert json.loads(result.stdout)["outcome"] == "committed", result.stdout
            finally:
                run("agent", "stop", project_scope=False)
            result = {
                "source": release,
                "activation": completed["phase"],
                "ready_index": "active",
                "submission": "committed",
                "attempt_logs": "ready",
            }
            if post_bridge is not None:
                post_tmp = root / "post-bridge-tmp"
                post_tmux = root / "post-bridge-tmux"
                post_home = root / "post-bridge-home"
                post_xdg = root / "post-bridge-xdg"
                for directory in (post_tmp, post_tmux, post_home, post_xdg):
                    directory.mkdir(mode=0o700)
                post_environment = {
                    **environment,
                    "TMPDIR": str(post_tmp),
                    "TMUX_TMPDIR": str(post_tmux),
                    "HOME": str(post_home),
                    "XDG_CACHE_HOME": str(post_xdg / "cache"),
                    "XDG_CONFIG_HOME": str(post_xdg / "config"),
                    "XDG_DATA_HOME": str(post_xdg / "data"),
                    "XDG_STATE_HOME": str(post_xdg / "state"),
                    "PYTHONNOUSERSITE": "1",
                }
                post_environment.pop("PYTHONHOME", None)
                post_environment.pop("PYTHONPATH", None)

                def post_run(*args: str) -> dict:
                    command = [str(post_bridge), "--machine-runtime-root", str(machine), "--project", str(project)]
                    command.extend(["--format=json", *args])
                    completed_process = subprocess.run(
                        command,
                        cwd=root,
                        env=post_environment,
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    if completed_process.returncode:
                        raise RuntimeError(
                            f"{command} exited {completed_process.returncode}: "
                            f"{completed_process.stdout} {completed_process.stderr}"
                        )
                    return json.loads(completed_process.stdout)

                if release == "1.2.30":
                    # Model an archive carrying the original reference on a current Project.
                    grant = json.loads(next((root / "grants").glob("*/*.json")).read_text())
                    source = Path(grant["source"])
                    task_id = grant["task_id"]
                    record = project / ".qexp/attempts" / task_id / "1.json"
                    publish = """from pathlib import Path
import sys
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
path = Path(sys.argv[1])
value = read_json(path)
value["attempt"]["process"]["log_references"] = [sys.argv[2]]
atomic_replace(path, value)
"""
                    subprocess.run(
                        [candidate.with_name("python"), "-I", "-c", publish, record, source],
                        cwd=root,
                        env=environment,
                        check=True,
                        timeout=30,
                    )
                    shared_log = project / ".qexp/logs" / task_id / f"{grant['attempt_id']}.log"
                    shared_log.unlink()
                    unavailable = source.parent.with_name("offline-logs")
                    recover = [
                        "admin",
                        "migrate",
                        "log",
                        "--machine",
                        "gpu1",
                        "--runtime-root",
                        str(root / "runtime"),
                        "--task-id",
                        task_id,
                        "--attempt-number",
                        "1",
                    ]
                    source.parent.rename(unavailable)
                    try:
                        blocked = run(*recover, should_succeed=False)
                        assert grant["attempt_id"] in str(blocked), blocked
                        assert run("admin", "upgrade", "status")["attempt_logs"]["state"] != "ready"

                        def snapshot():
                            return {
                                path.relative_to(project): path.read_bytes() if path.is_file() else None
                                for path in project.rglob("*")
                            }

                        before = snapshot()
                        denied = subprocess.run(
                            [
                                post_bridge,
                                "--machine-runtime-root",
                                machine,
                                "--project",
                                project,
                                "submit",
                                "--no-activate",
                                "--format=json",
                                "--",
                                "true",
                            ],
                            cwd=root,
                            env=post_environment,
                            capture_output=True,
                            timeout=30,
                        )
                        assert denied.returncode and b"1.3.35" in denied.stdout + denied.stderr, denied
                        assert snapshot() == before, "Candidate modified Project during rejected submission"
                    finally:
                        unavailable.rename(source.parent)
                    run(*recover)
                    finish_bridge()
                    result["unavailable_log"] = "rejected_without_project_changes_then_restored"
                submitted = post_run("submit", "--no-activate", "--", "true")
                assert submitted["outcome"] == "committed", submitted
                post_status = post_run("admin", "check")
                repair_history = deque(maxlen=24)
                repair_deadline = time.monotonic() + 180
                while not post_status["complete"] and time.monotonic() < repair_deadline:
                    if set(post_status["incomplete_reasons"]) - {
                        "group_ready_members_building",
                        "task_observation_building",
                    }:
                        break
                    repaired = post_run("admin", "repair")
                    sample = {
                        key: repaired[key]
                        for key in (
                            "phase",
                            "cursor",
                            "build_identity",
                            "next_due_at",
                            "retry_count",
                            "deferred_phases",
                            "failure",
                            "meaningful_progress_at",
                        )
                    }
                    sample["groups"] = post_status["group_ready_members"]["verification"]
                    sample["observation"] = post_status["task_observation"]
                    if not repair_history or sample != repair_history[-1]:
                        repair_history.append(sample)
                    assert not repaired["blocked"], repaired
                    if due_at := repaired["next_due_at"]:
                        wait = (datetime.fromisoformat(due_at) - datetime.now(timezone.utc)).total_seconds()
                        time.sleep(max(0, min(wait, repair_deadline - time.monotonic())))
                    post_status = post_run("admin", "check")
                assert (
                    post_status["complete"]
                    and post_status["healthy"]
                    and post_status["ready_index"]["state"] == "active"
                ), {"source": release, "check": post_status, "repair_progress": list(repair_history)}
                result["post_bridge"] = {
                    "submission": submitted["outcome"],
                    "ready_index": post_status["ready_index"]["state"],
                }
                if release in {"1.2.30", "1.3.7"}:
                    post_logs = subprocess.run(
                        [
                            str(post_bridge),
                            "--project",
                            str(project),
                            "--machine-runtime-root",
                            str(machine),
                            "logs",
                            (root / "task-id").read_text(),
                            "--attempt",
                            "1",
                        ],
                        capture_output=True,
                        cwd=root,
                        env=post_environment,
                        timeout=30,
                    )
                    expected = bytes([255, 0, 10]) if release == "1.2.30" else b"historical process\n"
                    assert (post_logs.returncode, post_logs.stdout) == (0, expected), post_logs
                    result["post_bridge"]["logs"] = "original-bytes"
                    if release == "1.3.7":
                        task_id = (root / "task-id").read_text()
                        path = project / ".qexp/attempts" / task_id / "1.json"
                        original = json.loads(path.read_text())["attempt"]
                        assert original["attempt_id"] == after["attempt_id"] and original["phase"] == "succeeded"
                        assert [item.name for item in path.parent.glob("*.json")] == ["1.json"]
                        result["post_bridge"]["attempts"] = "original-terminal-sole"
            return result
        repair = run("admin", "repair")
        if repair["blocked"]:
            raise RuntimeError(f"{release}: {repair['blocked']}")
    raise RuntimeError(f"{release} ready projection did not converge: {verified}")


def exercise_unfinished_registration(source, candidate, machine, project, environment):
    """Keep a released registration backfill usable across the bridge owner's renewal."""
    advance = """from pathlib import Path
import sys
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.runtime.upgrade.framework import UpgradeCoordinator
runtime = MachineRuntime(sys.argv[1])
[binding] = runtime.load_registry()[1]
coordinator = UpgradeCoordinator(binding.root_config())
for _ in range(256):
    status = coordinator.advance(force_retry=True)
    registration = next(row for row in status["migrations"] if row["name"] == "registration-replacement-v1")
    assert registration["state"] != "repair_required", registration
    if registration["phase"] == sys.argv[2] and (sys.argv[2] != "contraction" or registration["state"] == "completed"):
        break
else:
    raise AssertionError(status)
"""

    def invoke(binary, code, *args):
        subprocess.run(
            [binary.with_name("python"), "-I", "-c", code, machine, *args],
            env=environment,
            cwd=project,
            check=True,
            timeout=60,
        )

    invoke(source, advance, "backfill")
    invoke(
        candidate,
        """from qqtools.plugins.qexp.agent.context import MachineRuntime
import sys
runtime = MachineRuntime(sys.argv[1])
[binding] = runtime.load_registry()[1]
assert runtime.binding_write_eligible(binding, renew=True)
""",
    )
    record = json.loads((project / ".qexp/machines/gpu1/registration.json").read_text())["registration"]
    assert record["registration_protocol"] == "qexp-registration-replacement-v1"
    invoke(source, advance, "contraction")


def exercise_live_rollout(source: Path, candidate: Path, root: Path, *, post_bridge: Path | None = None) -> dict:
    """Preserve the source runner, child and Attempt across a real machine-agent restart."""
    machine = root / "machine"
    project = root / "project"
    env = {**os.environ, "TMPDIR": str(root), "TMUX_TMPDIR": str(root)}
    if post_bridge is not None:
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONPATH", None)
        env["PYTHONNOUSERSITE"] = "1"
    launch_marker = root / "starts"
    release_marker = root / "release"

    peer = root / "peer"
    peer_temp = root / "peer-tmp"
    peer_temp.mkdir()
    peer_env = {**env, "TMPDIR": str(peer_temp), "TMUX_TMPDIR": str(peer_temp)}

    def command(binary, *args, runtime=machine):
        result = subprocess.run(
            [binary, "--machine-runtime-root", runtime, *args],
            cwd=root,
            env=env if runtime == machine else peer_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode:
            raise RuntimeError(f"{args}: {result.stdout} {result.stderr}")
        return json.loads(result.stdout)

    def start(binary):
        # Use a fixed logical GPU inventory; the workload itself needs only a CPU.
        subprocess.run(
            [
                binary.with_name("python"),
                "-I",
                "-c",
                "from qqtools.plugins.qexp.agent.lifecycle import start_machine_agent; "
                "import sys; start_machine_agent(sys.argv[1], available_gpus=[0], loop_interval=0.1)",
                machine,
            ],
            cwd=root,
            env=env,
            check=True,
            timeout=20,
        )

    def wait_for(predicate, description):
        deadline = time.monotonic() + 60
        while not predicate():
            if time.monotonic() >= deadline:
                raise TimeoutError(description)
            time.sleep(0.1)

    command(source, "init", "--machine", "probe", "--yes", "--format=json")
    command(source, "project", "init", project, "--format=json")
    command(source, "project", "register", project, "--format=json")
    command(source, "init", "--machine", "peer", "--yes", "--format=json", runtime=peer)
    command(source, "project", "register", project, "--format=json", runtime=peer)
    if post_bridge is not None:

        def project_snapshot():
            return {
                path.relative_to(project): path.read_bytes() if path.is_file() else None for path in project.rglob("*")
            }

        before = project_snapshot()
        for operation in (["submit", "--no-activate", "--", "true"], ["admin", "upgrade", "advance"]):
            rejected = subprocess.run(
                [post_bridge, "--machine-runtime-root", machine, "--project", project, "--format=json", *operation],
                env=env,
                cwd=root,
                capture_output=True,
                timeout=30,
            )
            assert b"1.3.35" in rejected.stdout + rejected.stderr, rejected
            assert rejected.returncode or operation[0] == "admin", rejected
            assert project_snapshot() == before, operation
    workload = """from pathlib import Path
import os, sys, time
root = Path(sys.argv[1])
with (root / 'starts').open('a') as stream:
    print(os.getpid(), file=stream)
deadline = time.monotonic() + 120
while not (root / 'release').exists():
    if time.monotonic() >= deadline:
        raise TimeoutError('release marker missing')
    time.sleep(.1)
print('legacy runner finished', flush=True)
"""
    try:
        command(
            source,
            "--project",
            project,
            "submit",
            "--gpus",
            "1",
            "--no-tmux",
            "--no-activate",
            "--format=json",
            "--",
            sys.executable,
            "-c",
            workload,
            str(root),
        )
        start(source)
        wait_for(launch_marker.exists, "released workload launch")
        [record] = (project / ".qexp/attempts").glob("*/*.json")

        def attempt():
            return json.loads(record.read_text())["attempt"]

        wait_for(lambda: attempt()["phase"] == "running", "released runner registration")
        before = attempt()
        command(source, "agent", "stop", "--format=json")
        pid = int(launch_marker.read_text())
        os.kill(pid, 0)
        command(source, "agent", "start", "--format=json", runtime=peer)
        start(candidate)
        registrations = project / ".qexp/machines"

        def pinned():
            return (
                json.loads((registrations / "probe/registration.json").read_text())["registration"][
                    "registration_protocol"
                ]
                == "qexp-registration-replacement-v1+standard-logs"
            )

        wait_for(pinned, "upgraded owner writer fence")
        source_renew = """from qqtools.plugins.qexp.agent.context import MachineRuntime
import sys
runtime = MachineRuntime(sys.argv[1])
[binding] = runtime.load_registry()[1]
assert runtime.binding_write_eligible(binding, renew=True) == (sys.argv[2] == 'eligible')
"""
        for runtime, state, isolated in ((machine, "fenced", env), (peer, "eligible", peer_env)):
            subprocess.run(
                [source.with_name("python"), "-I", "-c", source_renew, runtime, state],
                env=isolated,
                cwd=root,
                check=True,
                timeout=15,
            )
        assert pinned()
        assert (
            "standard-attempt-logs-v1"
            not in json.loads((project / ".qexp/schema/version.json").read_text())["schema"]["required_capabilities"]
        )
        accepted = command(
            source, "--project", project, "submit", "--no-activate", "--format=json", "--", "true", runtime=peer
        )
        assert accepted["outcome"] == "committed"
        old_state = command(
            source, "--project", project / ".qexp", "admin", "upgrade", "status", "--format=json", runtime=peer
        )
        assert not any(item["name"] == "standard-attempt-logs-v1" for item in old_state["migrations"])
        command(source, "agent", "stop", "--format=json", runtime=peer)
        command(candidate, "agent", "start", "--format=json", runtime=peer)
        proof = project / ".qexp/schema/attempt-log-readiness.json"

        def ready():
            return proof.exists() and json.loads(proof.read_text())["attempt_logs"]["state"] == "ready"

        wait_for(ready, "bridge log inventory")
        os.kill(pid, 0)
        release_marker.touch()
        wait_for(lambda: attempt()["phase"] == "succeeded", "terminal reconciliation")
        after = attempt()
        assert after["attempt_id"] == before["attempt_id"] and after["result"]["exit_code"] == 0
        assert launch_marker.read_text().splitlines() == [str(pid)]
        assert before["process"]["wrapper_pid"] == after["process"]["wrapper_pid"]
        wait_for(
            lambda: bridge_ready(
                project, command(candidate, "--project", project, "admin", "upgrade", "status", "--format=json")
            ),
            "completed bridge capabilities",
        )
        command(candidate, "agent", "stop", "--format=json")
        # A registered but detached Project must not count as ready. Restore
        # the same archive, then verify its proof through both status scopes.
        command(candidate, "agent", "stop", "--format=json", runtime=peer)
        archived = root / "archived-project"
        project.rename(archived)
        try:
            offline = command(candidate, "admin", "upgrade", "status", "--format=json")
            assert not offline["all_roots_complete"] and offline["inaccessible_projects"]
        finally:
            archived.rename(project)
        restored = command(candidate, "admin", "upgrade", "status", "--format=json")
        assert restored["all_roots_complete"] and not restored["inaccessible_projects"]
        selected = command(candidate, "--project", project, "admin", "upgrade", "status", "--format=json")
        assert selected["attempt_logs"]["state"] == "ready"
        # Old coordinators can still inspect their known journal. A returning
        # old ordinary writer must fail before it changes the Task namespace.
        direct = """from pathlib import Path
import sys
from qqtools.plugins.qexp.layout import load_root_config
from qqtools.plugins.qexp.runtime.upgrade.framework import UpgradeCoordinator
cfg = load_root_config(Path(sys.argv[1]), "probe", require_initialized=False)
status = UpgradeCoordinator(cfg).status()
assert not any(item["name"] == "standard-attempt-logs-v1" for item in status["migrations"])
from qqtools.plugins.qexp.runtime.locks import schema_writer_lock
try:
    with schema_writer_lock(cfg, require_narrow=True):
        raise AssertionError("released writer admitted after cutover")
except RuntimeError as exc:
    assert "standard-attempt-logs-v1" in str(exc), str(exc)
"""
        subprocess.run(
            [source.with_name("python"), "-I", "-c", direct, project / ".qexp"], cwd=root, env=env, check=True
        )
        tasks = project / ".qexp/tasks"
        original_tasks = set(tasks.iterdir())
        rejected = subprocess.run(
            [
                source,
                "--machine-runtime-root",
                machine,
                "--project",
                project,
                "submit",
                "--no-activate",
                "--format=json",
                "--",
                "true",
            ],
            env=env,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert rejected.returncode and set(tasks.iterdir()) == original_tasks, rejected.stdout
        submitted = command(candidate, "--project", project, "submit", "--no-activate", "--format=json", "--", "true")
        assert submitted["outcome"] == "committed"
        result = {"source": "1.3.34", "attempt_id": after["attempt_id"], "launches": 1, "phase": after["phase"]}
        if post_bridge is not None:
            post_submit = command(
                post_bridge, "--project", project, "submit", "--no-activate", "--format=json", "--", "true"
            )
            assert post_submit["outcome"] == "committed"
            logs = subprocess.run(
                [
                    post_bridge,
                    "--machine-runtime-root",
                    machine,
                    "--project",
                    project,
                    "logs",
                    record.parent.name,
                    "--attempt",
                    "1",
                ],
                cwd=root,
                env=env,
                capture_output=True,
                timeout=30,
            )
            assert (logs.returncode, logs.stdout) == (0, b"legacy runner finished\n"), logs
            result.update(
                target="post_bridge",
                direct_upgrade="rejected",
                submission=post_submit["outcome"],
                logs="original-bytes",
            )
        return result
    finally:
        release_marker.touch()
        try:
            command(candidate, "agent", "stop", "--format=json")
        finally:
            command(candidate, "agent", "stop", "--format=json", runtime=peer)


def _installed_identity(binary: Path) -> dict[str, str]:
    """Verify that a CLI and its imported package belong to a wheel installation."""
    executable = binary.absolute().resolve()
    interpreter = executable.with_name("python")
    probe = """
import importlib.metadata
import json
from pathlib import Path
import sys
import qqtools

distribution = importlib.metadata.distribution("qqtools")
cli = Path(sys.argv[1])
package = Path(qqtools.__file__).resolve()
files = {Path(distribution.locate_file(entry)).resolve() for entry in distribution.files or ()}
if not distribution.read_text("WHEEL") or cli not in files or package not in files:
    raise RuntimeError(f"{cli} and {package} must belong to the installed qqtools wheel")
print(json.dumps({
    "prefix": str(Path(sys.prefix).resolve()),
    "package": str(package),
}))
"""
    result = subprocess.run(
        [interpreter, "-I", "-c", probe, executable],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        timeout=10,
    )
    return json.loads(result.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-qexp", required=True, type=Path)
    sources = {
        "legacy_agent": "1.3.7",
        "schema5": "1.2.30",
        "schema6": "1.3.14",
        "activation": "1.3.15",
        "member_activation": "1.3.17",
    }
    for name, release in sources.items():
        parser.add_argument(
            f"--{name.replace('_', '-')}-python", required=True, type=Path, help=f"Interpreter with qqtools {release}"
        )
    parser.add_argument("--rolling-source-qexp", type=Path, required=True, help="Installed 1.3.34 CLI")
    parser.add_argument(
        "--post-bridge-qexp",
        type=Path,
        help="Optional installed CLI to qualify against the same state after the 1.3.35 bridge",
    )
    args = parser.parse_args()
    for binary, expected in ((args.candidate_qexp, "1.3.35"), (args.rolling_source_qexp, "1.3.34")):
        actual = subprocess.check_output(
            [
                binary.absolute().with_name("python"),
                "-I",
                "-c",
                "from importlib.metadata import version; print(version('qqtools'))",
            ],
            text=True,
            timeout=10,
        ).strip()
        if actual != expected:
            raise RuntimeError(f"Expected installed qqtools {expected} at {binary}, got {actual}")
    post_bridge = None
    if args.post_bridge_qexp is not None:
        if args.post_bridge_qexp.samefile(args.candidate_qexp):
            raise RuntimeError("Post-bridge qexp must be a separate executable from the bridge")
        bridge_identity = _installed_identity(args.candidate_qexp)
        post_identity = _installed_identity(args.post_bridge_qexp)
        if any(post_identity[key] == bridge_identity[key] for key in ("prefix", "package")):
            raise RuntimeError("Post-bridge qexp must resolve to a separate CLI and installed environment")
        post_bridge = args.post_bridge_qexp.resolve()
    for name, release in sources.items():
        with tempfile.TemporaryDirectory(prefix="qexp-bridge-") as directory:
            python = getattr(args, f"{name}_python").absolute()
            result = exercise(
                python,
                release,
                args.candidate_qexp.absolute(),
                Path(directory),
                args.schema6_python.absolute(),
                args.rolling_source_qexp.absolute(),
                post_bridge,
            )
            print(json.dumps(result), flush=True)
    with tempfile.TemporaryDirectory(prefix="qexp-bridge-live-") as directory:
        print(
            json.dumps(
                exercise_live_rollout(
                    args.rolling_source_qexp.absolute(),
                    args.candidate_qexp.absolute(),
                    Path(directory),
                    post_bridge=post_bridge,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
