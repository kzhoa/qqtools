"""Real-process regression coverage for agent lifecycle independence (LI-01..LI-09)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.lifecycle import (
    MachineAgentStartError,
    get_machine_agent_status,
    restart_machine_agent,
    start_machine_agent,
    stop_machine_agent,
)
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
from qqtools.plugins.qexp.commands.group import change_worker, create_group
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import machine_state_path
from qqtools.plugins.qexp.runtime.paths import attempt_path, local_paths, machine_runtime_paths, shared_paths
from qqtools.plugins.qexp.runtime.project_activation import publish_project_activation
from qqtools.plugins.qexp.runtime.resources.cpu_lane import set_cpu_lane_capacity
from qqtools.plugins.qexp.runtime.resources.reservations import active_reservations
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.scheduling.offline_authority import expire_claim
from tests.fixtures.qexp_legacy_ownership import persist_legacy_orphan
from tests.helpers.qexp.lifecycle import LifecycleBranch, LifecycleDeadline, LifecycleLab, wait_all
from tests.helpers.qexp.resources import TestResourceScope
from tests.helpers.qexp.worker_diagnostics import describe_project_io_workers

pytestmark = [pytest.mark.integration, pytest.mark.machine_lab]

CONVERGENCE_BUDGET_SECONDS = 15.0
PROCESS_START_BUDGET_SECONDS = 15.0
POLL_INTERVAL_SECONDS = 0.01


def _initialized_runtime(root: Path, *, agent_mode: str = "on_demand") -> MachineRuntime:
    runtime = MachineRuntime(root)
    initialize_machine(runtime, "gpu-1", agent_mode=agent_mode)
    return runtime


def _register_project(runtime: MachineRuntime, cfg: RootConfig):
    register_projects(runtime, [cfg.shared_root])
    return runtime.ensure_binding(cfg.shared_root, cfg.machine_name)[0]


@pytest.fixture(autouse=True)
def _isolated_visible_gpu(monkeypatch: pytest.MonkeyPatch, checkout_subprocess_env) -> None:
    """Give the real child agent one deterministic test-owned GPU."""
    monkeypatch.setenv("QEXP_VISIBLE_GPUS", "0")
    monkeypatch.setenv("PYTHONPATH", checkout_subprocess_env["PYTHONPATH"])


@pytest.fixture(autouse=True)
def _require_real_process_prerequisites() -> None:
    """Fail the lifecycle gate explicitly when its Linux boundary is unavailable."""
    if sys.platform != "linux":
        pytest.fail("LI-01..LI-08 unverified: qexp lifecycle requires a supported Linux host")


def _wait_for(
    predicate,
    *,
    timeout: float = CONVERGENCE_BUDGET_SECONDS,
    description: str = "lifecycle condition",
    on_timeout=None,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(POLL_INTERVAL_SECONDS)
    diagnostics = on_timeout() if on_timeout is not None else None
    suffix = f"; diagnostics={diagnostics}" if diagnostics is not None else ""
    raise AssertionError(f"{description} did not converge within {timeout:.1f}s{suffix}")


def _li03_timeout_diagnostics(cfg, runtime: MachineRuntime, task_id: str, process, *, observed: Path) -> dict:
    """Capture the state needed to distinguish lease recovery from agent startup delay."""
    try:
        task = load_task(cfg, task_id)
        task_state = {
            "projection": task.state.get("projection"),
            "reason": task.state.get("reason"),
            "attempt": task.attempt_control,
            "claim": task.claim_control.get("active_claim"),
        }
    except Exception as exc:  # diagnostics must not hide the original timeout
        task_state = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        agent = get_machine_agent_status(runtime)
    except Exception as exc:
        agent = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        reservations = active_reservations(runtime.root)
    except Exception as exc:
        reservations = {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "task": task_state,
        "agent": agent,
        "reservations": reservations,
        "process": {"pid": process.pid, "returncode": process.poll()},
        "peer_observed": observed.exists(),
    }


def _create_case(
    tmp_path: Path,
    *,
    exit_code: int = 0,
    seconds: float = 1.0,
    should_wait: bool = False,
):
    project_root = tmp_path / "project"
    shared_root = project_root / ".qexp"
    cfg = init_shared_root(shared_root, "gpu-1", agent_mode="daemon", runtime_root=tmp_path / "legacy")
    runtime = _initialized_runtime(tmp_path / "machine-runtime", agent_mode="daemon")
    _register_project(runtime, cfg)
    marker = tmp_path / "launch-count"
    command = [
        sys.executable,
        "-c",
        (
            "from pathlib import Path\nimport time\n"
            f"p=Path({str(marker)!r})\n"
            "p.write_text(str(int(p.read_text()) + 1) if p.exists() else '1')\n"
            "deadline=time.monotonic()+60\n"
            f"while {should_wait!r} and not p.with_suffix('.finish').exists():\n"
            "    if time.monotonic()>deadline: raise SystemExit(99)\n"
            "    p.with_suffix('.progress').write_text(str(time.monotonic()))\n"
            "    time.sleep(0.01)\n"
            f"time.sleep({0 if should_wait else seconds!r})\nraise SystemExit({exit_code})"
        ),
    ]
    task = submit(cfg, command, working_dir=project_root)
    process = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
    return cfg, runtime, task, marker, process


def _start_case(
    tmp_path: Path,
    *,
    exit_code: int = 0,
    seconds: float = 1.0,
    should_wait: bool = False,
):
    return _create_case(tmp_path, exit_code=exit_code, seconds=seconds, should_wait=should_wait)


def _wait_running(cfg, task_id: str, marker: Path | None = None, *, on_timeout=None) -> None:
    def is_running_and_observed() -> bool:
        if load_task(cfg, task_id).state["projection"] != "running":
            return False
        return marker is None or marker.exists()

    def startup_diagnostics():
        # Resource teardown removes these records, so retain failure-boundary truth.
        try:
            task = load_task(cfg, task_id)
            number = task.attempt_control.get("current_attempt_number")
            path = attempt_path(cfg.shared_root, task_id, number) if number is not None else None
            return {
                "agent_diagnostics": on_timeout() if on_timeout is not None else None,
                "task_state": task.state,
                "claim": task.claim_control,
                "attempt_control": task.attempt_control,
                "attempt": read_json(path) if path is not None and path.exists() else None,
                "launch_marker": marker.read_text() if marker is not None and marker.exists() else None,
            }
        except Exception as exc:  # retain the original timeout if diagnostics fail
            return {"error": f"{type(exc).__name__}: {exc}"}

    _wait_for(
        is_running_and_observed,
        timeout=PROCESS_START_BUDGET_SECONDS,
        description=f"Task {task_id} running and observed",
        on_timeout=startup_diagnostics,
    )


def _terminal_timeout_diagnostics(
    cfg,
    runtime: MachineRuntime,
    task_id: str,
    process=None,
    *,
    marker: Path | None = None,
) -> dict:
    """Capture bounded task, agent, reservation, and local supervision state on terminal wait timeout."""
    diag: dict = {}
    try:
        task = load_task(cfg, task_id)
        number = task.attempt_control.get("current_attempt_number")
        attempt_id = task.attempt_control.get("current_attempt_id") or (
            f"{task_id}-attempt-{number}" if number is not None else None
        )
        diag["task"] = {
            "projection": task.state.get("projection"),
            "reason": task.state.get("reason"),
            "attempt_control": task.attempt_control,
            "claim": task.claim_control.get("active_claim"),
        }
    except Exception as exc:
        diag["task"] = {"error": f"{type(exc).__name__}: {exc}"}
        attempt_id = None
    try:
        diag["agent"] = get_machine_agent_status(runtime)
    except Exception as exc:
        diag["agent"] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        diag["reservations"] = active_reservations(runtime.root)
    except Exception as exc:
        diag["reservations"] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        _, bindings = runtime.load_registry_snapshot()
        binding = next((b for b in bindings if b.shared_root == cfg.shared_root), None)
        if binding is not None and attempt_id is not None:
            paths = local_paths(runtime.project_paths(binding.project_id)["root"])
            manifest_path = paths["processes"] / f"{attempt_id}.json"
            obs_path = paths["observations"] / f"{attempt_id}.json"
            manifest = read_json(manifest_path).get("process", {}) if manifest_path.exists() else None
            diag["local_evidence"] = {
                "manifest": (
                    {
                        k: manifest.get(k)
                        for k in ("fencing_token", "authority_state", "observed_state", "reservation_id")
                    }
                    if isinstance(manifest, dict)
                    else None
                ),
                "observation_exists": obs_path.exists(),
                "snapshot_observation_exists": (
                    runtime.project_paths(binding.project_id)["root"] / "snapshot-observation.json"
                ).exists(),
            }
    except Exception as exc:
        diag["local_evidence"] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        executor = ProjectIOExecutor(runtime, runtime_id=runtime.observe_instance_id())
        diag["project_io"] = {
            "unresolved": [
                {"operation_kind": req.operation_kind, "request_id": req.request_id, "project_id": req.project_id}
                for req in executor.unresolved_requests()[:8]
            ],
            "status": executor.status_view(),
        }
    except Exception as exc:
        diag["project_io"] = {"error": f"{type(exc).__name__}: {exc}"}
    if process is not None:
        diag["process"] = {"pid": process.pid, "returncode": process.poll()}
    if marker is not None:
        diag["launch_marker"] = marker.read_text(encoding="utf-8") if marker.exists() else None
    return diag


def _wait_terminal(cfg, task_id: str, *, on_timeout=None) -> object:
    _wait_for(
        lambda: load_task(cfg, task_id).state["projection"] in {"succeeded", "failed", "cancelled"},
        description=f"Task {task_id} terminal projection",
        on_timeout=on_timeout,
    )
    return load_task(cfg, task_id)


def test_real_agent_two_hung_worker_primary_and_renewal_qualification(tmp_path: Path) -> None:
    """Qualify the published two-hung-worker/default-loop latency baseline."""
    runtime = _initialized_runtime(tmp_path / "machine-runtime", agent_mode="daemon")
    healthy_cfg = init_shared_root(
        tmp_path / "healthy" / ".qexp",
        "gpu-1",
        agent_mode="daemon",
        runtime_root=tmp_path / "healthy-legacy",
    )
    healthy = _register_project(runtime, healthy_cfg)
    blocked: list[tuple[object, object, Path, Path]] = []
    for index in range(2):
        cfg = init_shared_root(
            tmp_path / f"blocked-{index}" / ".qexp",
            "gpu-1",
            agent_mode="daemon",
            runtime_root=tmp_path / f"blocked-{index}-legacy",
        )
        binding = _register_project(runtime, cfg)
        schema = shared_paths(cfg.shared_root)["schema"] / "version.json"
        blocked.append((cfg, binding, schema, schema.with_suffix(".qualification-held")))
    set_cpu_lane_capacity(runtime.root, capacity=1)

    running_marker = tmp_path / "running"
    running_finish = tmp_path / "running.finish"
    running = submit(
        healthy_cfg,
        [
            sys.executable,
            "-c",
            (
                "from pathlib import Path\nimport time\n"
                f"marker=Path({str(running_marker)!r}); finish=Path({str(running_finish)!r})\n"
                "marker.touch()\n"
                "deadline=time.monotonic()+90\n"
                "while not finish.exists():\n"
                "    if time.monotonic()>deadline: raise SystemExit(99)\n"
                "    time.sleep(0.02)\n"
            ),
        ],
        working_dir=healthy_cfg.project_root,
    )
    qualifying_agent: subprocess.Popen | None = None
    primary_finish = tmp_path / "primary.finish"
    foreground_hold = tmp_path / "foreground-hold"
    background_arm = tmp_path / "background-arm"
    background_started = tmp_path / "background-started"
    measurement_gate = tmp_path / "measurement-gate"
    trace = tmp_path / "worker-trace.jsonl"
    try:
        agent_script = r'''
import sys
from pathlib import Path
from qqtools.plugins.qexp.agent.lifecycle import run_machine_agent_loop
from qqtools.plugins.qexp.agent.project_io.admission import ProjectIOAdmission
from qqtools.plugins.qexp.agent.project_io import pool

root, healthy, foreground_hold, background_arm, background_started, measurement_gate, trace = sys.argv[1:]
foreground_hold = Path(foreground_hold)
measurement_gate = Path(measurement_gate)

real_offer = ProjectIOAdmission.offer
def offer(self, intent, action):
    if (
        foreground_hold.exists()
        and intent.owner[1] == healthy
        and intent.service_class in {"authority", "primary"}
        and not measurement_gate.exists()
    ):
        return None
    return real_offer(self, intent, action)
ProjectIOAdmission.offer = offer

pool_worker_wrapper = r"""
import json, os, sys, time
from pathlib import Path
from qqtools.plugins.qexp.agent.project_io import worker as worker_mod
from qqtools.plugins.qexp.runtime.paths import machine_runtime_paths, shared_paths
from qqtools.plugins.qexp.runtime.store import read_json

healthy, background_arm, background_started, measurement_gate, trace, *worker_args = sys.argv[1:]
background_operations = {
    "upgrade_service", "submission_control_service", "observation_service",
    "machine_snapshot_publish", "activation_observe",
    "activation_consumer_register", "activation_consumer_ack",
}

real_run = worker_mod._run
def run(root, request_id, **kwargs):
    request_path = machine_runtime_paths(root)["project_io_requests"] / f"{request_id}.json"
    req = read_json(request_path)["project_io_request"]
    if req["project_id"] != healthy:
        # Exercise the blocked I/O boundary even when the operation uses cached schema state.
        schema = shared_paths(Path(req["canonical_shared_root"]))["schema"] / "version.json"
        schema.read_bytes()
        return real_run(root, request_id, **kwargs)

    began = time.monotonic()
    hold = False
    if req["operation_kind"] in background_operations and Path(background_arm).exists():
        try:
            fd = os.open(background_started, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            pass
        else:
            os.close(fd)
            hold = True
    try:
        if hold:
            deadline = time.monotonic() + 5
            while not Path(measurement_gate).exists():
                if time.monotonic() >= deadline:
                    raise SystemExit(98)
                time.sleep(0.005)
        return real_run(root, request_id, **kwargs)
    finally:
        with Path(trace).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "project_id": req["project_id"],
                "operation_kind": req["operation_kind"],
                "started_at": began,
                "qualification_background": hold,
                "elapsed_seconds": time.monotonic() - began,
            }, sort_keys=True) + "\n")

worker_mod._run = run
raise SystemExit(worker_mod.main(worker_args))
"""

real_popen = pool.subprocess.Popen
def popen(command, *args, **kwargs):
    if command[1:3] == ["-m", "qqtools.plugins.qexp.agent.project_io_worker"] and "--pool-fd" in command:
        command = [
            command[0], "-c", pool_worker_wrapper, healthy, background_arm, background_started,
            str(measurement_gate), trace, *command[3:]
        ]
    return real_popen(command, *args, **kwargs)
pool.subprocess.Popen = popen

run_machine_agent_loop(root, available_gpus=[0])
'''
        qualifying_agent = subprocess.Popen(
            [
                sys.executable,
                "-c",
                agent_script,
                str(runtime.root),
                healthy.project_id,
                str(foreground_hold),
                str(background_arm),
                str(background_started),
                str(measurement_gate),
                str(trace),
            ],
            start_new_session=True,
        )
        _wait_for(
            lambda: (
                load_task(healthy_cfg, running.task_id).state["projection"] == "running" and running_marker.exists()
            ),
            timeout=45,
            description="qualification setup running Attempt",
        )
        expected_projects = {healthy.project_id, *(item[1].project_id for item in blocked)}
        _wait_for(
            lambda: expected_projects.issubset(set(get_machine_agent_status(runtime)["reconciled_project_ids"])),
            timeout=45,
            description="current-agent recovery for every qualification binding",
        )
        foreground_hold.touch()
        executor_paths = machine_runtime_paths(runtime.root)

        def prior_renewal_is_drained() -> bool:
            for path in executor_paths["project_io_requests"].glob("*.json"):
                try:
                    request = read_json(path)["project_io_request"]
                except FileNotFoundError:
                    continue
                if request["project_id"] == healthy.project_id and request["operation_kind"] == "authority_renewal":
                    return False
            return True

        # A foreground grant already in flight when the hold is armed must not
        # satisfy the later measurement using a pre-measurement lease change.
        _wait_for(prior_renewal_is_drained, description="prior renewal fully consumed")
        before_expiry = load_task(healthy_cfg, running.task_id).claim_control["active_claim"]["lease_expires_at"]
        # The default lease policy renews after ten seconds. Hold only new
        # foreground grants so the exact running Attempt is due at measurement.
        time.sleep(10.1)

        primary_marker = tmp_path / "primary"
        primary = submit(
            healthy_cfg,
            [
                sys.executable,
                "-c",
                (
                    "from pathlib import Path\nimport time\n"
                    f"marker=Path({str(primary_marker)!r}); finish=Path({str(primary_finish)!r})\n"
                    "marker.touch()\n"
                    "deadline=time.monotonic()+60\n"
                    "while not finish.exists():\n"
                    "    if time.monotonic()>deadline: raise SystemExit(99)\n"
                    "    time.sleep(0.02)\n"
                ),
            ],
            working_dir=healthy_cfg.project_root,
            requested_gpus=0,
            requested_cpus=1,
        )
        for blocked_cfg, _binding, schema, saved in blocked:
            schema.rename(saved)
            os.mkfifo(schema)
            publish_project_activation(blocked_cfg, "latency_qualification")
        with runtime.agent_lifecycle_guard():
            runtime.activation_wake.publish_locked()
        executor_paths = machine_runtime_paths(runtime.root)

        def held_project_ids() -> set[str]:
            held_ids: set[str] = set()
            for path in executor_paths["project_io_requests"].glob("*.json"):
                try:
                    request = read_json(path)["project_io_request"]
                except (OSError, KeyError, TypeError, ValueError):
                    continue
                if (executor_paths["project_io_processes"] / path.name).exists():
                    held_ids.add(request["project_id"])
            return held_ids

        blocked_ids = {item[1].project_id for item in blocked}
        _wait_for(
            lambda: blocked_ids.issubset(held_project_ids()),
            timeout=30,
            description="two held qualification workers",
            on_timeout=lambda: describe_project_io_workers(ProjectIOExecutor(runtime)),
        )
        background_arm.touch()
        _wait_for(
            background_started.exists,
            timeout=30,
            description="one already-running healthy background request",
        )
        assert blocked_ids.issubset(held_project_ids())
        measured_at = time.monotonic()
        measurement_gate.touch()

        def completed_healthy_timings() -> list[dict]:
            lines = trace.read_text().splitlines(keepends=True) if trace.exists() else []
            timings = [json.loads(line) for line in lines if line.endswith("\n")]
            return [
                item
                for item in timings
                if item["project_id"] == healthy.project_id
                and (item["qualification_background"] or item["started_at"] >= measured_at)
            ]

        def primary_admitted_and_running_renewed() -> bool:
            primary_task = load_task(healthy_cfg, primary.task_id)
            running_task = load_task(healthy_cfg, running.task_id)
            claim = primary_task.claim_control.get("active_claim")
            renewed_expiry = running_task.claim_control["active_claim"]["lease_expires_at"]
            reservations = active_reservations(runtime.root)
            process_path = local_paths(runtime.project_paths(healthy.project_id)["root"])["processes"] / (
                f"{running_task.attempt_control['current_attempt_id']}.json"
            )
            local_expiry = read_json(process_path)["process"].get("lease_expires_at")
            kinds = {item["operation_kind"] for item in completed_healthy_timings()}
            return (
                isinstance(claim, dict)
                and any(item.get("task_id") == primary.task_id for item in reservations)
                and renewed_expiry == before_expiry is None
                and running_task.claim_control["active_claim"]["authority_mode"] == "holder_bound"
                and local_expiry == renewed_expiry
                and {"scheduler_claim", "authority_renewal"} <= kinds
            )

        _wait_for(
            primary_admitted_and_running_renewed,
            timeout=15,
            description="exact primary admission and applied running-Attempt renewal",
            on_timeout=lambda: {
                "primary": load_task(healthy_cfg, primary.task_id).to_dict(),
                "running": load_task(healthy_cfg, running.task_id).to_dict(),
                "held_projects": sorted(held_project_ids()),
                "trace": trace.read_text() if trace.exists() else "",
            },
        )
        assert time.monotonic() - measured_at <= 15
        assert blocked_ids.issubset(held_project_ids())
        healthy_timings = completed_healthy_timings()
        assert healthy_timings
        assert max(item["elapsed_seconds"] for item in healthy_timings) <= 2.0
        kinds = {item["operation_kind"] for item in healthy_timings}
        assert kinds & {
            "upgrade_service",
            "submission_control_service",
            "observation_service",
            "machine_snapshot_publish",
            "activation_observe",
            "activation_consumer_register",
            "activation_consumer_ack",
        }
        assert "scheduler_claim" in kinds
        assert "authority_renewal" in kinds
    finally:
        measurement_gate = tmp_path / "measurement-gate"
        measurement_gate.touch()
        running_finish.touch()
        primary_finish.touch()
        try:
            stop_machine_agent(runtime)
        except (OSError, RuntimeError, ValueError):
            pass
        for process in (qualifying_agent,):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=8)
        for _cfg, _binding, schema, saved in blocked:
            if schema.exists():
                schema.unlink()
            if saved.exists():
                saved.rename(schema)


@pytest.mark.parametrize(
    ("binding_count", "intent_window"),
    [
        pytest.param(1, 64, id="1"),
        pytest.param(2, 64, id="2"),
        pytest.param(3, 2, id="3-window-2"),
        pytest.param(8, 64, marks=pytest.mark.stress, id="8"),
        pytest.param(65, 64, marks=pytest.mark.stress, id="65"),
    ],
)
def test_real_agent_healthy_binding_scale_preserves_incumbent_progress(
    tmp_path: Path,
    binding_count: int,
    intent_window: int,
) -> None:
    """Qualify mixed scheduling, supervision, and background progress at scale."""
    from qqtools.plugins.qexp.runtime.lease import LeasePolicy, save_lease_policy

    runtime = _initialized_runtime(tmp_path / "machine-runtime", agent_mode="daemon")
    case_deadline = time.monotonic() + 600

    def remaining_seconds():
        return max(0.0, case_deadline - time.monotonic())

    configs = []
    first_markers = []
    for index in range(binding_count):
        cfg = init_shared_root(
            tmp_path / f"project-{index:02d}" / ".qexp",
            "gpu-1",
            agent_mode="daemon",
            runtime_root=tmp_path / f"legacy-{index:02d}",
        )
        if binding_count == 65:
            # Keep this scale qualification about bounded-window fairness. Each
            # fresh registration is still due immediately under this policy and
            # must complete one isolated renewal, while dedicated short-lease
            # tests retain the default-cadence saturation and expiry coverage.
            save_lease_policy(cfg, LeasePolicy(ttl_seconds=14_400, renew_interval_seconds=7_200.0))
        _register_project(runtime, cfg)
        configs.append(cfg)
    set_cpu_lane_capacity(runtime.root, capacity=min(4, binding_count))
    if intent_window == 64:
        process = start_machine_agent(runtime, available_gpus=[], loop_interval=0.05)
    else:
        # Exercise a real agent, worker processes, runners, and durable state
        # across the same bounded-window boundary without 130 training launches.
        agent_script = """
import sys
from qqtools.plugins.qexp.agent.project_io import admission as project_io_admission
from qqtools.plugins.qexp.agent.project_io import controller as project_io_controller
from qqtools.plugins.qexp.agent.lifecycle import run_machine_agent_loop
project_io_admission._MAX_PENDING_INTENTS = int(sys.argv[2])
project_io_controller._MAX_RETAINED_SCHEDULER_INTENTS = int(sys.argv[2])
run_machine_agent_loop(sys.argv[1], available_gpus=[], loop_interval=0.05)
"""
        process = subprocess.Popen(
            [sys.executable, "-c", agent_script, str(runtime.root), str(intent_window)], start_new_session=True
        )
    first_tasks = []
    second_tasks = []
    try:
        expected = {binding.project_id for binding in runtime.load_registry()[1]}
        _wait_for(
            lambda: expected.issubset(set(get_machine_agent_status(runtime)["reconciled_project_ids"])),
            timeout=remaining_seconds(),
            description=f"real-agent recovery for every one of {binding_count} bindings",
        )
        first_entries = list(enumerate(configs))
        for index, cfg in first_entries:
            marker = tmp_path / f"first-{index:02d}"
            first_tasks.append(
                (
                    cfg,
                    submit(
                        cfg,
                        [sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()"],
                        working_dir=cfg.project_root,
                        requested_gpus=0,
                        requested_cpus=1,
                    ),
                    marker,
                )
            )
            first_markers.append(marker)
        # Add a second attempt-bearing Task while the first roster still
        # contains continuously eligible incumbents. Repeating every owner,
        # including the one initially outside the configured intent window, proves that
        # a continuing arrival wave cannot strand an incumbent after its first
        # scheduling/supervision cycle.
        _wait_for(
            lambda: any(marker.exists() for marker in first_markers),
            timeout=remaining_seconds(),
            description=f"first scheduling result across {binding_count} bindings",
        )
        second_entries = list(enumerate(configs))
        for index, cfg in second_entries:
            marker = tmp_path / f"second-{index:02d}"
            second_tasks.append(
                (
                    cfg,
                    submit(
                        cfg,
                        [sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()"],
                        working_dir=cfg.project_root,
                        requested_gpus=0,
                        requested_cpus=1,
                    ),
                    marker,
                )
            )

        def every_task_succeeded() -> bool:
            return all(
                load_task(cfg, task.task_id).state["projection"] == "succeeded" for cfg, task, _marker in first_tasks
            ) and all(load_task(cfg, task.task_id).state["projection"] == "succeeded" for cfg, task, _ in second_tasks)

        _wait_for(
            every_task_succeeded,
            timeout=remaining_seconds(),
            description=f"scale-{binding_count} scheduling and supervision results",
        )
        assert all(marker.exists() for marker in first_markers)
        assert all(marker.exists() for _cfg, _task, marker in second_tasks)

        # The submitted work above activates every binding. Prove background
        # publication reaches every incumbent while two full scheduling and
        # supervision waves share the bounded executor.
        _wait_for(
            lambda: all(machine_state_path(cfg, "agent.json").exists() for cfg in configs),
            timeout=remaining_seconds(),
            description=f"background snapshots for activated bindings at scale {binding_count}",
        )

        status = get_machine_agent_status(runtime)
        assert expected.issubset(set(status["reconciled_project_ids"]))
        selected_roots = {str(cfg.shared_root) for cfg, _task, _marker in first_tasks}
        _wait_for(
            lambda: (
                not any(record.get("shared_root") in selected_roots for record in active_reservations(runtime.root))
            ),
            timeout=min(30, remaining_seconds()),
            description="scale qualification target reservation cleanup",
        )
    finally:
        try:
            stop_machine_agent(runtime, timeout=10)
        except (OSError, RuntimeError, TimeoutError):
            if process.poll() is None:
                process.kill()
        process.wait(timeout=10)


def _cleanup(runtime: MachineRuntime, process: subprocess.Popen) -> None:
    try:
        if get_machine_agent_status(runtime)["is_running"]:
            stop_machine_agent(runtime, timeout=5.0)
    except (OSError, RuntimeError, TimeoutError):
        if process.poll() is None:
            process.kill()
    process.wait(timeout=5)


def test_stopped_home_task_is_offered_and_executed_by_only_helper_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    cfg = init_shared_root(project / ".qexp", "g2", runtime_root=tmp_path / "bootstrap")
    create_group(cfg, "elapsed")
    change_worker(cfg, "elapsed", "g8", "add")
    home_scope = TestResourceScope.create(tmp_path / "hosts", "g2")
    helper_scope = TestResourceScope.create(tmp_path / "hosts", "g8")
    home_runtime = MachineRuntime(home_scope.runtime_root)
    initialize_machine(home_runtime, "g2", agent_mode="daemon")
    register_projects(home_runtime, [cfg.shared_root])
    helper_runtime = MachineRuntime(helper_scope.runtime_root)
    initialize_machine(helper_runtime, "g8", agent_mode="daemon")
    register_projects(helper_runtime, [cfg.shared_root])
    home_lab = LifecycleLab(home_runtime, [0])
    helper_lab = LifecycleLab(helper_runtime, [0])
    marker = tmp_path / "helper-executed"
    started = marker.with_suffix(".started")
    finish = marker.with_suffix(".finish")

    def start_host(lab, scope):
        # Independent TMPDIR/HOME simulate separate hosts before child import,
        # including separate machine-wide scheduler authority locks.
        with monkeypatch.context() as patch:
            environment = scope.child_environment()
            for name in (
                "TMPDIR",
                "TMP",
                "TEMP",
                "HOME",
                "XDG_CACHE_HOME",
                "XDG_CONFIG_HOME",
                "XDG_DATA_HOME",
                "QEXP_MACHINE_RUNTIME_ROOT",
            ):
                patch.setenv(name, environment[name])
            process = lab.start_agent()
        scope.record_resource("participant", {"pid": process.pid, "process_group_id": process.pid})

    try:
        startup_deadline = LifecycleDeadline.after(30)
        start_host(home_lab, home_scope)
        start_host(helper_lab, helper_scope)
        wait_all(
            {
                "group-authority-active": lambda: (
                    get_machine_agent_status(helper_runtime)["projects"][0]["group_authority"]["state"] == "active"
                ),
                "home-recovery-captured": lambda: (
                    get_machine_agent_status(home_runtime)["projects"][0]["recovery_capture"]["state"] == "captured"
                ),
                "helper-recovery-captured": lambda: (
                    get_machine_agent_status(helper_runtime)["projects"][0]["recovery_capture"]["state"] == "captured"
                ),
            },
            deadline=startup_deadline,
            stage="initial-registration-preparation",
        )
        home_lab.stop_agent()
        helper_lab.stop_agent()
        assert not get_machine_agent_status(home_runtime)["is_running"]
        task = submit(
            cfg,
            [
                sys.executable,
                "-c",
                "from pathlib import Path\nimport time\n"
                f"started=Path({str(started)!r})\n"
                "started.write_text(str(int(started.read_text()) + 1) if started.exists() else '1')\n"
                "deadline=time.monotonic()+60\n"
                f"while not Path({str(finish)!r}).exists():\n"
                "    if time.monotonic()>deadline: raise SystemExit(99)\n"
                "    time.sleep(0.01)\n"
                f"Path({str(marker)!r}).write_text('executed')\n",
            ],
            working_dir=project,
            group="elapsed",
            sharing_mode="spillover",
            offer_after_seconds=0,
        )
        assert task.placement_runtime["queue_scope"] == "home"
        helper_lab.add_branch(LifecycleBranch("elapsed", cfg, task, started))
        launch_deadline = LifecycleDeadline.after(30)
        start_host(helper_lab, helper_scope)
        helper_lab.wait_running(
            deadline=launch_deadline,
            on_timeout=lambda: {
                "task": load_task(cfg, task.task_id).to_dict(),
                "helper": get_machine_agent_status(helper_runtime),
            },
        )
        terminal_deadline = LifecycleDeadline.after(15)
        finish.touch()
        helper_lab.wait_terminal(
            {"elapsed": "succeeded"},
            deadline=terminal_deadline,
            on_timeout=lambda: {
                "task": load_task(cfg, task.task_id).to_dict(),
                "helper": get_machine_agent_status(helper_runtime),
            },
        )
        stored = load_task(cfg, task.task_id)
        assert stored.placement_runtime["offered_by"] == "g8"
        assert stored.placement_runtime["offer_reason"] == "elapsed"
        attempt = read_json(attempt_path(cfg.shared_root, task.task_id, 1))["attempt"]
        assert attempt["machine_name"] == "g8"
        assert stored.attempt_control["next_attempt_number"] == 2
        assert started.read_text() == "1"
        assert marker.read_text() == "executed"
        assert not get_machine_agent_status(home_runtime)["is_running"]
        deadline = shared_paths(cfg.shared_root)["offer_deadlines"] / f"{task.task_id}.json"
        assert not deadline.exists() and not deadline.is_symlink()
        wait_all(
            {"helper-reservations-released": lambda: not active_reservations(helper_runtime.root)},
            deadline=terminal_deadline,
        )
    finally:
        finish.touch()
        try:
            helper_lab.close()
        finally:
            home_lab.close()
            assert TestResourceScope.cleanup_violations(tmp_path) == []


@pytest.mark.parametrize("is_sighup", [False, True], ids=["agent-stop", "sighup"])
def test_li01_training_remains_live_and_is_not_relaunched(tmp_path: Path, is_sighup: bool) -> None:
    cfg, runtime, task, marker, process = _start_case(tmp_path, should_wait=True)
    try:
        _wait_running(cfg, task.task_id, marker)
        attempt_id = load_task(cfg, task.task_id).attempt_control["current_attempt_id"]
        assert isinstance(attempt_id, str)
        attempt_file = attempt_path(cfg.shared_root, task.task_id, 1)
        _wait_for(lambda: read_json(attempt_file)["attempt"]["process"].get("process_group_id") is not None)
        original_process = read_json(attempt_file)["attempt"]["process"]
        _wait_for(marker.exists, timeout=5.0)
        if is_sighup:
            process.send_signal(signal.SIGHUP)
            assert process.wait(timeout=10) == 0
            summary = get_machine_agent_status(runtime)["diagnostics"]["summary"]
            assert summary["reason"] == "stopped_by_signal"
            assert summary["handled_signal"] == signal.SIGHUP
        else:
            stop_machine_agent(runtime)
        progress = marker.with_suffix(".progress")
        _wait_for(progress.exists)
        previous = progress.read_text()
        _wait_for(lambda: progress.read_text() not in {"", previous})
        assert len(active_reservations(runtime.root)) == 1
        assert marker.read_text(encoding="utf-8") == "1"
        restarted = restart_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
        marker.with_suffix(".finish").touch()
        terminal = _wait_terminal(cfg, task.task_id)
        assert terminal.attempt_control["next_attempt_number"] == 2
        assert marker.read_text(encoding="utf-8") == "1"
        assert restarted.pid != process.pid
        attempt = read_json(attempt_path(cfg.shared_root, task.task_id, 1))["attempt"]
        assert attempt["attempt_id"] == attempt_id
        for key in ("wrapper_pid", "wrapper_start_time_ticks", "process_group_id", "process_group_start_time_ticks"):
            assert attempt["process"][key] == original_process[key]
    finally:
        _cleanup(runtime, process)


def test_li02_offline_completion_preserves_exit_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QEXP_VISIBLE_GPUS", "0,1")
    project_root = tmp_path / "project"
    cfg = init_shared_root(project_root / ".qexp", "gpu-1", agent_mode="daemon", runtime_root=tmp_path / "legacy")
    runtime = _initialized_runtime(tmp_path / "machine-runtime", agent_mode="daemon")
    binding = _register_project(runtime, cfg)
    paths = local_paths(runtime.project_paths(binding.project_id)["root"])
    branches = []
    for name, exit_code, phase in (("success", 0, "succeeded"), ("failure", 7, "failed")):
        marker = tmp_path / name
        command = [
            sys.executable,
            "-c",
            (
                "from pathlib import Path\nimport time\n"
                f"p=Path({str(marker)!r})\np.write_text('1')\n"
                "deadline=time.monotonic()+60\n"
                "while not p.with_suffix('.finish').exists():\n"
                "    if time.monotonic()>deadline: raise SystemExit(99)\n"
                "    time.sleep(0.01)\n"
                f"raise SystemExit({exit_code})"
            ),
        ]
        task = submit(cfg, command, working_dir=project_root)
        branches.append((name, exit_code, phase, task, marker))
    process = start_machine_agent(runtime, available_gpus=[0, 1], loop_interval=0.1)
    try:
        wait_all(
            {
                f"running:{name}": lambda task=task, marker=marker: (
                    load_task(cfg, task.task_id).state["projection"] == "running" and marker.exists()
                )
                for name, _exit_code, _phase, task, marker in branches
            }
        )
        attempts = {
            name: load_task(cfg, task.task_id).attempt_control["current_attempt_id"]
            for name, _exit_code, _phase, task, _marker in branches
        }
        stop_machine_agent(runtime)
        for _name, _exit_code, _phase, _task, marker in branches:
            marker.with_suffix(".finish").touch()
        wait_all(
            {
                f"observation:{name}": lambda name=name: (paths["observations"] / f"{attempts[name]}.json").exists()
                for name, _exit_code, _phase, _task, _marker in branches
            }
        )
        assert all(load_task(cfg, task.task_id).state["projection"] == "running" for *_, task, _ in branches)
        start = time.monotonic()
        restarted = start_machine_agent(runtime, available_gpus=[0, 1], loop_interval=0.1)
        wait_all(
            {
                f"terminal:{name}": lambda task=task, phase=phase: (
                    load_task(cfg, task.task_id).state["projection"] == phase
                )
                for name, _exit_code, phase, task, _marker in branches
            }
        )
        _wait_for(
            lambda: not active_reservations(runtime.root),
            timeout=max(0, CONVERGENCE_BUDGET_SECONDS - (time.monotonic() - start)),
        )
        assert time.monotonic() - start <= CONVERGENCE_BUDGET_SECONDS
        for name, exit_code, phase, task, marker in branches:
            assert load_task(cfg, task.task_id).state["projection"] == phase
            attempt = read_json(attempt_path(cfg.shared_root, task.task_id, 1))["attempt"]
            assert attempt["result"]["exit_code"] == exit_code, name
            assert marker.read_text(encoding="utf-8") == "1", name
        assert active_reservations(runtime.root) == []
        stop_machine_agent(runtime)
        restarted.wait(timeout=5)
    finally:
        for _name, _exit_code, _phase, _task, marker in branches:
            marker.with_suffix(".finish").touch()
        _cleanup(runtime, process)


def test_agent_projects_both_progress_versions_through_isolated_transactions(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.observer import inspect_task
    from qqtools.plugins.qexp.progress_policy import set_progress_policy
    from qqtools.plugins.qexp.runtime.submission import submit_specs

    project_root = tmp_path / "project"
    cfg = init_shared_root(project_root / ".qexp", "gpu-1", agent_mode="daemon", runtime_root=tmp_path / "legacy")
    runtime = _initialized_runtime(tmp_path / "machine-runtime", agent_mode="daemon")
    binding = _register_project(runtime, cfg)
    set_progress_policy(cfg.shared_root, 1)
    marker = tmp_path / "producer"
    command = [
        sys.executable,
        "-c",
        (
            "from pathlib import Path\nimport time\nfrom qqtools.qexp import progress\n"
            "def report(number):\n"
            "    assert progress.update(stage='train' if number==1 else 'done', current=number, total=2, "
            "unit='step', metrics={'loss':1/number}, "
            "overall=progress.Counter(current=number,total=2,unit='step',label='Training'))\n"
            "    progress.flush(timeout=1)\n"
            f"marker=Path({str(marker)!r})\nreport(1)\nmarker.write_text('1')\n"
            "deadline=time.monotonic()+120\n"
            "while not marker.with_suffix('.finish').exists():\n"
            "    if time.monotonic()>deadline: raise SystemExit(99)\n"
            "    time.sleep(0.02)\n"
            "report(2)\n"
        ),
    ]
    task = submit_specs(cfg, [{"command": command, "working_directory": str(project_root), "live_progress": True}])[0]
    process = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
    try:
        _wait_running(cfg, task.task_id, marker)

        def all_reports(current: int) -> bool:
            view = inspect_task(cfg, task.task_id)
            progress = view["progress_scoped"].get("progress", {})
            return (
                progress.get("overall", {}).get("current") == current
                and progress.get("activity", {}).get("current") == current
            )

        _wait_for(
            lambda: all_reports(1),
            timeout=45,
            description="live scoped progress projection",
            on_timeout=lambda: inspect_task(cfg, task.task_id),
        )
        view = inspect_task(cfg, task.task_id)
        scoped = view["progress_scoped"]
        assert scoped["status"] == "available"
        assert scoped["protocol_version"] == 3
        assert scoped["progress"]["metrics"] == {"loss": 1.0}
        assert scoped["progress"]["activity"]["stage"] == "train"
        assert scoped["progress"]["overall"]["label"] == "Training"
        assert view["selected_progress_protocol_version"] == 3
        assert view["progress"]["status"] == "unavailable"
        assert view["progress_extended"]["status"] == "unavailable"
        assert view["selected_progress_version"] is None
        assert marker.read_text() == "1"
        marker.with_suffix(".finish").touch()
        terminal = _wait_terminal(cfg, task.task_id)
        assert terminal.state["projection"] == "succeeded"
        _wait_for(
            lambda: all_reports(2),
            timeout=75,
            description="terminal scoped progress projection",
            on_timeout=lambda: inspect_task(cfg, task.task_id),
        )
        final_progress = inspect_task(cfg, task.task_id)["progress_scoped"]["progress"]
        assert final_progress["overall"]["current"] == 2
        assert final_progress["activity"]["stage"] == "done"
        assert final_progress["metrics"] == {"loss": 0.5}
        assert load_task(cfg, task.task_id).attempt_control["next_attempt_number"] == 2
        local_root = runtime.project_paths(binding.project_id)["root"]
        _wait_for(
            lambda: (
                not any((local_root / "progress-contexts").glob("*.json"))
                and not any((local_root / "progress-v2-contexts").glob("*.json"))
                and not any((local_root / "progress-v3-contexts").glob("*.json"))
            ),
            timeout=15,
        )
    finally:
        marker.with_suffix(".finish").touch()
        _cleanup(runtime, process)


def test_li03_expired_claim_recovers_same_attempt_without_relaunch(tmp_path: Path) -> None:
    cfg, runtime, task, marker, process = _start_case(tmp_path, seconds=2.0)
    restarted = None
    try:
        _wait_running(
            cfg,
            task.task_id,
            marker,
            on_timeout=lambda: _li03_timeout_diagnostics(cfg, runtime, task.task_id, process, observed=marker),
        )
        stop_machine_agent(runtime)
        persist_legacy_orphan(cfg, task.task_id)
        restarted = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
        terminal = _wait_terminal(
            cfg,
            task.task_id,
            on_timeout=lambda: _terminal_timeout_diagnostics(
                cfg, runtime, task.task_id, restarted or process, marker=marker
            ),
        )
        assert terminal.state["projection"] == "succeeded"
        assert marker.read_text(encoding="utf-8") == "1"
    finally:
        _cleanup(runtime, restarted or process)


def test_expired_claim_recovers_live_attempt_before_runner_finish(tmp_path: Path) -> None:
    cfg, runtime, task, marker, process = _start_case(tmp_path, should_wait=True)
    restarted = None
    try:
        _wait_running(
            cfg,
            task.task_id,
            marker,
            on_timeout=lambda: _li03_timeout_diagnostics(cfg, runtime, task.task_id, process, observed=marker),
        )
        claim = load_task(cfg, task.task_id).claim_control["active_claim"]
        stop_machine_agent(runtime)
        persist_legacy_orphan(cfg, task.task_id)
        restarted = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
        _wait_for(
            lambda: (
                (current := load_task(cfg, task.task_id)).state["projection"] == "running"
                and (current.claim_control.get("active_claim") or {}).get("attempt_id") == claim["attempt_id"]
                and (current.claim_control.get("active_claim") or {}).get("fencing_token", 0) > claim["fencing_token"]
            ),
            description="LI-03 live orphan attempt recovery before runner exit",
            on_timeout=lambda: _terminal_timeout_diagnostics(cfg, runtime, task.task_id, restarted, marker=marker),
        )
        marker.with_suffix(".finish").touch()
        terminal = _wait_terminal(
            cfg,
            task.task_id,
            on_timeout=lambda: _terminal_timeout_diagnostics(cfg, runtime, task.task_id, restarted, marker=marker),
        )
        assert terminal.state["projection"] == "succeeded"
        assert terminal.attempt_control["next_attempt_number"] == 2
        assert marker.read_text(encoding="utf-8") == "1"
        assert active_reservations(runtime.root) == []
    finally:
        marker.with_suffix(".finish").touch()
        _cleanup(runtime, restarted or process)


def test_expired_claim_recovers_detached_orphan_after_runner_exit(tmp_path: Path) -> None:
    cfg, runtime, task, marker, process = _start_case(tmp_path, should_wait=True)
    restarted = None
    try:
        _wait_running(
            cfg,
            task.task_id,
            marker,
            on_timeout=lambda: _li03_timeout_diagnostics(cfg, runtime, task.task_id, process, observed=marker),
        )
        claim = load_task(cfg, task.task_id).claim_control["active_claim"]
        stop_machine_agent(runtime)
        persist_legacy_orphan(cfg, task.task_id)
        marker.with_suffix(".finish").touch()
        binding = runtime.load_registry()[1][0]
        paths = local_paths(runtime.project_paths(binding.project_id)["root"])
        _wait_for(
            (paths["observations"] / f"{claim['attempt_id']}.json").exists,
            description="LI-03 runner exit observation before restart",
        )
        restarted = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
        terminal = _wait_terminal(
            cfg,
            task.task_id,
            on_timeout=lambda: _terminal_timeout_diagnostics(cfg, runtime, task.task_id, restarted, marker=marker),
        )
        assert terminal.state["projection"] == "succeeded"
        assert terminal.attempt_control["current_attempt_number"] == 1
        assert terminal.attempt_control["next_attempt_number"] == 2
        assert marker.read_text(encoding="utf-8") == "1"
        assert active_reservations(runtime.root) == []
    finally:
        marker.with_suffix(".finish").touch()
        _cleanup(runtime, restarted or process)


def test_expired_claim_completes_when_runner_exits_after_shared_recovery_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
    from qqtools.plugins.qexp.agent.project_io.supervision.coordinator import AttemptSupervisionCoordinator

    cfg, runtime, task, marker, process = _start_case(tmp_path, should_wait=True)
    coordinator = None
    executor = None
    try:
        _wait_running(
            cfg,
            task.task_id,
            marker,
            on_timeout=lambda: _li03_timeout_diagnostics(cfg, runtime, task.task_id, process, observed=marker),
        )
        claim = load_task(cfg, task.task_id).claim_control["active_claim"]
        stop_machine_agent(runtime)
        persist_legacy_orphan(cfg, task.task_id)
        executor = ProjectIOExecutor(runtime)
        executor.begin_epoch()
        controller = ProjectIOController(runtime, executor)
        coordinator = AttemptSupervisionCoordinator(runtime, controller)
        revision, bindings = runtime.load_registry_snapshot()
        binding = bindings[0]
        paths = local_paths(runtime.project_paths(binding.project_id)["root"])
        manifest_path = paths["processes"] / f"{claim['attempt_id']}.json"

        _wait_for(lambda: bool(controller.advance_binding_validation(bindings, revision)))
        while read_json(manifest_path)["process"].get("authority_state") == "healthy":
            with controller.admission_turn():
                coordinator.advance_all(bindings, revision)
            time.sleep(POLL_INTERVAL_SECONDS)

        # Pause local manifest/reservation application while the shared recovery
        # request finishes, then let the runner exit before the result is consumed.
        original_apply = coordinator._orphan_recovery._apply_local_effects
        monkeypatch.setattr(coordinator._orphan_recovery, "_apply_local_effects", lambda *_args, **_kwargs: False)
        _wait_for(
            lambda: (
                (coordinator.advance_all(bindings, revision) if False else False)
                or _advance_supervision_once(controller, coordinator, bindings, revision)
                or load_task(cfg, task.task_id).state["projection"] == "running"
            ),
            description="shared orphan recovery commit before local effects",
        )
        assert read_json(manifest_path)["process"]["fencing_token"] == claim["fencing_token"]
        marker.with_suffix(".finish").touch()
        _wait_for(
            (paths["observations"] / f"{claim['attempt_id']}.json").exists,
            description="runner exit observation during mid-recovery pause",
        )
        monkeypatch.setattr(coordinator._orphan_recovery, "_apply_local_effects", original_apply)
        _wait_for(
            lambda: (
                _advance_supervision_once(controller, coordinator, bindings, revision)
                or load_task(cfg, task.task_id).state["projection"] == "succeeded"
            ),
            description="mid-recovery exit convergence",
            on_timeout=lambda: _terminal_timeout_diagnostics(cfg, runtime, task.task_id, marker=marker),
        )
        terminal = load_task(cfg, task.task_id)
        assert terminal.state["projection"] == "succeeded"
        assert terminal.attempt_control["next_attempt_number"] == 2
        assert read_json(manifest_path)["process"]["fencing_token"] > claim["fencing_token"]
        assert marker.read_text(encoding="utf-8") == "1"
        assert active_reservations(runtime.root) == []
    finally:
        marker.with_suffix(".finish").touch()
        if coordinator is not None:
            coordinator.close()
        if executor is not None:
            executor.shutdown()
        _cleanup(runtime, process)


def _advance_supervision_once(controller, coordinator, bindings, revision: int) -> bool:
    with controller.admission_turn():
        coordinator.advance_all(bindings, revision)
    return False


def test_li04_sigkill_agent_does_not_kill_runner(tmp_path: Path) -> None:
    cfg, runtime, task, marker, process = _start_case(tmp_path, should_wait=True)
    try:
        _wait_running(cfg, task.task_id, marker)
        os.kill(process.pid, signal.SIGKILL)
        process.wait(timeout=5)
        marker.with_suffix(".finish").touch()
        binding = runtime.load_registry()[1][0]
        paths = local_paths(runtime.project_paths(binding.project_id)["root"])
        attempt_id = load_task(cfg, task.task_id).attempt_control["current_attempt_id"]
        _wait_for((paths["observations"] / f"{attempt_id}.json").exists)
        assert marker.read_text(encoding="utf-8") == "1"
        start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
        assert _wait_terminal(cfg, task.task_id).state["projection"] == "succeeded"
    finally:
        _cleanup(runtime, process)


@pytest.mark.parametrize("is_finished", [False, True])
def test_li03_real_peer_cannot_expire_durable_execution(tmp_path: Path, is_finished: bool) -> None:
    from qqtools.plugins.qexp.commands.group import change_worker, create_group
    from qqtools.plugins.qexp.commands.task import offer
    from qqtools.plugins.qexp.runtime.lease import LeasePolicy, save_lease_policy

    cfg = init_shared_root(
        tmp_path / "project" / ".qexp", "gpu-1", agent_mode="daemon", runtime_root=tmp_path / "legacy"
    )
    save_lease_policy(
        cfg,
        LeasePolicy(
            ttl_seconds=4,
            renew_interval_seconds=0.5,
            max_clock_skew_seconds=0.1,
            renewal_commit_margin_seconds=0.1,
            retry_initial_seconds=0.1,
            retry_max_seconds=0.2,
        ),
    )
    runtime = _initialized_runtime(tmp_path / "machine", agent_mode="daemon")
    binding = _register_project(runtime, cfg)
    create_group(cfg, "peers")
    change_worker(cfg, "peers", "gpu-1", "add")
    change_worker(cfg, "peers", "gpu-2", "add")
    marker, finish = tmp_path / "count", tmp_path / "finish"
    command = [
        sys.executable,
        "-c",
        (
            "from pathlib import Path\nimport time\n"
            f"p=Path({str(marker)!r})\np.write_text(str(int(p.read_text())+1) if p.exists() else '1')\n"
            "deadline=time.monotonic()+45\n"
            f"while not Path({str(finish)!r}).exists():\n"
            "    if time.monotonic()>deadline: raise SystemExit(99)\n"
            "    time.sleep(0.02)\n"
        ),
    ]
    task = submit(cfg, command, working_dir=cfg.project_root, group="peers", sharing_mode="spillover")
    offer(cfg, task.task_id)
    process = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
    peer = None
    observed = tmp_path / "peer-observed"
    try:
        _wait_running(
            cfg,
            task.task_id,
            marker,
            on_timeout=lambda: _li03_timeout_diagnostics(cfg, runtime, task.task_id, process, observed=marker),
        )
        claim = load_task(cfg, task.task_id).claim_control["active_claim"]
        assert claim["authority_mode"] == "holder_bound"
        assert claim["lease_expires_at"] is None
        stop_machine_agent(runtime)
        if is_finished:
            finish.touch()
            paths = local_paths(runtime.project_paths(binding.project_id)["root"])
            _wait_for((paths["observations"] / f"{claim['attempt_id']}.json").exists)
        script = f"""
import sys,time
from pathlib import Path
sys.path.insert(0, {str(Path(__file__).resolve().parents[3])!r})
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.scheduling.offline_authority import expire_claim
from qqtools.plugins.qexp.runtime.tasks import load_task
from tests.helpers.qexp.scheduling import claim_task
shared,root,task_id,attempt_id,token,observed = sys.argv[1:]
cfg=RootConfig(Path(shared),Path(shared).parent,"gpu-2",Path(root))
deadline=time.monotonic()+6
while time.monotonic()<deadline:
    assert not expire_claim(cfg,task_id,attempt_id,int(token))
    current=load_task(cfg,task_id)
    assert current.state["projection"]=="running"
    assert current.attempt_control["current_attempt_id"]==attempt_id
    assert current.claim_control["active_claim"]["fencing_token"]==int(token)
    assert claim_task(cfg,task_id,[0]) is None
    time.sleep(0.01)
Path(observed).touch()
"""
        peer = subprocess.Popen(
            [
                sys.executable,
                "-c",
                script,
                str(cfg.shared_root),
                str(tmp_path / "peer"),
                task.task_id,
                claim["attempt_id"],
                str(claim["fencing_token"]),
                str(observed),
            ],
            start_new_session=True,
        )
        _wait_for(
            observed.exists,
            description="LI-03 peer preserves durable ownership beyond old TTL",
            on_timeout=lambda: _li03_timeout_diagnostics(cfg, runtime, task.task_id, peer, observed=observed),
        )
        assert peer.wait(timeout=5) == 0
        assert marker.read_text() == "1"
        restarted = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
        if not is_finished:
            _wait_for(
                lambda: load_task(cfg, task.task_id).state["projection"] == "running",
                description="LI-03 recovered task projection",
                on_timeout=lambda: _li03_timeout_diagnostics(cfg, runtime, task.task_id, restarted, observed=observed),
            )
            assert load_task(cfg, task.task_id).attempt_control["current_attempt_id"] == claim["attempt_id"]
            finish.touch()
        _wait_for(
            lambda: load_task(cfg, task.task_id).state["projection"] == "succeeded",
            description="LI-03 recovered task terminal projection",
            on_timeout=lambda: _li03_timeout_diagnostics(cfg, runtime, task.task_id, restarted, observed=observed),
        )
        assert load_task(cfg, task.task_id).state["projection"] == "succeeded"
        assert marker.read_text() == "1"
        stop_machine_agent(runtime)
        restarted.wait(timeout=5)
    finally:
        finish.touch()
        if peer is not None and peer.poll() is None:
            peer.kill()
            peer.wait(timeout=5)
        _cleanup(runtime, process)


@pytest.mark.parametrize("boundary", ["before_authorization", "after_authorization"])
def test_li05_launch_boundary_has_no_duplicate_authorized_process(tmp_path: Path, boundary: str) -> None:
    cfg = init_shared_root(
        tmp_path / "project" / ".qexp", "gpu-1", agent_mode="daemon", runtime_root=tmp_path / "legacy"
    )
    runtime = _initialized_runtime(tmp_path / "machine", agent_mode="daemon")
    _register_project(runtime, cfg)
    marker = tmp_path / "launch-count"
    task = submit(
        cfg,
        [
            sys.executable,
            "-c",
            f"from pathlib import Path; p=Path({str(marker)!r}); p.write_text(str(int(p.read_text())+1) if p.exists() else '1')",
        ],
        working_dir=cfg.project_root,
    )
    reached = tmp_path / "boundary"
    script = """
import os, sys
from pathlib import Path
from qqtools.plugins.qexp.agent.lifecycle import run_machine_agent_loop
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
boundary, root, reached = sys.argv[1:]
original_start = ProjectIOExecutor.start
original_consume = ProjectIOExecutor.consume
def start(self, request_id, *args, **kwargs):
    request = self._load_request(request_id)
    if boundary == "before_authorization" and request.operation_kind == "scheduler_launch_authorize":
        Path(reached).write_text(boundary)
        os._exit(73)
    return original_start(self, request_id, *args, **kwargs)
def consume(self, request_id, current_request):
    result = original_consume(self, request_id, current_request)
    if (
        boundary == "after_authorization"
        and current_request.operation_kind == "scheduler_launch_authorize"
        and result is not None
        and result.evidence.get("outcome") == "authorized"
    ):
        Path(reached).write_text(boundary)
        os._exit(73)
    return result
ProjectIOExecutor.start = start
ProjectIOExecutor.consume = consume
run_machine_agent_loop(root, loop_interval=0.1, available_gpus=[0])
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script, boundary, str(runtime.root), str(reached)], start_new_session=True
    )
    lab = LifecycleLab(runtime, [0])
    lab.add_branch(LifecycleBranch(boundary, cfg, task, marker))
    lab.adopt_process(process)
    try:
        _wait_for(reached.exists)
        assert process.wait(timeout=5) == 73
        assert not marker.exists()
        original_attempt = load_task(cfg, task.task_id).attempt_control["current_attempt_id"]
        restarted = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
        _wait_for(lambda: marker.exists() or load_task(cfg, task.task_id).state["projection"] == "blocked")
        if marker.exists():
            assert _wait_terminal(cfg, task.task_id).state["projection"] == "succeeded"
            assert marker.read_text() == "1"
            assert (
                read_json(attempt_path(cfg.shared_root, task.task_id, 1))["attempt"]["attempt_id"] == original_attempt
            )
        else:
            assert load_task(cfg, task.task_id).state["projection"] == "blocked"
        assert load_task(cfg, task.task_id).attempt_control["next_attempt_number"] == 2
        stop_machine_agent(runtime)
        restarted.wait(timeout=5)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        lab.close()


def test_li05_agent_crash_between_process_creation_and_registration(tmp_path: Path) -> None:
    cfg = init_shared_root(
        tmp_path / "project" / ".qexp", "gpu-1", agent_mode="daemon", runtime_root=tmp_path / "legacy"
    )
    runtime = _initialized_runtime(tmp_path / "machine", agent_mode="daemon")
    binding = _register_project(runtime, cfg)
    paths = local_paths(runtime.project_paths(binding.project_id)["root"])
    marker, reached, resume = (tmp_path / name for name in ("count", "created", "resume"))
    task = submit(
        cfg,
        [
            sys.executable,
            "-c",
            f"from pathlib import Path; p=Path({str(marker)!r}); p.write_text(str(int(p.read_text())+1) if p.exists() else '1')",
        ],
        working_dir=cfg.project_root,
    )
    runner_script = """
import sys, time
from pathlib import Path
from qqtools.plugins.qexp import runner
reached, resume = map(Path, sys.argv[1:3])
original = runner._publish_registration
def registration(*args, **kwargs):
    reached.touch()
    deadline = time.monotonic() + 30
    while not resume.exists():
        if time.monotonic() >= deadline: raise TimeoutError("registration barrier")
        time.sleep(0.02)
    return original(*args, **kwargs)
runner._publish_registration = registration
try:
    result = runner.main(sys.argv[3:])
except Exception:
    import traceback
    reached.with_suffix(".error").write_text(traceback.format_exc())
    raise
raise SystemExit(result)
"""
    agent_script = """
import sys
from qqtools.plugins.qexp.executor import Executor
from qqtools.plugins.qexp.agent.lifecycle import run_machine_agent_loop
original = Executor.build_runner_argv
def argv(self, *args, **kwargs):
    command = original(self, *args, **kwargs)
    return [sys.executable, "-c", "exec(" + repr(sys.argv[2]) + ")", sys.argv[3], sys.argv[4], *command[3:]]
Executor.build_runner_argv = argv
run_machine_agent_loop(sys.argv[1], loop_interval=0.1, available_gpus=[0])
"""
    process = subprocess.Popen(
        [sys.executable, "-c", agent_script, str(runtime.root), runner_script, str(reached), str(resume)],
        start_new_session=True,
    )
    lab = LifecycleLab(runtime, [0])
    lab.add_branch(LifecycleBranch("registration", cfg, task, marker))
    lab.adopt_process(process)
    try:
        _wait_for(lambda: reached.exists() or reached.with_suffix(".error").exists())
        assert not reached.with_suffix(".error").exists(), reached.with_suffix(".error").read_text()
        _wait_for(marker.exists)
        attempt_id = load_task(cfg, task.task_id).attempt_control["current_attempt_id"]
        assert not (paths["registrations"] / f"{attempt_id}.json").exists()
        process.kill()
        process.wait(timeout=5)
        restarted = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
        assert marker.read_text() == "1"
        resume.touch()
        assert _wait_terminal(cfg, task.task_id).state["projection"] == "succeeded"
        assert read_json(attempt_path(cfg.shared_root, task.task_id, 1))["attempt"]["attempt_id"] == attempt_id
        assert marker.read_text() == "1"
        stop_machine_agent(runtime)
        restarted.wait(timeout=5)
    finally:
        resume.touch()
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        lab.close()


@pytest.mark.parametrize("boundary", ["attempt", "task", "reservation"])
@pytest.mark.parametrize("is_orphaned", [False, True])
def test_li06_terminal_publication_is_idempotent(tmp_path: Path, boundary: str, is_orphaned: bool) -> None:
    # Hold the workload until the original agent has stopped so terminal truth
    # cannot commit before the fault-injected agent reaches its boundary.
    cfg, runtime, task, marker, process = _start_case(tmp_path, should_wait=True)
    crashing = None
    try:
        _wait_running(cfg, task.task_id, marker)
        attempt_id = load_task(cfg, task.task_id).attempt_control["current_attempt_id"]
        stop_machine_agent(runtime)
        assert load_task(cfg, task.task_id).state["projection"] == "running"
        marker.with_suffix(".finish").touch()
        binding = runtime.load_registry()[1][0]
        paths = local_paths(runtime.project_paths(binding.project_id)["root"])
        observation = paths["observations"] / f"{attempt_id}.json"
        _wait_for(observation.exists)
        if is_orphaned:
            persist_legacy_orphan(cfg, task.task_id)
        reached = tmp_path / "crash-boundary"
        worker_script = """
import os, sys
from pathlib import Path
from qqtools.plugins.qexp.runtime import terminal_commit as lifecycle
from qqtools.plugins.qexp.agent.project_io import worker as project_io_worker
boundary, reached = sys.argv[1:3]
def crash():
    Path(reached).write_text(boundary)
    os._exit(73)
original_replace = lifecycle.atomic_replace
def replace(path, value, *args, **kwargs):
    result = original_replace(path, value, *args, **kwargs)
    if boundary == "attempt" and value.get("attempt", {}).get("phase") == "succeeded":
        crash()
    return result
lifecycle.atomic_replace = replace
original_save = lifecycle.save_task
def save(cfg, task, *args, **kwargs):
    result = original_save(cfg, task, *args, **kwargs)
    if boundary == "task" and task.state["projection"] == "succeeded":
        crash()
    return result
lifecycle.save_task = save
raise SystemExit(project_io_worker.main(sys.argv[3:]))
"""
        script = """
import os, sys
from pathlib import Path
from qqtools.plugins.qexp.agent.project_io import executor as project_io_executor
from qqtools.plugins.qexp.agent.project_io.supervision import coordinator as project_io_supervision
from qqtools.plugins.qexp.agent.lifecycle import run_machine_agent_loop
boundary, root, reached, worker_script = sys.argv[1:]
def crash():
    Path(reached).write_text(boundary)
    os._exit(73)
original_popen = project_io_executor.subprocess.Popen
original_poll = project_io_executor.ProjectIOExecutor.poll
def popen(command, *args, **kwargs):
    if command[1:3] == ["-m", "qqtools.plugins.qexp.agent.project_io_worker"]:
        command = [command[0], "-c", worker_script, boundary, reached, *command[3:]]
    return original_popen(command, *args, **kwargs)
project_io_executor.subprocess.Popen = popen
def poll(self):
    result = original_poll(self)
    if boundary in {"attempt", "task"} and Path(reached).exists():
        crash()
    return result
project_io_executor.ProjectIOExecutor.poll = poll
original_apply = project_io_supervision._apply_terminal_local_effects
def apply(*args, **kwargs):
    result = original_apply(*args, **kwargs)
    if boundary == "reservation":
        crash()
    return result
project_io_supervision._apply_terminal_local_effects = apply
run_machine_agent_loop(root, loop_interval=0.1, available_gpus=[0])
"""
        crashing = subprocess.Popen(
            [sys.executable, "-c", script, boundary, str(runtime.root), str(reached), worker_script],
            start_new_session=True,
        )
        _wait_for(reached.exists)
        assert crashing.wait(timeout=5) == 73
        assert observation.exists(), "exit evidence must survive interrupted publication"
        for _ in range(2):
            restarted = restart_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
            assert _wait_terminal(cfg, task.task_id).state["projection"] == "succeeded"
            _wait_for(lambda: not active_reservations(runtime.root))
            stop_machine_agent(runtime)
            restarted.wait(timeout=5)
        attempt = read_json(attempt_path(cfg.shared_root, task.task_id, 1))["attempt"]
        assert attempt["attempt_id"] == attempt_id
        assert attempt["result"]["exit_code"] == 0
        assert marker.read_text(encoding="utf-8") == "1"
    finally:
        marker.with_suffix(".finish").touch()
        if crashing is not None and crashing.poll() is None:
            crashing.kill()
            crashing.wait(timeout=5)
        _cleanup(runtime, process)


def _create_li07_case(tmp_path: Path, runtime: MachineRuntime, name: str):
    root = tmp_path / name
    cfg = init_shared_root(root / ".qexp", "gpu-1", agent_mode="daemon", runtime_root=root / "legacy")
    binding = _register_project(runtime, cfg)
    marker, finish = root / "launch-count", root / "finish"
    command = [
        sys.executable,
        "-c",
        (
            "from pathlib import Path\nimport time\n"
            f"marker = Path({str(marker)!r})\nfinish = Path({str(finish)!r})\n"
            "marker.write_text(str(int(marker.read_text()) + 1) if marker.exists() else '1')\n"
            "deadline = time.monotonic() + 60\n"
            "while not finish.exists():\n"
            "    if time.monotonic() > deadline: raise SystemExit(99)\n"
            "    time.sleep(0.01)\n"
        ),
    ]
    task = submit(cfg, command, working_dir=root)
    paths = local_paths(runtime.project_paths(binding.project_id)["root"])
    return cfg, binding, task, marker, finish, paths


def _wait_li07_first_launch(cases, runtime: MachineRuntime) -> None:
    wait_all(
        {
            f"running:{index}": lambda case=case: (
                load_task(case[0], case[2].task_id).state["projection"] == "running" and case[3].exists()
            )
            for index, case in enumerate(cases)
        },
        timeout=30.0,
        stage="multi-project:first-launch",
        on_timeout=lambda: {
            "workers": describe_project_io_workers(ProjectIOExecutor(runtime)),
            "tasks": {
                binding.project_id: {
                    "task": load_task(cfg, task.task_id).to_dict(),
                    "launch_marker": marker.read_text() if marker.exists() else None,
                }
                for cfg, binding, task, marker, _finish, _paths in cases
            },
        },
    )


def _assert_li07_results(cases, identities) -> None:
    for index, (cfg, _binding, task, marker, _finish, _paths) in enumerate(cases):
        attempt = read_json(attempt_path(cfg.shared_root, task.task_id, 1))["attempt"]
        assert attempt["attempt_id"] == identities[index]
        assert attempt["result"]["exit_code"] == 0
        assert marker.read_text() == "1"


def test_li07_cold_start_bindings_keep_identity_and_reservations_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_count = 4
    gpu_ids = list(range(4))
    monkeypatch.setenv("QEXP_VISIBLE_GPUS", ",".join(map(str, gpu_ids)))
    runtime = _initialized_runtime(tmp_path / "machine-runtime", agent_mode="daemon")
    cases = [_create_li07_case(tmp_path, runtime, str(index)) for index in range(project_count)]
    process = start_machine_agent(runtime, available_gpus=gpu_ids, loop_interval=0.1)
    try:
        _wait_li07_first_launch(cases, runtime)
        identities = [
            load_task(cfg, task.task_id).attempt_control["current_attempt_id"]
            for cfg, _binding, task, _marker, _finish, _paths in cases
        ]
        reservations = active_reservations(runtime.root)
        assert {item["project_id"] for item in reservations} == {case[1].project_id for case in cases}
        assert len(reservations) == project_count
        stop_machine_agent(runtime)
        cases[0][4].touch()
        _wait_for((cases[0][5]["observations"] / f"{identities[0]}.json").exists)
        assert not (cases[1][5]["observations"] / f"{identities[1]}.json").exists()
        assert len(active_reservations(runtime.root)) == project_count
        start = time.monotonic()
        restarted = start_machine_agent(runtime, available_gpus=gpu_ids, loop_interval=0.1)
        wait_all(
            {
                "terminal:offline": lambda: (
                    load_task(cases[0][0], cases[0][2].task_id).state["projection"] == "succeeded"
                ),
                "reservations:live": lambda: len(active_reservations(runtime.root)) == project_count - 1,
            }
        )
        assert {item["project_id"] for item in active_reservations(runtime.root)} == {
            case[1].project_id for case in cases[1:]
        }
        for index, case in enumerate(cases[1:], 1):
            assert load_task(case[0], case[2].task_id).attempt_control["current_attempt_id"] == identities[index]
        assert time.monotonic() - start <= CONVERGENCE_BUDGET_SECONDS
        for case in cases[1:]:
            case[4].touch()
        wait_all(
            {
                f"terminal:{index}": lambda case=case: (
                    load_task(case[0], case[2].task_id).state["projection"] == "succeeded"
                )
                for index, case in enumerate(cases[1:], 1)
            }
        )
        _wait_for(lambda: not active_reservations(runtime.root))
        _assert_li07_results(cases, identities)
        stop_machine_agent(runtime)
        restarted.wait(timeout=5)
    finally:
        for _cfg, _binding, _task, _marker, finish, _paths in cases:
            finish.touch()
        _cleanup(runtime, process)


def test_li07_running_agent_discovers_dynamic_bindings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gpu_ids = list(range(4))
    monkeypatch.setenv("QEXP_VISIBLE_GPUS", ",".join(map(str, gpu_ids)))
    runtime = _initialized_runtime(tmp_path / "machine-runtime", agent_mode="daemon")
    cases = [_create_li07_case(tmp_path, runtime, str(index)) for index in range(2)]
    process = start_machine_agent(runtime, available_gpus=gpu_ids, loop_interval=0.1)
    try:
        _wait_li07_first_launch(cases, runtime)
        initial_ids = {case[1].project_id for case in cases}
        initial_attempt_ids = [
            load_task(cfg, task.task_id).attempt_control["current_attempt_id"]
            for cfg, _binding, task, _marker, _finish, _paths in cases
        ]
        cases.extend(_create_li07_case(tmp_path, runtime, str(index)) for index in range(2, 4))
        _wait_li07_first_launch(cases[2:], runtime)
        identities = [
            load_task(cfg, task.task_id).attempt_control["current_attempt_id"]
            for cfg, _binding, task, _marker, _finish, _paths in cases
        ]
        reservations = active_reservations(runtime.root)
        assert {item["project_id"] for item in reservations} == {case[1].project_id for case in cases}
        assert initial_ids < {item["project_id"] for item in reservations}
        assert identities[:2] == initial_attempt_ids
        stop_machine_agent(runtime)
        for case in cases:
            case[4].touch()
        wait_all(
            {
                f"observation:{index}": lambda case=case, index=index: (
                    case[5]["observations"] / f"{identities[index]}.json"
                ).exists()
                for index, case in enumerate(cases)
            }
        )
        restarted = start_machine_agent(runtime, available_gpus=gpu_ids, loop_interval=0.1)
        wait_all(
            {
                **{
                    f"terminal:{index}": lambda case=case: (
                        load_task(case[0], case[2].task_id).state["projection"] == "succeeded"
                    )
                    for index, case in enumerate(cases)
                },
                "reservations:released": lambda: not active_reservations(runtime.root),
            }
        )
        _assert_li07_results(cases, identities)
        stop_machine_agent(runtime)
        restarted.wait(timeout=5)
    finally:
        for _cfg, _binding, _task, _marker, finish, _paths in cases:
            finish.touch()
        _cleanup(runtime, process)


def test_li08_mismatched_exit_evidence_is_retained_as_blocker(tmp_path: Path) -> None:
    cfg, runtime, task, marker, process = _start_case(tmp_path, should_wait=True)
    try:
        _wait_running(cfg, task.task_id, marker)
        binding = runtime.load_registry()[1][0]
        paths = local_paths(runtime.project_paths(binding.project_id)["root"])
        stop_machine_agent(runtime)
        marker.with_suffix(".finish").touch()
        observation = paths["observations"] / f"{task.task_id}-attempt-1.json"
        _wait_for(
            observation.exists,
            timeout=5.0,
            description="LI-08 durable exit observation",
            on_timeout=lambda: {
                "attempt": load_task(cfg, task.task_id).attempt_control,
                "agent": get_machine_agent_status(runtime),
                "process_returncode": process.poll(),
                "observation": str(observation),
            },
        )
        value = read_json(observation)
        value["exit_observation"]["task_id"] = "other-task"
        atomic_replace(observation, value)
        start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
        diagnostic = paths["authority_diagnostics"] / observation.name
        _wait_for(
            lambda: (
                diagnostic.exists()
                and read_json(diagnostic)["authority_diagnostic"]["reason"] == "exit_observation_identity_mismatch"
            )
        )
        assert load_task(cfg, task.task_id).state["projection"] == "running"
        assert read_json(observation) == value
        assert marker.read_text() == "1"
    finally:
        _cleanup(runtime, process)


def test_li08_missing_exit_observation_is_diagnosed(tmp_path: Path) -> None:
    cfg, runtime, task, marker, process = _start_case(tmp_path, seconds=2)
    try:
        _wait_running(cfg, task.task_id, marker)
        stop_machine_agent(runtime)
        attempt_id = load_task(cfg, task.task_id).attempt_control["current_attempt_id"]
        binding = runtime.load_registry()[1][0]
        paths = local_paths(runtime.project_paths(binding.project_id)["root"])
        observation = paths["observations"] / f"{attempt_id}.json"
        _wait_for(observation.exists)
        observation.rename(tmp_path / "withheld-observation.json")
        restarted = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
        diagnostic = paths["authority_diagnostics"] / observation.name
        _wait_for(
            lambda: (
                diagnostic.exists()
                and read_json(diagnostic)["authority_diagnostic"]["reason"] == "exit_observation_missing"
            )
        )
        assert load_task(cfg, task.task_id).state["projection"] != "succeeded"
        assert (paths["registrations"] / observation.name).exists()
        assert marker.read_text() == "1"
        stop_machine_agent(runtime)
        restarted.wait(timeout=5)
    finally:
        _cleanup(runtime, process)


def test_li08_superseded_offline_attempt_preserves_evidence(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.commands.task import retry

    cfg, runtime, task, marker, process = _start_case(tmp_path, seconds=2)
    try:
        _wait_running(cfg, task.task_id, marker)
        stop_machine_agent(runtime)
        claim = load_task(cfg, task.task_id).claim_control["active_claim"]
        binding = runtime.load_registry()[1][0]
        paths = local_paths(runtime.project_paths(binding.project_id)["root"])
        observation = paths["observations"] / f"{claim['attempt_id']}.json"
        _wait_for(observation.exists)
        persist_legacy_orphan(cfg, task.task_id)
        retry(cfg, task.task_id)
        runtime.set_enabled(binding.project_id, False)
        expected = load_task(cfg, task.task_id).to_dict()
        restarted = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
        diagnostic = paths["authority_diagnostics"] / observation.name
        _wait_for(
            lambda: (
                diagnostic.exists()
                and read_json(diagnostic)["authority_diagnostic"]["reason"] == "attempt_authority_superseded"
            )
        )
        assert load_task(cfg, task.task_id).to_dict() == expected
        assert observation.exists()
        assert marker.read_text() == "1"
        stop_machine_agent(runtime)
        restarted.wait(timeout=5)
    finally:
        _cleanup(runtime, process)


def test_li08_cancellation_while_agent_offline_is_honored(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.commands.task import cancel

    cfg, runtime, task, marker, process = _start_case(tmp_path, should_wait=True)
    try:
        _wait_running(cfg, task.task_id, marker)
        attempt_id = load_task(cfg, task.task_id).attempt_control["current_attempt_id"]
        stop_machine_agent(runtime)
        cancel(cfg, task.task_id, reservation_runtime_root=runtime.root)
        restarted = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
        wait_all(
            {
                "task:cancelled": lambda: load_task(cfg, task.task_id).state["projection"] == "cancelled",
                "reservation:released": lambda: not active_reservations(runtime.root),
            }
        )
        assert load_task(cfg, task.task_id).state["projection"] == "cancelled"
        attempt = read_json(attempt_path(cfg.shared_root, task.task_id, 1))["attempt"]
        assert attempt["attempt_id"] == attempt_id
        assert marker.read_text() == "1"
        stop_machine_agent(runtime)
        restarted.wait(timeout=5)
    finally:
        marker.with_suffix(".finish").touch()
        _cleanup(runtime, process)


def test_li09_public_process_entrypoint_uses_real_python_runner(tmp_path: Path) -> None:
    cfg, runtime, task, marker, process = _start_case(tmp_path, seconds=0.2)
    try:
        terminal = _wait_terminal(cfg, task.task_id)
        assert terminal.state["projection"] == "succeeded"
        assert marker.read_text(encoding="utf-8") == "1"
    finally:
        _cleanup(runtime, process)


@pytest.mark.parametrize("global_mode", ["on_demand", "daemon"])
def test_global_idle_policy_uses_machine_global_config(tmp_path: Path, global_mode: str) -> None:
    runtime = _initialized_runtime(tmp_path / "machine", agent_mode=global_mode)
    configs = []
    for index, mode in enumerate(("daemon", "on_demand")):
        cfg = init_shared_root(
            tmp_path / str(index) / ".qexp", "gpu-1", agent_mode=mode, runtime_root=tmp_path / f"legacy-{index}"
        )
        configs.append(cfg)
        _register_project(runtime, cfg)
    script = """
import runpy
from pathlib import Path
from qqtools.plugins.qexp.agent import lifecycle
from tests.helpers.qexp.worker_diagnostics import trace_project_io_requests
def reject_direct_stop_publication(*args, **kwargs):
    raise AssertionError("agent cleanup performed direct shared stop publication")
lifecycle.publish_machine_stop_snapshot = reject_direct_stop_publication
real_confirm_idle_shutdown = lifecycle.idle_exit.confirm_idle_shutdown
def confirm_idle_shutdown(runtime, *args, **kwargs):
    guard = real_confirm_idle_shutdown(runtime, *args, **kwargs)
    if guard is not None:
        (Path(runtime.root) / "idle-confirmed").touch()
    return guard
lifecycle.idle_exit.confirm_idle_shutdown = confirm_idle_shutdown
trace_project_io_requests()
runpy.run_module("qqtools.plugins.qexp.agent.process", run_name="__main__")
"""
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            script,
            "--machine-runtime-root",
            str(runtime.root),
            "--loop-interval",
            "0.1",
            "--available-gpus",
            "0",
        ],
        start_new_session=True,
    )
    try:
        if global_mode == "on_demand":
            _wait_for(
                lambda: process.poll() is not None or (runtime.root / "idle-confirmed").exists(),
                timeout=30,
                description="idle-policy cold-start quiescence",
            )
            assert process.wait(timeout=10) == 0
            assert not get_machine_agent_status(runtime)["is_running"]
            assert all(
                read_json(machine_state_path(cfg, "agent.json"))["agent"]["observed_state"] == "stopped"
                for cfg in configs
            )
        else:
            _wait_for(lambda: get_machine_agent_status(runtime)["is_running"])
            with pytest.raises(subprocess.TimeoutExpired):
                process.wait(timeout=1)
    finally:
        _cleanup(runtime, process)


@pytest.mark.parametrize("failure_point", ["terminal_observe", "terminal_publish", "worker_start"])
def test_finished_process_releases_capacity_while_publication_is_unavailable(
    tmp_path: Path, failure_point: str
) -> None:
    # Publication failure is injected after local exit evidence exists; the
    # runner does not need two seconds of unrelated work to reach that boundary.
    cfg, runtime, task, marker, process = _start_case(tmp_path, should_wait=True)
    blocked_agent = None
    try:
        _wait_running(cfg, task.task_id, marker)
        attempt_id = load_task(cfg, task.task_id).attempt_control["current_attempt_id"]
        stop_machine_agent(runtime)
        binding = runtime.load_registry()[1][0]
        paths = local_paths(runtime.project_paths(binding.project_id)["root"])
        marker.with_suffix(".finish").touch()
        observation = paths["observations"] / f"{attempt_id}.json"
        _wait_for(
            observation.exists,
            description="durable exit observation before publication outage",
            on_timeout=lambda: {
                "failure_point": failure_point,
                "attempt": load_task(cfg, task.task_id).attempt_control,
                "agent": get_machine_agent_status(runtime),
                "process_returncode": process.poll(),
                "observation": str(observation),
            },
        )
        evidence = read_json(observation)
        reached = tmp_path / "publication-blocked"
        script = """
import sys
from pathlib import Path
from qqtools.plugins.qexp.agent.lifecycle import run_machine_agent_loop
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
def unavailable(self, *args, **kwargs):
    Path(sys.argv[2]).touch()
    raise OSError("injected shared terminal publication outage")
if sys.argv[3] == "terminal_observe":
    ProjectIOController.advance_authority_terminal_observations = unavailable
elif sys.argv[3] == "terminal_publish":
    ProjectIOController.advance_authority_terminal_publications = unavailable
else:
    original_start = ProjectIOExecutor.start
    def start(self, request_id, *args, **kwargs):
        request = self._load_request(request_id)
        if request.operation_kind == "authority_terminal_observe":
            Path(sys.argv[2]).touch()
            return None
        return original_start(self, request_id, *args, **kwargs)
    ProjectIOExecutor.start = start
run_machine_agent_loop(sys.argv[1], loop_interval=0.1, available_gpus=[0])
"""
        blocked_agent = subprocess.Popen(
            [sys.executable, "-c", script, str(runtime.root), str(reached), failure_point], start_new_session=True
        )
        _wait_for(reached.exists)
        _wait_for(lambda: not active_reservations(runtime.root))
        assert read_json(observation) == evidence
        assert load_task(cfg, task.task_id).state["projection"] == "running"
        stop_machine_agent(runtime)
        blocked_agent.wait(timeout=5)
        restarted = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
        assert _wait_terminal(cfg, task.task_id).state["projection"] == "succeeded"
        assert marker.read_text() == "1"
        stop_machine_agent(runtime)
        restarted.wait(timeout=5)
    finally:
        if blocked_agent is not None and blocked_agent.poll() is None:
            blocked_agent.terminate()
            blocked_agent.wait(timeout=5)
        _cleanup(runtime, process)


def test_global_idle_waits_for_unresolved_demand(tmp_path: Path) -> None:
    runtime = _initialized_runtime(tmp_path / "machine")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "legacy")
    _register_project(runtime, cfg)
    reached, resolve = tmp_path / "probe", tmp_path / "resolve"
    script = """
import sys
from pathlib import Path
from qqtools.plugins.qexp.agent import dispatch_loop as machine_agent
from qqtools.plugins.qexp.agent import lifecycle
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
original = ProjectIOController.advance_scheduler_observations
original_quiescence = ProjectIOController.advance_scheduler_quiescence
def probe(self, *args, **kwargs):
    Path(sys.argv[2]).touch()
    if not Path(sys.argv[3]).exists():
        # Missing closed observation evidence is unresolved, never no demand.
        return {}
    return original(self, *args, **kwargs)
ProjectIOController.advance_scheduler_observations = probe
def quiescence(self, *args, **kwargs):
    # Hold both independent demand-proof paths unresolved; neither supplies
    # a false empty Source result while the barrier is closed.
    if not Path(sys.argv[3]).exists():
        return None
    return original_quiescence(self, *args, **kwargs)
ProjectIOController.advance_scheduler_quiescence = quiescence
lifecycle.run_machine_agent_loop(sys.argv[1], loop_interval=0.1, available_gpus=[0])
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(runtime.root), str(reached), str(resolve)], start_new_session=True
    )
    try:
        _wait_for(reached.exists)
        with pytest.raises(subprocess.TimeoutExpired):
            process.wait(timeout=1)
        resolve.touch()
        assert process.wait(timeout=10) == 0
    finally:
        _cleanup(runtime, process)


@pytest.mark.parametrize("kind", ["availability", "group_control", "cleanup"])
def test_pending_repair_prevents_idle_exit(tmp_path: Path, kind: str) -> None:
    from qqtools.plugins.qexp.agent.idle_exit import can_exit_when_idle
    from qqtools.plugins.qexp.runtime.operation_store import active_operation_path

    runtime = _initialized_runtime(tmp_path / "machine")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "legacy")
    _register_project(runtime, cfg)
    runtime.last_cycle_had_demand = False
    assert can_exit_when_idle(runtime, has_consumed_binding=True)
    path = active_operation_path(cfg, kind, "pending")
    atomic_replace(path, {"operation": {"state": "pending"}})
    assert not can_exit_when_idle(runtime, has_consumed_binding=True)
    path.unlink()
    assert can_exit_when_idle(runtime, has_consumed_binding=True)


def test_failed_binding_is_not_consumed_for_idle_exit(tmp_path: Path) -> None:
    runtime = _initialized_runtime(tmp_path / "machine")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "legacy")
    binding = _register_project(runtime, cfg)
    reached, allow = tmp_path / "failed", tmp_path / "allow"
    script = """
import sys
from pathlib import Path
from qqtools.plugins.qexp.agent import lifecycle
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
original = ProjectIOController.advance_binding_validation
def validate(self, bindings, registry_revision):
    if not Path(sys.argv[3]).exists():
        Path(sys.argv[2]).touch()
        return {}
    return original(self, bindings, registry_revision)
ProjectIOController.advance_binding_validation = validate
lifecycle.run_machine_agent_loop(sys.argv[1], loop_interval=0.1, available_gpus=[0])
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(runtime.root), str(reached), str(allow)], start_new_session=True
    )
    try:
        _wait_for(reached.exists)
        runtime.set_enabled(binding.project_id, False)
        runtime.remove_binding(binding.project_id)
        with pytest.raises(subprocess.TimeoutExpired):
            process.wait(timeout=1)
        _register_project(runtime, cfg)
        allow.touch()
        assert process.wait(timeout=10) == 0
    finally:
        _cleanup(runtime, process)


def test_global_idle_does_not_reenter_registration_wait(tmp_path: Path) -> None:
    runtime = _initialized_runtime(tmp_path / "machine")
    cfg = init_shared_root(
        tmp_path / "project" / ".qexp", "gpu-1", agent_mode="daemon", runtime_root=tmp_path / "legacy"
    )
    binding = _register_project(runtime, cfg)
    consumed = tmp_path / "consumed"
    script = """
import sys
from pathlib import Path
from qqtools.plugins.qexp.agent import dispatch_loop as machine_agent
from qqtools.plugins.qexp.agent import lifecycle
original = machine_agent.dispatch_machine_cycle_locked
def cycle(*args, **kwargs):
    result = original(*args, **kwargs)
    if args[0].last_cycle_consumed_binding:
        Path(sys.argv[2]).touch()
    return result
machine_agent.dispatch_machine_cycle_locked = cycle
lifecycle.run_machine_agent_loop(sys.argv[1], loop_interval=0.1, available_gpus=[0])
"""
    process = subprocess.Popen([sys.executable, "-c", script, str(runtime.root), str(consumed)], start_new_session=True)
    try:
        _wait_for(consumed.exists)
        runtime.set_enabled(binding.project_id, False)
        runtime.remove_binding(binding.project_id)
        assert process.wait(timeout=10) == 0
        assert not runtime.load_registry()[1]
    finally:
        _cleanup(runtime, process)


@pytest.mark.parametrize("cold", [False, True], ids=["running", "cold"])
@pytest.mark.parametrize("fault", ["v1", "inventory", "registry"])
def test_roster_failure_during_dispatch(tmp_path: Path, cold: bool, fault: str):
    cfg, runtime, first, marker, process = _start_case(tmp_path, should_wait=True)
    path = runtime.paths["registry" if fault == "registry" else "inventory"]
    original = read_json(path)
    try:
        _wait_running(cfg, first.task_id, marker)
        if cold:
            stop_machine_agent(runtime)
            process.wait(timeout=10)
        if fault == "v1":
            raw = read_json(path)
            raw["inventory"]["version"] = 1
            for entry in raw["inventory"]["entries"]:
                entry.update(name_source="default", name_override=None)
            atomic_replace(path, raw)
        else:
            path.write_text("{")
        launched = tmp_path / "second"
        second = submit(
            cfg,
            [sys.executable, "-c", f"from pathlib import Path; Path({str(launched)!r}).touch()"],
            working_dir=cfg.shared_root.parent,
        )
        assert second.state["projection"] == "queued"
        marker.with_suffix(".finish").touch()
        if fault == "registry":
            if cold:
                with pytest.raises(MachineAgentStartError, match="MachineRegistryError"):
                    start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
            else:
                status = read_json(runtime.paths["agent"] / "status.json")["machine_agent"]
                log = Path(status["diagnostic_log_path"])
                _wait_for(lambda: "dispatch failed: MachineRegistryError" in log.read_text())
                assert process.poll() is None
            pending = load_task(cfg, second.task_id)
            assert pending.state["projection"] == "queued"
            assert pending.claim_control.get("active_claim") is None
            assert pending.attempt_control["next_attempt_number"] == 1
            assert not launched.exists()
            atomic_replace(path, original)
        if cold:
            process = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
        for task in (first, second):
            terminal = _wait_terminal(cfg, task.task_id)
            assert terminal.state["projection"] == "succeeded"
            assert terminal.attempt_control["next_attempt_number"] == 2
        assert marker.read_text() == "1"
        assert launched.exists()
    finally:
        marker.with_suffix(".finish").touch()
        atomic_replace(path, original)
        _cleanup(runtime, process)
