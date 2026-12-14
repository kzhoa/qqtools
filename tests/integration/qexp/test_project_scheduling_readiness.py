"""Shared scheduling evidence across publication, notification and operator views."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine, initialize_project, register_projects
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.notifications import deliver_project_readiness_event
from qqtools.plugins.qexp.runtime import project_readiness as store
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.project_activation_consumers import register_consumer, retire_consumer
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.registration_authority import RegistrationIdentity
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.fixture
def retired(tmp_path):
    runtime = MachineRuntime(tmp_path / "runtime")
    initialize_machine(runtime, "g3")
    project = tmp_path / "lieformer"
    initialize_project(project)
    register_projects(runtime, [project])
    binding = runtime.resolve_project_binding(project / ".qexp")
    cfg = binding.root_config()
    identity = RegistrationIdentity(
        binding.project_id, binding.registration_generation, runtime.instance_id, str(runtime.root)
    )
    args = dict(
        runtime_id=runtime.instance_id,
        project_id=binding.project_id,
        registration_generation=binding.registration_generation,
        process_fence="original-agent",
    )
    register_consumer(cfg.shared_root, **args)
    retire_consumer(cfg.shared_root, **args)
    return runtime, cfg, identity


def test_prebridge_project_is_unchanged_by_readiness_publication(retired):
    _, cfg, identity = retired
    schema_path = cfg.shared_root / "schema/version.json"
    schema = read_json(schema_path)
    schema["schema"]["version"] = 6
    atomic_replace(schema_path, schema)

    def snapshot():
        return {p.relative_to(cfg.shared_root): p.lstat().st_mtime_ns for p in cfg.shared_root.rglob("*")}

    before = snapshot()
    with pytest.raises(RuntimeError, match="Unsupported qexp schema 6"):
        store.publish_project_readiness(
            cfg,
            identity,
            status="unknown",
            reason="scheduling_binding_disabled",
            before_write=lambda: pytest.fail("prebridge publication began"),
        )
    assert snapshot() == before


def publish_fault(cfg, identity):
    return store.publish_project_readiness(
        cfg,
        identity,
        status="blocked",
        reason=store.RETIRED_REASON,
        confirmed_at=utc_now(),
        before_write=lambda: None,
        deliver_event=deliver_project_readiness_event,
    )


@pytest.mark.parametrize("destination", ["enabled", "disabled", "invalid"])
def test_empty_queue_fault_delivery_once_per_generation(retired, monkeypatch, destination):
    from qqtools.plugins.qexp import notifications

    _, cfg, identity = retired
    sends = []
    monkeypatch.setattr(notifications, "resolve_policy", lambda *_: {"enabled": destination != "disabled"})
    url = "https://open.feishu.cn/open-apis/bot/v2/hook/placeholder" if destination == "enabled" else "broken"
    monkeypatch.setattr(
        notifications, "resolve_delivery", lambda *_: {"webhook": url, "secret": None, "timeout_seconds": 1}
    )

    def send(event, **kwargs):
        sends.append((event, kwargs["webhook"]))
        return {"http_status": 200, "business_code": "0"}

    monkeypatch.setitem(notifications.REGISTRY, "feishu", SimpleNamespace(send=send))
    first = publish_fault(cfg, identity)
    second = publish_fault(cfg, identity)
    assert first["fault_event_id"] == second["fault_event_id"]
    assert first["first_detected_at"] == second["first_detected_at"]
    assert store.read_project_readiness(cfg, "g3")["status"] == "blocked"
    paths = shared_paths(cfg.shared_root)
    incidents = [
        p
        for p in paths["events"].rglob("*.json")
        if json.loads(p.read_text()).get("event_type") == "project_scheduling_blocked"
    ]
    assert [p.stem for p in incidents] == [first["fault_event_id"]]
    assert len(sends) == (1 if destination == "enabled" else 0)
    if sends:
        assert sends[0][0].event_id == first["fault_event_id"] and sends[0][1] == url


def test_failed_snapshot_retry_reuses_incident_across_utc_days(retired, monkeypatch):
    _, cfg, identity = retired
    first = datetime.now(timezone.utc)

    def fail_snapshot(*args, **kwargs):
        assert store.read_project_readiness(cfg, "g3")["status"] != "blocked"
        raise OSError("snapshot unavailable")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(store, "_persist_snapshot", fail_snapshot)
        with pytest.raises(OSError, match="snapshot unavailable"):
            publish_fault(cfg, identity)
    incidents = shared_paths(cfg.shared_root)["events"]
    (incident,) = incidents.glob("*/*.json")
    original = json.loads(incident.read_text())
    later = first + timedelta(days=1)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return later

    monkeypatch.setattr(store, "datetime", Clock)
    snapshot = store.publish_project_readiness(
        cfg,
        identity,
        status="blocked",
        reason=store.RETIRED_REASON,
        confirmed_at=later.isoformat(),
        before_write=lambda: None,
    )
    assert snapshot["first_detected_at"] == original["timestamp"]
    assert list(incidents.glob(f"*/{incident.name}")) == [incident]


def test_expired_confirmation_survives_republication(retired, monkeypatch):
    _, cfg, identity = retired
    first = publish_fault(cfg, identity)
    later = datetime.now(timezone.utc) + timedelta(seconds=61)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return later

    monkeypatch.setattr(store, "datetime", Clock)
    interrupted = store.read_project_readiness(cfg, "g3")
    assert interrupted["status"] == "unknown"
    assert interrupted["last_known"]["status"] == "blocked"
    store.publish_project_readiness(cfg, identity, status="unknown", reason="cached", before_write=lambda: None)
    cached = store.read_project_readiness(cfg, "g3")
    assert cached["status"] == "unknown"
    assert cached["published_at"] != first["published_at"]
    assert cached["last_confirmed_at"] == first["last_confirmed_at"]
    assert cached["reason"] == "readiness_confirmation_expired"
    assert cached["last_known"]["registration_generation"] == identity.generation


def test_committed_submission_and_task_and_machine_views_show_the_same_fault(retired, capsys):
    runtime, cfg, identity = retired
    fault = publish_fault(cfg, identity)
    base = ["--machine-runtime-root", str(runtime.root), "--project", str(cfg.project_root)]

    def query(*args):
        assert main([*base, *args]) == 0
        return json.loads(capsys.readouterr().out)

    result = query("run", "--no-activate", "--format=json", "--", "echo", "ready")
    (task_id,) = result["task_ids"]
    assert result["outcome"] == "committed"
    (observation,) = result["scheduling_readiness"]
    assert observation["status"] == "blocked" and observation["task_id"] == task_id
    assert "admin rebind" in observation["next_action"]
    for args in [("show", task_id, "--details"), ("machine", "show", "g3")]:
        view = query(*args, "--format=json")
        assert fault["last_confirmed_at"] in json.dumps(view)
        assert store.RETIRED_REASON in json.dumps(view)
    assert main([*base, "show", task_id, "--details"]) == 0
    assert "admin rebind" in capsys.readouterr().out
    assert main([*base, "task", "list", "--view", "progress"]) == 0
    assert "recover" in capsys.readouterr().out.lower()


def test_empty_queue_dispatch_reports_fault_and_verifies_authorized_successor(retired):
    import time

    from qqtools.plugins.qexp.agent.dispatch_loop import dispatch_machine_cycle_locked
    from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
    from qqtools.plugins.qexp.agent.project_recovery import recover_project

    runtime, cfg, identity = retired

    def drive_to(expected, generation):
        executor = ProjectIOExecutor(runtime)
        executor.begin_epoch()
        runtime.project_io_executor = executor
        try:
            deadline = time.monotonic() + 35
            while time.monotonic() < deadline:
                dispatch_machine_cycle_locked(runtime, available_gpus=[], supervise=False, publish_snapshots=False)
                observation = store.read_project_readiness(cfg, "g3")
                if observation["status"] == expected and observation["registration_generation"] == generation:
                    return observation
                time.sleep(0.05)
            pytest.fail(f"Expected {expected} for {generation}. Last publication: {observation}")
        finally:
            coordinator = getattr(runtime, "attempt_supervision_coordinator", None)
            if coordinator is not None:
                coordinator.close()
            executor.shutdown()

    fault = drive_to("blocked", identity.generation)
    plan = recover_project(runtime, identity.project_id)
    options = dict(operation_id=plan["operation_id"])
    repaired = recover_project(
        runtime, identity.project_id, **options, expected=plan["expected"], authorize_rebind=True
    )
    successor = repaired["new_generation"]
    assert successor and successor != identity.generation
    confirmed = recover_project(runtime, identity.project_id, **options, confirm_generation=successor)
    assert confirmed["status"] == "enabled_awaiting_agent"
    assert store.read_project_readiness(cfg, "g3")["status"] != "ready"
    runtime = MachineRuntime(runtime.root)
    # A drained ready_v3 bucket may span more than the 64-evaluation worker slice.
    from qqtools.plugins.qexp.runtime.ready_v3 import (
        BucketAddress,
        BucketEntry,
        BucketMutation,
        apply_batch_ready_v3_mutations,
    )

    bucket = BucketAddress(owner_key=f"machine.{cfg.machine_name}", eligibility_key="all", lane="gpu", width=1)
    apply_batch_ready_v3_mutations(
        cfg,
        [
            BucketMutation(
                task_id=f"stale-{i:03d}",
                old_bucket_key=None,
                new_bucket=bucket,
                new_entry=BucketEntry(queue_rank=i + 1, task_id=f"stale-{i:03d}", ready_gen=1),
            )
            for i in range(70)
        ],
    )
    ready = drive_to("ready", successor)
    assert ready["fault_event_id"] == fault["fault_event_id"]
    events = [json.loads(p.read_text()) for p in shared_paths(cfg.shared_root)["events"].rglob("*.json")]
    assert sum(event.get("event_type") == "project_scheduling_recovered" for event in events) == 1


def test_shared_task_remains_schedulable_by_other_worker(retired, tmp_path):
    from dataclasses import replace

    from qqtools.plugins.qexp import submit
    from qqtools.plugins.qexp.commands.group import change_worker, create_group
    from qqtools.plugins.qexp.runtime.tasks import load_task
    from qqtools.plugins.qexp.task_scheduling_readiness import TaskSchedulingObserver
    from tests.helpers.qexp.scheduling import claim_task

    _, cfg, identity = retired
    publish_fault(cfg, identity)
    create_group(cfg, "exp")
    change_worker(cfg, "exp", "g2", "add")
    change_worker(cfg, "exp", "g3", "add")
    task = submit(cfg, ["echo", "ok"], group="exp")
    explanation = TaskSchedulingObserver(cfg).inspect(load_task(cfg, task.task_id))
    assert explanation["status"] == "unknown"
    candidates = {item["machine_name"]: item["project_readiness"]["status"] for item in explanation["candidates"]}
    assert candidates == {"g2": "unknown", "g3": "blocked"}
    helper = replace(cfg, machine_name="g2", runtime_root=tmp_path / "helper")
    attempt = claim_task(helper, task.task_id, [0])
    assert attempt is not None and attempt.machine_name == "g2"
    assert claim_task(helper, task.task_id, [0]) is None


@pytest.mark.parametrize(
    ("peer_status", "peer_capacity", "reason", "role"),
    [
        ("blocked", None, "project_intake_blocked", "Project administrator"),
        ("recovering", None, "project_intake_recovering", "Project administrator"),
        ("unknown", None, "candidate_readiness_unknown", None),
        ("ready", (1, 1), "observed_capacity_too_small", "Task owner"),
        ("ready", (2, 1), "resources_busy", None),
        ("ready", (2, 2), "candidate_intake_verified", None),
    ],
)
def test_undersized_candidate_preserves_other_machine_action(
    retired, monkeypatch, peer_status, peer_capacity, reason, role
):
    from qqtools.plugins.qexp import submit, task_scheduling_readiness
    from qqtools.plugins.qexp.commands.group import change_worker, create_group
    from qqtools.plugins.qexp.runtime.tasks import load_task

    runtime, cfg, _ = retired
    create_group(cfg, "exp")
    change_worker(cfg, "exp", "g2", "add")
    change_worker(cfg, "exp", "g3", "add")
    task = submit(cfg, ["echo", "ok"], group="exp", requested_gpus=2)

    def readiness(cfg, machine):
        return {
            "status": "ready" if machine == "g2" else peer_status,
            "reason": "recovery_waiting_agent" if peer_status == "recovering" else peer_status,
            "runtime_root": str(runtime.root),
        }

    monkeypatch.setattr(task_scheduling_readiness, "read_project_readiness", readiness)
    monkeypatch.setattr(
        task_scheduling_readiness,
        "_observe_gpu_counts",
        lambda cfg, machine, generation: (1, 1) if machine == "g2" else peer_capacity,
    )
    result = task_scheduling_readiness.TaskSchedulingObserver(cfg).inspect(load_task(cfg, task.task_id))
    assert result["candidate_count"] == len(result["candidates"]) == 2
    assert result["reason"] == reason and result["responsible_role"] == role
    if role == "Project administrator":
        assert "g3" in result["next_action"] and "admin rebind" in result["next_action"]
        assert "g2" in result["message"]


def test_running_agent_launches_original_queued_task_once_after_confirmation(
    retired, tmp_path, checkout_subprocess_env, monkeypatch
):
    import sys
    import time

    from qqtools.plugins.qexp import submit
    from qqtools.plugins.qexp.agent.lifecycle import start_machine_agent, stop_machine_agent
    from qqtools.plugins.qexp.agent.project_recovery import recover_project
    from qqtools.plugins.qexp.runtime.tasks import load_task

    runtime, cfg, identity = retired
    monkeypatch.setenv("QEXP_VISIBLE_GPUS", "0")
    monkeypatch.setenv("PYTHONPATH", checkout_subprocess_env["PYTHONPATH"])
    marker = tmp_path / "executions"
    task = submit(cfg, [sys.executable, "-c", "import sys; open(sys.argv[1], 'a').write('run\\n')", str(marker)])
    process = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.05)

    def wait_for(predicate, label):
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            if predicate():
                return
            assert process.poll() is None
            time.sleep(0.05)
        pytest.fail(f"{label}: {store.read_project_readiness(cfg, 'g3')}, task={load_task(cfg, task.task_id).state}")

    try:
        wait_for(lambda: store.read_project_readiness(cfg, "g3")["status"] == "blocked", "retirement")
        plan = recover_project(runtime, identity.project_id)
        options = {"operation_id": plan["operation_id"]}
        repaired = recover_project(
            runtime, identity.project_id, **options, authorize_rebind=True, expected=plan["expected"]
        )
        assert repaired["status"] == "awaiting_confirmation", json.dumps(repaired)
        assert not marker.exists()
        queued = load_task(cfg, task.task_id)
        assert queued.attempt_control["next_attempt_number"] == 1 and queued.state["projection"] == "queued"
        enabled = recover_project(
            runtime, identity.project_id, **options, confirm_generation=repaired["new_generation"]
        )
        assert enabled["status"] == "enabled_verifying", json.dumps(enabled)
        wait_for(lambda: load_task(cfg, task.task_id).state["projection"] == "succeeded", "original task completion")
        assert marker.read_text() == "run\n"
        assert load_task(cfg, task.task_id).attempt_control["next_attempt_number"] == 2
    finally:
        stop_machine_agent(runtime)
        process.wait(timeout=10)


def test_budget_exhaustion_after_route_wrap_resumes_final_verification(retired, monkeypatch, tmp_path):
    from qqtools.plugins.qexp.agent.project_io.handlers import scheduler_ops
    from qqtools.plugins.qexp.queue_providers.ranked_v1 import provider as ranked_provider_mod

    _, cfg, identity = retired
    request = SimpleNamespace(
        operation_kind="scheduling_readiness_publish",
        executor_epoch="epoch",
        registration_generation="generation",
        registry_revision=1,
        canonical_shared_root=str(cfg.shared_root),
        project_id=identity.project_id,
        parameters={"machine_name": cfg.machine_name},
    )
    original_scan = ranked_provider_mod.bounded_first_fit_scan
    real_probe_quiescence_raw = ranked_provider_mod.probe_ranked_quiescence_raw
    seen = []
    exhaust_on_cpu = True

    def wrapped_scan(*args, **kwargs):
        lane = kwargs["lane"]
        seen.append(lane)
        if lane == "cpu" and exhaust_on_cpu:
            return {
                "status": "budget_reached",
                "continuation": None,
                "witness": None,
            }
        return original_scan(*args, **kwargs)

    def wrapped_probe_quiescence_raw(*args, **kwargs):
        return real_probe_quiescence_raw(*args, **{**kwargs, "scan_fn": wrapped_scan})

    with monkeypatch.context() as patch:
        patch.setattr(ranked_provider_mod, "probe_ranked_quiescence_raw", wrapped_probe_quiescence_raw)
        first = scheduler_ops._scheduler_quiescence_probe(request, tmp_path, probe_state=None)
    assert first["state"] == "pending"
    assert first["probe_state"]["scheduling_model"] == "ranked_queue_v1"
    assert first["probe_state"]["continuation"]["lane"] == "cpu"
    assert first["probe_state"]["continuation"]["pinned_witness"] is not None
    exhaust_on_cpu = False
    with monkeypatch.context() as patch:
        patch.setattr(ranked_provider_mod, "probe_ranked_quiescence_raw", wrapped_probe_quiescence_raw)
        second = scheduler_ops._scheduler_quiescence_probe(request, tmp_path, probe_state=first["probe_state"])
    assert second["state"] == "quiescent"
    assert seen == ["gpu", "cpu", "cpu"]


def test_committed_submission_observations_report_unreadable_and_over_budget_tasks(retired, monkeypatch):
    from qqtools.plugins.qexp import submit
    from qqtools.plugins.qexp.runtime import tasks
    from qqtools.plugins.qexp.task_scheduling_readiness import TaskSchedulingObserver

    _, cfg, _ = retired
    task = submit(cfg, ["echo", "ok"])
    reads = []

    def unavailable(_cfg, task_id):
        reads.append(task_id)
        raise OSError("unavailable")

    monkeypatch.setattr(tasks, "load_task", unavailable)
    results = TaskSchedulingObserver(cfg).inspect_submission([task] * 51)
    assert len(reads) == 50
    assert [item["reason"] for item in results] == ["scheduling_evidence_unavailable"] * 50 + ["observation_limit"]
    assert all(item["status"] == "unknown" and item["task_id"] == task.task_id for item in results)


@pytest.mark.parametrize(
    "reason",
    [
        "readiness_unpublished",
        "readiness_publication_expired",
        "readiness_confirmation_expired",
        "scheduling_verification_pending",
    ],
)
def test_why_displays_the_candidate_readiness_reason_in_both_formats(retired, capsys, monkeypatch, reason):
    from qqtools.plugins.qexp import submit, task_scheduling_readiness

    runtime, cfg, _ = retired
    task = submit(cfg, ["true"], placement={"mode": "machines", "machines": [cfg.machine_name]})
    monkeypatch.setattr(
        task_scheduling_readiness,
        "read_project_readiness",
        lambda *_args: {"status": "unknown", "reason": reason},
    )
    args = ["--machine-runtime-root", str(runtime.root), "--project", str(cfg.project_root), "why", task.task_id]
    assert main(args) == 0
    rendered = capsys.readouterr().out
    assert f"{cfg.machine_name} ({reason})" in rendered
    assert main([*args, "--format=json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    (candidate,) = payload["task"]["scheduling_readiness"]["candidates"]
    assert candidate["machine_name"] == cfg.machine_name
    assert candidate["project_readiness"]["reason"] == reason
