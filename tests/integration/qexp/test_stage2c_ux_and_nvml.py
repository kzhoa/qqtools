"""Integration tests for Stage 2C: ps budgets/columns, @blocked/--group, qexp use, post-digest naming, NVML dispatch."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, observer, saved_context, submit
from qqtools.plugins.qexp.agent import external_vram
from qqtools.plugins.qexp.agent.config import set_agent_config
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.dispatch_loop import dispatch_machine_cycle_locked
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.cli.errors import CliUsageError
from qqtools.plugins.qexp.commands import batch_mutations
from qqtools.plugins.qexp.commands.summary import _summarize_project_tasks, build_ps_summary, build_task_why
from qqtools.plugins.qexp.manifest import parse_submission_manifest
from qqtools.plugins.qexp.runtime import tasks
from qqtools.plugins.qexp.runtime.observation import event_log
from qqtools.plugins.qexp.runtime.records import TaskRecord
from qqtools.plugins.qexp.runtime.submission_plan import normalize_submission_request, prepare_submission_plan
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def test_dashboard_per_phase_budgets_prevent_running_from_starving_other_phases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    base = datetime(2026, 12, 10, tzinfo=timezone.utc)
    idx = 0
    for phase, count in (("running", 50), ("queued", 5), ("blocked", 5), ("failed", 5)):
        for _ in range(count):
            stamp = (base + timedelta(seconds=idx)).strftime("%Y-%m-%dT%H:%M:%SZ")
            idx += 1
            monkeypatch.setattr(tasks, "utc_now", lambda s=stamp: s)
            t = submit(cfg, ["true"], name=f"{phase}-{idx}")
            t.state["projection"] = phase
            save_task(cfg, t)

    summary = observer.read_dashboard_summary(
        cfg, total_limit=50, active_limit=50, recent_failed_limit=5, recent_terminal_limit=5
    )
    assert summary["reads_consumed"] <= 50
    active_phases = [row["phase"] for row in summary["active_samples"]]
    assert "running" in active_phases
    assert "queued" in active_phases
    assert "blocked" in active_phases
    assert len(summary["recent_failed_samples"]) == 5


def test_ps_columns_group_filter_and_blocked_selectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rt_root = tmp_path / "rt"
    monkeypatch.setenv("QEXP_MACHINE_RUNTIME_ROOT", str(rt_root))
    runtime = MachineRuntime(rt_root)
    initialize_machine(runtime, "g1")
    cfg = init_shared_root(tmp_path / "proj" / ".qexp", "g1", runtime_root=rt_root)
    register_projects(runtime, [cfg.project_root])

    t_run = submit(cfg, ["true"], group="alpha", name="run-a")
    t_run.state["projection"] = "running"
    t_run.claim_control["active_claim"] = {
        "machine_name": "g1",
        "attempt_id": "att-1",
        "attempt_number": 1,
        "fencing_token": 1,
        "authority_mode": "holder_bound",
    }
    save_task(cfg, t_run)

    t_blk = submit(cfg, ["true"], group="alpha", name="blk-a", depends_on_task_ids=[t_run.task_id])
    t_blk.state["projection"] = "blocked"
    save_task(cfg, t_blk)

    t_beta = submit(cfg, ["true"], group="beta", name="fail-b")
    t_beta.state["projection"] = "failed"
    save_task(cfg, t_beta)

    ps_all = _summarize_project_tasks(cfg, selected_project_id="p", task_limit=50)
    by_id = {row["task_id"]: row for row in ps_all["tasks"]}
    assert by_id[t_run.task_id]["claim_machine"] == "g1"
    assert by_id[t_run.task_id]["home_machine"] == "g1"
    assert by_id[t_run.task_id]["group"] == "alpha"

    assert main(["ps", "--project", str(cfg.project_root), "--group", "alpha"]) == 0
    ps_out = capsys.readouterr().out
    assert "[alpha]" in ps_out
    assert "g1" in ps_out
    assert "[beta]" not in ps_out

    # @blocked allowed on cancel and wait; rejected on ordinary retry.
    blocked_targets, _ = batch_mutations.collect_cancel_targets(cfg, rt_root, ["@blocked"])
    assert [item.task_id for item in blocked_targets] == [t_blk.task_id]

    with pytest.raises(CliUsageError, match="not valid for retry"):
        batch_mutations.collect_retry_targets(cfg, rt_root, ["@blocked"])

    retry_beta, is_bulk = batch_mutations.collect_retry_targets(cfg, rt_root, [], group="beta")
    assert is_bulk is True
    assert [item.task_id for item in retry_beta] == [t_beta.task_id]


def test_qexp_use_validates_initialized_and_resolves_registered_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    context_path = tmp_path / "context.json"
    monkeypatch.setattr(saved_context, "_CONTEXT_PATH", context_path)
    rt_root = tmp_path / "rt"
    monkeypatch.setenv("QEXP_MACHINE_RUNTIME_ROOT", str(rt_root))
    runtime = MachineRuntime(rt_root)
    initialize_machine(runtime, "g1")

    uninit = tmp_path / "uninitialized"
    uninit.mkdir()
    assert main(["use", str(uninit), "--format=json"]) == 1
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["error"]["code"] == "project_not_initialized"

    proj = tmp_path / "my_experiment"
    cfg = init_shared_root(proj / ".qexp", "g1", runtime_root=rt_root)
    register_projects(runtime, [proj])

    assert main(["use", "my_experiment", "--format=json"]) == 0
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["shared_root"] == str(cfg.shared_root)


def test_manifest_omitted_name_fallback_preserves_raw_request_digest(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    manifest_file = tmp_path / "jobs.yaml"
    manifest_file.write_text(
        """
tasks:
  - key: stage_prep
    command: ["python", "prep.py"]
  - command: ["python", "train.py", "--config", "configs/resnet50.yaml"]
""".strip(),
        encoding="utf-8",
    )
    norm = parse_submission_manifest(manifest_file, project_directory=cfg.project_root)
    # Omitted manifest name remains None in raw normalized specs so raw_request_digest is unchanged.
    assert norm.specs[0]["name"] is None
    assert norm.specs[1]["name"] is None

    req = normalize_submission_request(
        list(norm.specs),
        group_name=norm.group_name,
        kind="manifest",
        worker_set=norm.workers if norm.workers_declared else None,
    )
    baseline_specs = [{**dict(item), "name": None} for item in norm.specs]
    baseline_req = normalize_submission_request(
        baseline_specs,
        group_name=None,
        kind="manifest",
        worker_set=None,
    )
    assert req.raw_request_digest == baseline_req.raw_request_digest

    plan = prepare_submission_plan(cfg, req, idempotency_key="idem-1")
    assert plan.raw_request_digest == req.raw_request_digest
    assert plan.task_specs[0]["name"] == "stage_prep"
    assert plan.task_specs[1]["name"] == "train-resnet50"


def test_nvml_dispatch_prefer_clean_and_skip_busy_with_why_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt_root = tmp_path / "rt"
    runtime = MachineRuntime(rt_root)
    initialize_machine(runtime, "g1")
    cfg = init_shared_root(tmp_path / "proj" / ".qexp", "g1", runtime_root=rt_root)
    register_projects(runtime, [cfg.project_root])
    set_agent_config(runtime, external_vram_threshold_mib=1024, external_vram_policy="prefer-clean")

    # GPU 0 has 4096 MiB external VRAM, GPU 1 has 100 MiB (clean under 1024 MiB threshold).
    monkeypatch.setattr(
        external_vram,
        "probe_nvml_external_vram",
        lambda gpu_ids: ("available", {gid: (4096 if gid == 0 else 100) for gid in gpu_ids}, None),
    )

    import time

    from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
    from qqtools.plugins.qexp.gpu_policy import set_gpu_policy
    from qqtools.plugins.qexp.runtime.resources.reservations import reservation_snapshot

    set_gpu_policy(runtime, [0, 1])
    t1 = submit(cfg, ["sleep", "5"], name="job-prefer-clean", requested_gpus=1)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    runtime.project_io_executor = executor
    runtime.project_io_controller = ProjectIOController(runtime, executor)
    _, bindings = runtime.load_registry()
    runtime.authority_ready_generations = {b.project_id: b.registration_generation for b in bindings}
    try:
        deadline = time.monotonic() + 10.0
        active_gpus: list[int] = []
        while time.monotonic() < deadline:
            dispatch_machine_cycle_locked(
                runtime, available_gpus=[0, 1], executor=executor, supervise=False, publish_snapshots=False
            )
            snap = reservation_snapshot(runtime.root)
            active_gpus = [gpu_id for rec in (*snap.active, *snap.provisional) for gpu_id in rec.get("gpu_ids", [])]
            if active_gpus:
                break
            time.sleep(0.02)
        # Prefer-clean must pick clean GPU 1 before busy GPU 0.
        assert active_gpus == [1]
        assert [rec.get("task_id") for rec in (*snap.active, *snap.provisional)] == [t1.task_id]

        # Now flip policy to skip-busy when only GPU 0 is free and externally busy (4096 MiB >= 1024 MiB).
        set_agent_config(runtime, external_vram_threshold_mib=1024, external_vram_policy="skip-busy")
        t2 = submit(cfg, ["sleep", "5"], name="job-skip-busy", requested_gpus=1)
        for _ in range(10):
            dispatch_machine_cycle_locked(
                runtime, available_gpus=[0, 1], executor=executor, supervise=False, publish_snapshots=False
            )
            time.sleep(0.02)
        assert load_task(cfg, t2.task_id).state["projection"] == "queued"

        why = build_task_why(cfg, runtime, t2.task_id)
        holds = why.get("external_vram_holds") or []
        assert holds and holds[0]["machine_name"] == "g1"
        assert holds[0]["policy"] == "skip-busy"
        assert 0 in holds[0]["blocked_gpu_ids"]
        rendered_why = render(CliOutput(OutputKind.TASK_WHY, why), "human")
        assert "VRAM Hold: machine g1 policy skip-busy" in rendered_why
        assert "4096 MiB" in rendered_why
    finally:
        executor.shutdown()
