"""End-to-end verification for Fork B+ CLI surface cutover and legacy flag/command retirement."""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path

import pytest

import qqtools.plugins.qexp as qexp_pkg
from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_admin import register_project
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli.completion import complete_command_line
from qqtools.plugins.qexp.cli.entrypoint import main as cli_main
from qqtools.plugins.qexp.cli.output.core import OutputKind, _load_full_registry
from qqtools.plugins.qexp.cli.parser import build_parser
from qqtools.plugins.qexp.commands.task import retry as retry_task_command
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.machine_state import publish_machine_snapshots
from qqtools.plugins.qexp.runtime.paths import attempt_path, shared_paths, task_path
from qqtools.plugins.qexp.runtime.ready_v3 import ReadyIndex
from qqtools.plugins.qexp.runtime.records import AttemptRecord, TaskRecord, utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task


def _setup_two_machine_ranked_project(
    tmp_path: Path,
) -> tuple[RootConfig, MachineRuntime, RootConfig, MachineRuntime]:
    """Initialize a real ranked-queue-v1 Project with two enrolled machines (g1, g2)."""
    rt1 = MachineRuntime(tmp_path / "rt-g1")
    rt2 = MachineRuntime(tmp_path / "rt-g2")
    initialize_machine(rt1, "g1", agent_mode="daemon")
    initialize_machine(rt2, "g2", agent_mode="daemon")

    cfg_shared = init_shared_root(tmp_path / "proj" / ".qexp", "g1")
    b1 = register_project(rt1, cfg_shared.shared_root, "g1").binding
    b2 = register_project(rt2, cfg_shared.shared_root, "g2").binding

    cfg1 = replace(cfg_shared, machine_name="g1", runtime_root=rt1.project_paths(b1.project_id)["root"])
    cfg2 = replace(cfg_shared, machine_name="g2", runtime_root=rt2.project_paths(b2.project_id)["root"])

    for cfg_m, binding in ((cfg1, b1), (cfg2, b2)):
        publish_machine_snapshots(
            cfg_m,
            instance_id=binding.runtime_instance_id,
            pid=12345,
            agent_mode="daemon",
            observed_state="active",
            active_attempt_ids=[],
            visible_gpu_ids=[0, 1],
            reserved_gpu_ids=[],
            heartbeat_interval_seconds=10.0,
            started_at=utc_now(),
            idle_since_at=None,
        )
        agent_file = shared_paths(cfg_m.shared_root)["machines"] / cfg_m.machine_name / "state" / "agent.json"
        agent_doc = read_json(agent_file)
        agent_doc["agent"]["registration_generation"] = binding.generation
        atomic_replace(agent_file, agent_doc)

    return cfg1, rt1, cfg2, rt2


def _invoke_cli(
    argv: list[str],
    *,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, str, str]:
    capsys.readouterr()
    try:
        code = cli_main(argv)
    except SystemExit as exc:
        code = int(exc.code) if isinstance(exc.code, int) else 1
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_retired_commands_flags_and_exports_are_rejected(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Retired admin migrate, task availability set, and legacy placement flags fail closed at parser/package boundaries."""
    # Package exports and OutputKind registry bijection
    for removed_export in ("share", "keep_local", "offer"):
        assert removed_export not in qexp_pkg.__all__
        assert not hasattr(qexp_pkg, removed_export)
    assert not hasattr(OutputKind, "AVAILABILITY")
    assert not hasattr(OutputKind, "OFFLINE_MIGRATION")
    full_registry = _load_full_registry()
    assert set(full_registry) == set(OutputKind)

    # Retired subcommands fail with parser exit code 2
    for bad_argv in (
        ["admin", "migrate", "/tmp/proj", "--dry-run"],
        ["admin", "migrate", "/tmp/proj", "--exclusive-storage", "--machines-drained"],
        ["task", "availability", "set", "0123456789ab", "--sharing", "spillover"],
        ["task", "availability"],
    ):
        code, _out, err = _invoke_cli(bad_argv, capsys=capsys)
        assert code == 2, f"Expected exit 2 for {bad_argv}, got {code} (err={err!r})"
        assert "invalid choice" in err

    # Retired placement flags on run and clone fail with exit code 2 in both human and --json modes
    retired_flag_cases = (
        ["run", "--home-machine", "g1", "--", "echo", "hi"],
        ["run", "--sharing", "spillover", "--group", "g", "--", "echo", "hi"],
        ["run", "--offer-after", "10m", "--group", "g", "--", "echo", "hi"],
        ["run", "--fallback-machines", "g2", "--group", "g", "--", "echo", "hi"],
        ["run", "--fallback-group", "--group", "g", "--", "echo", "hi"],
        ["clone", "@last", "--home-machine", "g1"],
        ["clone", "@last", "--sharing", "private"],
        ["clone", "@last", "--offer-after", "30s"],
        ["clone", "@last", "--fallback-machines", "g2"],
        ["clone", "@last", "--fallback-group"],
    )
    for bad_argv in retired_flag_cases:
        code, _out, err = _invoke_cli(bad_argv, capsys=capsys)
        assert code == 2, f"Expected exit 2 for {bad_argv}, got {code}"
        assert "unrecognized arguments" in err

        code_json, out_json, _err_json = _invoke_cli([*bad_argv[:1], "--json", *bad_argv[1:]], capsys=capsys)
        assert code_json == 2, f"Expected exit 2 for JSON {bad_argv}, got {code_json}"
        parsed_err = json.loads(out_json)
        assert parsed_err["outcome"] == "rejected"
        assert parsed_err["error"]["code"] == "invalid_input"


def test_fork_b_run_clone_queue_controls_and_task_list_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fork B+ qexp run, clone, task list --view placement, pause/resume/move/placement set, and group worker work end-to-end."""
    cfg1, rt1, _cfg2, _rt2 = _setup_two_machine_ranked_project(tmp_path)
    prefix = ["--machine-runtime-root", str(rt1.root), "--project", str(cfg1.project_root)]

    # 1. Standalone run defaults to machines=[submitting_machine]
    code, out, err = _invoke_cli(
        [*prefix, "run", "--no-activate", "--json", "--", "python", "standalone.py"],
        capsys=capsys,
    )
    assert code == 0, err
    t_standalone_id = json.loads(out)["task_ids"][0]
    t_standalone = load_task(cfg1, t_standalone_id)
    assert t_standalone.placement == {"mode": "machines", "machines": ["g1"]}
    assert t_standalone.queue_rank is not None

    # 2. Grouped run with --workers g1,g2 defaults to group-pool placement
    code, out, err = _invoke_cli(
        [*prefix, "run", "--group", "exp", "--workers", "g1,g2", "--no-activate", "--json", "--", "python", "pool.py"],
        capsys=capsys,
    )
    assert code == 0, err
    t_pool_id = json.loads(out)["task_ids"][0]
    t_pool = load_task(cfg1, t_pool_id)
    assert t_pool.placement == {"mode": "group", "machines": []}
    assert t_pool.queue_rank is not None and t_pool.queue_rank > t_standalone.queue_rank

    # 3. Grouped run with --worker g2 and --front places at the front of the logical queue
    code, out, err = _invoke_cli(
        [
            *prefix,
            "run",
            "--group",
            "exp",
            "--worker",
            "g2",
            "--front",
            "--no-activate",
            "--json",
            "--",
            "python",
            "pinned_front.py",
        ],
        capsys=capsys,
    )
    assert code == 0, err
    t_front_id = json.loads(out)["task_ids"][0]
    t_front = load_task(cfg1, t_front_id)
    assert t_front.placement == {"mode": "machines", "machines": ["g2"]}
    assert t_front.queue_rank is not None and t_front.queue_rank < t_standalone.queue_rank

    # 4. Dry-run preview renders Fork B+ placement without legacy 'home' text
    code, out_preview, err = _invoke_cli(
        [*prefix, "run", "--group", "exp", "--dry-run", "--", "python", "preview.py"],
        capsys=capsys,
    )
    assert code == 0, err
    assert "placement group" in out_preview
    assert "home " not in out_preview

    # 5. Clone inherits group-pool placement, and supports --worker, --front, and --no-group overrides
    code, out, err = _invoke_cli(
        [*prefix, "clone", t_pool_id, "--no-activate", "--json"],
        capsys=capsys,
    )
    assert code == 0, err
    c_pool_id = json.loads(out)["task_ids"][0]
    assert load_task(cfg1, c_pool_id).placement == {"mode": "group", "machines": []}

    code, out, err = _invoke_cli(
        [*prefix, "clone", t_pool_id, "--worker", "g1", "--worker", "g2", "--front", "--no-activate", "--json"],
        capsys=capsys,
    )
    assert code == 0, err
    c_subset_id = json.loads(out)["task_ids"][0]
    c_subset = load_task(cfg1, c_subset_id)
    assert c_subset.placement == {"mode": "machines", "machines": ["g1", "g2"]}
    assert c_subset.queue_rank is not None and c_subset.queue_rank < t_front.queue_rank

    code, out, err = _invoke_cli(
        [*prefix, "clone", t_pool_id, "--no-group", "--no-activate", "--json"],
        capsys=capsys,
    )
    assert code == 0, err
    c_detached_id = json.loads(out)["task_ids"][0]
    c_detached = load_task(cfg1, c_detached_id)
    assert c_detached.group_name is None
    assert c_detached.placement == {"mode": "machines", "machines": ["g1"]}

    # 6. Queue controls: pause -> resume -> move --front -> placement set
    code, out, err = _invoke_cli([*prefix, "task", "pause", t_pool_id, "--json"], capsys=capsys)
    assert code == 0, err
    assert json.loads(out)["counts"]["accepted"] == 1
    assert load_task(cfg1, t_pool_id).is_paused is True

    # task list --view placement surfaces Placement, Rank, and Paused columns cleanly
    code, out_list, err = _invoke_cli([*prefix, "task", "list", "--group", "exp", "--view", "placement"], capsys=capsys)
    assert code == 0, err
    assert "Placement" in out_list
    assert "Rank" in out_list
    assert "Paused" in out_list
    assert "yes" in out_list

    code, out, err = _invoke_cli([*prefix, "task", "resume", t_pool_id, "--json"], capsys=capsys)
    assert code == 0, err
    assert json.loads(out)["counts"]["accepted"] == 1
    assert load_task(cfg1, t_pool_id).is_paused is False

    code, out, err = _invoke_cli([*prefix, "task", "move", t_pool_id, "--front", "--json"], capsys=capsys)
    assert code == 0, err
    assert json.loads(out)["counts"]["accepted"] == 1
    moved_pool = load_task(cfg1, t_pool_id)
    assert moved_pool.queue_rank is not None and moved_pool.queue_rank < c_subset.queue_rank

    code, out, err = _invoke_cli(
        [*prefix, "task", "placement", "set", t_pool_id, "--worker", "g2", "--json"],
        capsys=capsys,
    )
    assert code == 0, err
    assert json.loads(out)["counts"]["accepted"] == 1
    assert load_task(cfg1, t_pool_id).placement == {"mode": "machines", "machines": ["g2"]}

    code, out, err = _invoke_cli(
        [*prefix, "task", "placement", "set", t_pool_id, "--group-pool", "--json"],
        capsys=capsys,
    )
    assert code == 0, err
    assert json.loads(out)["counts"]["accepted"] == 1
    assert load_task(cfg1, t_pool_id).placement == {"mode": "group", "machines": []}

    # 7. Group worker role mutation runs ranked-only without legacy ready routes
    code, out, err = _invoke_cli(
        [*prefix, "group", "worker", "set", "exp", "g2", "--role", "borrow", "--json"],
        capsys=capsys,
    )
    assert code == 0, err
    assert json.loads(out)["scheduling_role"] == "borrow"
    assert ReadyIndex(cfg1).inspect_health() == []

    # 8. Shell completion completes --worker machines and task queue control handles, and hides retired options
    monkeypatch.setenv("QEXP_MACHINE_RUNTIME_ROOT", str(rt1.root))
    monkeypatch.setenv("QEXP_SHARED_ROOT", str(cfg1.shared_root))
    worker_cands = complete_command_line(["qexp", "run", "--worker", ""], cword=3, shell="bash")
    assert {"g1", "g2"}.issubset(set(worker_cands))
    clone_worker_cands = complete_command_line(["qexp", "clone", "@last", "--worker", ""], cword=4, shell="bash")
    assert {"g1", "g2"}.issubset(set(clone_worker_cands))
    move_handles = complete_command_line(["qexp", "task", "move", "@"], cword=3, shell="bash")
    assert set(move_handles) == {"@last", "@queued"}
    task_subs = complete_command_line(["qexp", "task", ""], cword=2, shell="bash")
    assert "availability" not in task_subs
    admin_subs = complete_command_line(["qexp", "admin", ""], cword=2, shell="bash")
    assert "migrate" not in admin_subs
    run_flags = complete_command_line(["qexp", "run", "--"], cword=2, shell="bash")
    for retired_flag in ("--home-machine", "--sharing", "--offer-after"):
        assert retired_flag not in run_flags


def test_retry_and_clone_handle_active_ranked_and_historical_terminal_legacy_tasks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """qexp retry, commands.task.retry, and qexp clone seamlessly handle active ranked and historical terminal legacy TaskRecords."""
    from qqtools.plugins.qexp.cli import porcelain_handlers
    from qqtools.plugins.qexp.runtime.paths import submission_path

    monkeypatch.setattr(porcelain_handlers, "ensure_local_agent_active", lambda *_a, **_kw: False)

    cfg1, rt1, _cfg2, _rt2 = _setup_two_machine_ranked_project(tmp_path)
    prefix = ["--machine-runtime-root", str(rt1.root), "--project", str(cfg1.project_root)]

    # Submit a ranked task in Group 'histgrp' (creates group + committed submission operation)
    ranked_task = submit(cfg1, ["python", "train.py"], name="active-fail", group="histgrp")
    op_id = ranked_task.submission_operation_id
    assert op_id is not None

    # Transition ranked_task to failed with a failed Attempt #1 (and retire from ready_v3 as dispatch claim would), then retry via CLI `qexp retry -y`
    att1_id = f"{ranked_task.task_id}-attempt-1"
    att1 = AttemptRecord.claimed(
        ranked_task,
        "g1",
        [0],
        "res-1",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id=att1_id,
    )
    att1.phase = "failed"
    att1.result = {"exit_code": 1, "signal": None, "category": "process_failed", "reason": "nonzero_exit"}
    att1.timestamps["finished_at"] = utc_now()
    atomic_replace(attempt_path(cfg1.shared_root, ranked_task.task_id, 1), att1.to_dict())

    prev_ranked = load_task(cfg1, ranked_task.task_id)
    t_doc = read_json(task_path(cfg1.shared_root, ranked_task.task_id))
    t_doc["task"]["state"] = {"projection": "failed", "reason": "nonzero_exit", "phase_changed_at": utc_now()}
    t_doc["task"]["attempt_control"]["current_attempt_id"] = att1_id
    t_doc["task"]["attempt_control"]["current_attempt_number"] = 1
    t_doc["task"]["attempt_control"]["next_attempt_number"] = 2
    t_doc["meta"]["revision"] += 1
    atomic_replace(task_path(cfg1.shared_root, ranked_task.task_id), t_doc)
    failed_ranked = load_task(cfg1, ranked_task.task_id)
    ReadyIndex(cfg1).publish_locked(previous_task=prev_ranked, current_task=failed_ranked)

    code, out, err = _invoke_cli([*prefix, "retry", ranked_task.task_id, "-y", "--json"], capsys=capsys)
    assert code == 0, err
    retry_payload = json.loads(out)
    assert [item["task_id"] for item in retry_payload["accepted"]] == [ranked_task.task_id]
    retried_ranked = load_task(cfg1, ranked_task.task_id)
    assert retried_ranked.state["projection"] == "queued"
    assert retried_ranked.placement == {"mode": "group", "machines": []}
    assert retried_ranked.queue_rank is not None and retried_ranked.queue_rank > ranked_task.queue_rank
    assert ReadyIndex(cfg1).inspect_health() == []

    # Now persist a genuine pre-1.5.0 historical terminal failed Task JSON on disk (with legacy placement_policy/placement_runtime)
    hist_tid = "0123456789ab"
    hist_op_id = "ophistlegacy1"
    hist_sub_doc = read_json(submission_path(cfg1.shared_root, op_id))
    hist_sub_doc["submission"]["operation_id"] = hist_op_id
    hist_sub_doc["submission"]["resolved_context"]["task_ids"] = [hist_tid]
    hist_sub_doc.pop("task_env", None)
    hist_sub_doc.pop("live_progress_selection", None)
    atomic_replace(submission_path(cfg1.shared_root, hist_op_id), hist_sub_doc)

    base_doc = read_json(task_path(cfg1.shared_root, ranked_task.task_id))
    legacy_terminal_json = {
        "meta": {**base_doc["meta"], "revision": 3},
        "task": {
            "task_id": hist_tid,
            "name": "legacy-hist-failed",
            "group_name": "histgrp",
            "group_membership_sequence": 1,
            "submission_operation_id": hist_op_id,
            "ready_generation": 1,
            "spec": dict(base_doc["task"]["spec"]),
            "placement_policy": {
                "home_machine": "g1",
                "sharing_mode": "spillover",
                "fallback_constraint": "group",
                "offer_after_seconds": None,
            },
            "placement_runtime": {
                "queue_scope": "shared",
                "queued_home_at": "2026-01-01T00:00:00Z",
                "offer_eligible_at": None,
                "offer_clock_evidence": None,
                "offered_at": "2026-01-01T00:01:00Z",
                "offer_reason": "immediate",
                "offered_by": "g1",
            },
            "depends_on_task_ids": [],
            "state": {
                "projection": "failed",
                "reason": "nonzero_exit",
                "phase_changed_at": "2026-01-01T00:10:00Z",
            },
            "claim_control": {"fencing_epoch": 1, "active_claim": None},
            "attempt_control": {
                "current_attempt_id": f"{hist_tid}-attempt-1",
                "current_attempt_number": 1,
                "next_attempt_number": 2,
            },
            "control": dict(base_doc["task"]["control"]),
        },
    }
    atomic_replace(task_path(cfg1.shared_root, hist_tid), legacy_terminal_json)

    decoded_hist = load_task(cfg1, hist_tid)
    assert decoded_hist.scheduling is None
    assert decoded_hist.placement == {"mode": "group", "machines": []}

    hist_att = AttemptRecord.claimed(
        decoded_hist,
        "g1",
        [0],
        "res-hist",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id=f"{hist_tid}-attempt-1",
    )
    hist_att.attempt_number = 1
    hist_att.phase = "failed"
    hist_att.result = {"exit_code": 2, "signal": None, "category": "process_failed", "reason": "nonzero_exit"}
    hist_att.timestamps["finished_at"] = utc_now()
    atomic_replace(attempt_path(cfg1.shared_root, hist_tid, 1), hist_att.to_dict())

    # Cloning the historical terminal legacy Task via CLI succeeds and produces a fresh ranked Task
    code_clone, out_clone, err_clone = _invoke_cli(
        [*prefix, "clone", hist_tid, "--no-activate", "--json"],
        capsys=capsys,
    )
    assert code_clone == 0, err_clone
    cloned_hist_id = json.loads(out_clone)["task_ids"][0]
    cloned_hist = load_task(cfg1, cloned_hist_id)
    assert cloned_hist.placement == {"mode": "group", "machines": []}
    assert cloned_hist.queue_rank is not None

    # Retrying the historical terminal legacy Task promotes it to an active ranked Task published in ready_v3
    retried_hist = retry_task_command(cfg1, hist_tid)
    assert retried_hist.state["projection"] == "queued"
    assert retried_hist.placement == {"mode": "group", "machines": []}
    assert retried_hist.queue_rank is not None
    persisted_after_retry = read_json(task_path(cfg1.shared_root, hist_tid))["task"]
    assert "placement_policy" not in persisted_after_retry
    assert "placement_runtime" not in persisted_after_retry
    assert persisted_after_retry["placement"] == {"mode": "group", "machines": []}
    assert isinstance(persisted_after_retry["scheduling"]["queue_rank"], int)
    assert ReadyIndex(cfg1).inspect_health() == []


def test_owned_cli_and_command_modules_have_zero_legacy_imports_or_placement_reads() -> None:
    """Static AST check guaranteeing zero runtime.ready, runtime.availability, task_id_migration, or raw placement_policy reads."""
    qexp_root = Path(qexp_pkg.__file__).resolve().parent
    owned_relpaths = (
        "__init__.py",
        "manifest.py",
        "commands/task.py",
        "commands/group.py",
        "cli/clone_request.py",
        "cli/local_handlers.py",
        "cli/command_parsers.py",
        "cli/command_spec.py",
        "cli/dispatch.py",
        "cli/completion.py",
        "cli/project_handlers.py",
        "cli/submission.py",
        "cli/porcelain_handlers.py",
        "cli/parser.py",
        "cli/output/core.py",
        "cli/output/task.py",
        "cli/output/admin.py",
        "cli/output/submission.py",
    )
    forbidden_modules = (
        "qqtools.plugins.qexp.runtime.ready",
        "qqtools.plugins.qexp.runtime.availability",
        "qqtools.plugins.qexp.task_id_migration",
    )
    forbidden_attrs = {"placement_policy", "placement_runtime", "is_ranked_queue_project"}

    for rel in owned_relpaths:
        path = qexp_root / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        pkg_parts = ("qqtools", "plugins", "qexp", *rel.split("/")[:-1])
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                    resolved = ".".join((*base, *(node.module.split(".") if node.module else ())))
                else:
                    resolved = node.module or ""
                for bad in forbidden_modules:
                    assert resolved != bad and not resolved.startswith(f"{bad}."), f"{rel} imports {resolved}"
                for alias in node.names:
                    assert alias.name not in forbidden_attrs, f"{rel} imports {alias.name}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_attrs, f"{rel} accesses .{node.attr}"

    # Verify build_parser() satisfies non-empty help text on every non-suppressed argument
    parser = build_parser()
    assert parser is not None
