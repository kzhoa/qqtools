"""Integration tests for `qexp clone` (L0)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.commands.group import create_group, group_control
from qqtools.plugins.qexp.commands.last_pointer import read_last_task_id, record_last_task
from qqtools.plugins.qexp.commands.task import cancel
from qqtools.plugins.qexp.layout import project_id
from qqtools.plugins.qexp.runtime.paths import attempt_path, group_path, machine_path, submission_path, task_path
from qqtools.plugins.qexp.runtime.records import AttemptRecord
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.scheduling.offline_authority import fail_attempt
from tests.helpers.qexp.scheduling import authorize_launch, claim_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _setup_project(tmp_path: Path, monkeypatch, machine_name: str = "gpu-1"):
    monkeypatch.setattr("qqtools.plugins.qexp.cli.submission.ensure_local_agent_active", lambda *a, **k: False)
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir(parents=True, exist_ok=True)
    runtime_root = tmp_path / f"rt-{machine_name}"
    cfg = init_shared_root(proj_dir / ".qexp", machine_name, runtime_root=runtime_root)
    initialize_machine(runtime_root, machine_name)
    MachineRuntime(runtime_root).ensure_binding(cfg.shared_root, machine_name)
    base = [
        "--project",
        str(cfg.shared_root),
        "--runtime-root",
        str(cfg.runtime_root),
        "--machine-runtime-root",
        str(runtime_root),
    ]
    return proj_dir, cfg, runtime_root, base


def _register_peer_machine(cfg, tmp_path: Path, peer_name: str, *, gpus: int = 4) -> Path:
    peer_rt = tmp_path / f"rt-{peer_name}"
    initialize_machine(peer_rt, peer_name)
    register_projects(peer_rt, [cfg.shared_root])
    return peer_rt


def test_clone_cancelled_task_preserves_source_and_inherits_defaults(tmp_path: Path, monkeypatch, capsys) -> None:
    proj_dir, cfg, runtime_root, base = _setup_project(tmp_path, monkeypatch)
    work_dir = tmp_path / "exp_workdir"
    work_dir.mkdir()
    other_cwd = tmp_path / "somewhere_else"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    create_group(cfg, "grp-a", workers=["gpu-1"])
    assert main([*base, "group", "set", "grp-a", "--live-progress"]) == 0
    capsys.readouterr()
    [src] = submit_specs(
        cfg,
        [
            {
                "name": "lr-sweep",
                "command": ["python", "train.py", "--lr", "1e-2"],
                "working_directory": str(work_dir),
                "requested_gpus": 1,
                "home_machine": "gpu-1",
                "sharing_mode": "private",
                "live_progress": False,
                "env": {"LR": "1e-2", "API_TOKEN": "supersecret", "REMOVE_ME": "1"},
                "inherit_env": "local",
            }
        ],
        group_name="grp-a",
    )
    cancel(cfg, src.task_id)
    src_bytes_before = task_path(cfg.shared_root, src.task_id).read_bytes()

    # Downstream dependent of src must stay pointed at src, not the clone.
    [dep_child] = submit_specs(
        cfg,
        [
            {
                "name": "eval-child",
                "command": ["python", "eval.py"],
                "working_directory": str(work_dir),
                "requested_gpus": 1,
                "depends_on_task_ids": [src.task_id],
            }
        ],
        group_name="grp-a",
    )
    record_last_task(runtime_root, project_id(cfg.shared_root), src.task_id)
    capsys.readouterr()

    rc = main(
        [
            *base,
            "clone",
            src.task_id[:6],
            "--gpus",
            "2",
            "-e",
            "SEED=2",
            "--unset-env",
            "REMOVE_ME",
            "--",
            "python",
            "train.py",
            "--lr",
            "1e-4",
            "--project",
            "ignored-app-flag",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert f"Cloned {src.task_id} -> " in captured.out
    assert "(lr-sweep) · 2 GPU · gpu-1" in captured.out
    assert "supersecret" not in captured.out
    assert "supersecret" not in captured.err
    assert "secret-like key(s) (API_TOKEN)" in captured.err

    new_id = read_last_task_id(runtime_root, cfg, project_id=project_id(cfg.shared_root))
    assert new_id != src.task_id
    cloned = load_task(cfg, new_id)
    assert cloned.name == "lr-sweep"
    assert cloned.group_name == "grp-a"
    assert cloned.spec.command == ["python", "train.py", "--lr", "1e-4", "--project", "ignored-app-flag"]
    assert cloned.spec.requested_gpus == 2
    assert cloned.spec.requested_cpus is None
    assert cloned.spec.lane == "gpu"
    assert cloned.spec.working_directory == str(work_dir.resolve())
    assert cloned.depends_on_task_ids == []

    op_doc = read_json(submission_path(cfg.shared_root, cloned.submission_operation_id))
    assert op_doc["task_env"]["tasks"][0]["explicit_env"] == {
        "API_TOKEN": "supersecret",
        "LR": "1e-2",
        "SEED": "2",
    }
    assert op_doc["task_env"]["tasks"][0]["inherit_mode"] == "local"
    assert op_doc["live_progress_selection"]["tasks"][0]["requested"] is False

    # Source task and downstream dependent remain untouched.
    assert task_path(cfg.shared_root, src.task_id).read_bytes() == src_bytes_before
    assert load_task(cfg, src.task_id).state["projection"] == "cancelled"
    assert load_task(cfg, dep_child.task_id).depends_on_task_ids == [src.task_id]


def test_clone_across_phases_and_cross_lane_switching(tmp_path: Path, monkeypatch, capsys) -> None:
    _, cfg, _, base = _setup_project(tmp_path, monkeypatch)
    create_group(cfg, "g1", workers=["gpu-1"])

    # Failed task -> clone to CPU lane via --cpus 4
    t_fail = submit(cfg, ["python", "fail.py"], name="fail-job", group="g1", working_dir=tmp_path)
    att = claim_task(cfg, t_fail.task_id, [0])
    assert att is not None
    assert authorize_launch(cfg, t_fail.task_id, att.attempt_id, att.current_fencing_token)
    assert fail_attempt(cfg, t_fail.task_id, att.attempt_id, att.current_fencing_token, "nonzero_exit")

    assert main([*base, "clone", t_fail.task_id, "--cpus", "4", "--json"]) == 0
    res_cpu = json.loads(capsys.readouterr().out)
    assert res_cpu["outcome"] == "committed"
    assert res_cpu["group"] == {"name": "g1", "source": "inherited", "disposition": "reused"}
    cpu_task = load_task(cfg, res_cpu["task_ids"][0])
    assert cpu_task.spec.lane == "cpu"
    assert cpu_task.spec.requested_gpus == 0
    assert cpu_task.spec.requested_cpus == 4

    # CPU task -> clone to GPU lane via --gpus 2; also --cpu shorthand
    assert main([*base, "clone", cpu_task.task_id, "--gpus", "2", "--json"]) == 0
    res_gpu = json.loads(capsys.readouterr().out)
    gpu_task = load_task(cfg, res_gpu["task_ids"][0])
    assert gpu_task.spec.lane == "gpu"
    assert gpu_task.spec.requested_gpus == 2
    assert gpu_task.spec.requested_cpus is None

    assert main([*base, "clone", gpu_task.task_id, "--cpu", "--json"]) == 0
    res_cpu_1 = json.loads(capsys.readouterr().out)
    cpu1_task = load_task(cfg, res_cpu_1["task_ids"][0])
    assert cpu1_task.spec.lane == "cpu"
    assert cpu1_task.spec.requested_gpus == 0
    assert cpu1_task.spec.requested_cpus == 1

    # --gpus 0 without --cpus/--cpu fails with exit 2
    assert main([*base, "clone", gpu_task.task_id, "--gpus", "0", "--json"]) == 2
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["outcome"] == "rejected"
    assert err_payload["error"]["code"] == "invalid_input"

    # Negative --gpus fails with exit 2 (both alone and combined with --cpus)
    assert main([*base, "clone", gpu_task.task_id, "--gpus", "-1"]) == 2
    assert "non-negative" in capsys.readouterr().err
    assert main([*base, "clone", gpu_task.task_id, "--gpus", "-1", "--cpus", "2"]) == 2
    assert "non-zero --gpus" in capsys.readouterr().err

    # Also verify queued, blocked, running, and succeeded phases are all cloneable.
    t_queued = submit(cfg, ["echo", "queued"], group="g1", working_dir=tmp_path)
    assert main([*base, "clone", t_queued.task_id, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "committed"

    t_blocked = submit(
        cfg,
        ["echo", "blocked"],
        group="g1",
        working_dir=tmp_path,
        depends_on_task_ids=[t_fail.task_id],
    )
    t_b_rec = load_task(cfg, t_blocked.task_id)
    t_b_rec.state = {"projection": "blocked", "reason": "dependency_failed"}
    save_task(cfg, t_b_rec)
    assert main([*base, "clone", t_blocked.task_id, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "committed"

    t_running = submit(cfg, ["echo", "running"], group="g1", working_dir=tmp_path)
    run_att = claim_task(cfg, t_running.task_id, [0])
    assert run_att is not None
    assert authorize_launch(cfg, t_running.task_id, run_att.attempt_id, run_att.current_fencing_token)
    assert main([*base, "clone", t_running.task_id, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "committed"

    t_succ = submit(cfg, ["echo", "succ"], group="g1", working_dir=tmp_path)
    t_s_rec = load_task(cfg, t_succ.task_id)
    t_s_rec.state = {"projection": "succeeded", "reason": "exit_zero"}
    save_task(cfg, t_s_rec)
    assert main([*base, "clone", t_succ.task_id, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "committed"


def test_clone_dry_run_redaction_and_uncopied_deps_and_paused_group(tmp_path: Path, monkeypatch, capsys) -> None:
    _, cfg, runtime_root, base = _setup_project(tmp_path, monkeypatch)
    create_group(cfg, "paused-g", workers=["gpu-1"])
    group_control(cfg, "paused-g", "pause")
    deps = [submit(cfg, ["echo", f"d{i}"], group="paused-g", working_dir=tmp_path).task_id for i in range(4)]
    [src] = submit_specs(
        cfg,
        [
            {
                "name": None,
                "command": ["python", "main.py"],
                "working_directory": str(tmp_path),
                "requested_gpus": 1,
                "depends_on_task_ids": deps,
                "env": {"SECRET_KEY": "dontleak", "A": "1", "B": "2"},
            }
        ],
        group_name="paused-g",
    )
    record_last_task(runtime_root, project_id(cfg.shared_root), src.task_id)
    capsys.readouterr()

    # Dry run human output shows provenance, overrides, paused note, and bounded stderr deps note.
    rc = main(
        [
            *base,
            "clone",
            "@last",
            "--dry-run",
            "--cwd",
            "sub",
            "-e",
            "C=3",
            "--unset-env",
            "B",
        ]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert f"cloned from: {src.task_id}" in cap.out
    assert "overrides: cwd=" in cap.out
    assert "env (+C, -B)" in cap.out
    assert "env keys: A, C, SECRET_KEY" in cap.out
    assert "dontleak" not in cap.out and "dontleak" not in cap.err
    assert "Note: Group 'paused-g' is paused (task will stay queued until resumed)." in cap.out
    assert "qexp: Note: source dependencies (" in cap.err
    assert "and 1 more) were not copied (pass --depends-on to keep)." in cap.err
    # @last must NOT move on dry-run
    assert read_last_task_id(runtime_root, cfg, project_id=project_id(cfg.shared_root)) == src.task_id

    # Quiet mode suppresses both paused note and deps note.
    rc_q = main([*base, "clone", "@last", "--quiet"])
    assert rc_q == 0
    cap_q = capsys.readouterr()
    new_id = cap_q.out.strip()
    assert len(new_id) == 12
    assert "not copied" not in cap_q.err
    assert "paused" not in cap_q.out
    # Derived name when source name was None
    assert load_task(cfg, new_id).name == "main"

    # Explicit --depends-on suppresses the uncopied-deps note.
    capsys.readouterr()
    assert main([*base, "clone", src.task_id, "--depends-on", deps[0]]) == 0
    assert "not copied" not in capsys.readouterr().err


def test_clone_three_way_operation_and_uncommitted_cleanup_fail_closed(tmp_path: Path, monkeypatch, capsys) -> None:
    _, cfg, _, base = _setup_project(tmp_path, monkeypatch)

    # 1. Valid 1.4.x operation without task_env key succeeds cleanly
    legacy_no_task_env = submit(cfg, ["echo", "legacy-op"], working_dir=tmp_path)
    op_p = submission_path(cfg.shared_root, legacy_no_task_env.submission_operation_id)
    op_doc = read_json(op_p)
    op_doc.pop("task_env", None)
    atomic_replace(op_p, op_doc)
    assert main([*base, "clone", legacy_no_task_env.task_id, "--unset-env", "ABSENT_KEY", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "committed"

    # 2a. Uncommitted staged task (submission_operation_id = None) -> fail closed (exit 1)
    uncommitted_none = submit(cfg, ["echo", "uncommitted-none"], working_dir=tmp_path)
    t_rec = load_task(cfg, uncommitted_none.task_id)
    t_rec.submission_operation_id = None
    save_task(cfg, t_rec)
    assert main([*base, "clone", uncommitted_none.task_id, "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["outcome"] == "rejected"

    # 2a. Missing operation file -> fail closed (exit 1)
    t_missing = submit(cfg, ["echo", "missing-op"], working_dir=tmp_path)
    submission_path(cfg.shared_root, t_missing.submission_operation_id).unlink()
    assert main([*base, "clone", t_missing.task_id, "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["outcome"] == "rejected"

    # 2b. Corrupt operation JSON -> fail closed (exit 1)
    t_corrupt = submit(cfg, ["echo", "corrupt-op"], working_dir=tmp_path)
    submission_path(cfg.shared_root, t_corrupt.submission_operation_id).write_text("{corrupt", encoding="utf-8")
    assert main([*base, "clone", t_corrupt.task_id, "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["outcome"] == "rejected"

    # 2c. Uncommitted operation (state != committed) -> fail closed (exit 1)
    t_uncommitted = submit(cfg, ["echo", "uncommitted"], working_dir=tmp_path)
    up = submission_path(cfg.shared_root, t_uncommitted.submission_operation_id)
    udoc = read_json(up)
    udoc["submission"]["state"] = "preparing"
    atomic_replace(up, udoc)
    assert main([*base, "clone", t_uncommitted.task_id, "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["outcome"] == "rejected"

    # 3. Corrupt task_env digest -> fail closed (exit 1)
    [t_bad_env] = submit_specs(
        cfg,
        [{"command": ["echo", "bad-env"], "working_directory": str(tmp_path), "requested_gpus": 1, "env": {"A": "1"}}],
    )
    bp = submission_path(cfg.shared_root, t_bad_env.submission_operation_id)
    bdoc = read_json(bp)
    bdoc["task_env"]["env_digest"] = "0" * 64
    atomic_replace(bp, bdoc)
    assert main([*base, "clone", t_bad_env.task_id, "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["outcome"] == "rejected"

    # Cleanup-blocked task -> fail closed (exit 1)
    t_cleaning = submit(cfg, ["echo", "cleaning"], working_dir=tmp_path)
    c_rec = load_task(cfg, t_cleaning.task_id)
    c_rec.control["cleanup_operation_id"] = "clean-op-1"
    save_task(cfg, c_rec)
    assert main([*base, "clone", t_cleaning.task_id, "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["outcome"] == "rejected"


def test_clone_placement_sanitization_and_cross_machine_group_mismatch(tmp_path: Path, monkeypatch, capsys) -> None:
    _, cfg1, _, base1 = _setup_project(tmp_path, monkeypatch, machine_name="gpu-1")
    rt2 = _register_peer_machine(cfg1, tmp_path, "gpu-2")
    rt3 = _register_peer_machine(cfg1, tmp_path, "gpu-3")
    base2 = [
        "--project",
        str(cfg1.shared_root),
        "--runtime-root",
        str(cfg1.runtime_root),
        "--machine-runtime-root",
        str(rt2),
    ]
    base3 = [
        "--project",
        str(cfg1.shared_root),
        "--runtime-root",
        str(cfg1.runtime_root),
        "--machine-runtime-root",
        str(rt3),
    ]

    create_group(cfg1, "g-two", workers=["gpu-1", "gpu-2"])
    create_group(cfg1, "g-other", workers=["gpu-2", "gpu-3"])
    [src] = submit_specs(
        cfg1,
        [
            {
                "name": "spill-job",
                "command": ["python", "train.py"],
                "working_directory": str(tmp_path),
                "requested_gpus": 1,
                "home_machine": "gpu-1",
                "sharing_mode": "spillover",
                "fallback_machines": ["gpu-2"],
                "offer_after_seconds": None,
                "env": {"FOO": "bar"},
            }
        ],
        group_name="g-two",
    )

    # 1. Cross-machine clone from gpu-3 (not in g-two) fails closed with actionable hints (exit 2).
    assert main([*base3, "clone", src.task_id]) == 2
    err = capsys.readouterr().err
    assert "not an active worker in Group 'g-two'" in err
    assert "--home-machine gpu-1" in err
    assert "--workers <machine>" in err
    assert "--no-group" in err

    # 1b. Cross-machine clone from gpu-3 with --workers gpu-3 previews overrides and expands g-two cleanly.
    assert main([*base3, "clone", src.task_id, "--workers", "gpu-3", "--dry-run"]) == 0
    dry_workers_out = capsys.readouterr().out
    assert "overrides: workers=gpu-3" in dry_workers_out
    assert main([*base3, "clone", src.task_id, "--workers", "gpu-3", "--json"]) == 0
    expanded_res = json.loads(capsys.readouterr().out)
    assert expanded_res["outcome"] == "committed"
    expanded_task = load_task(cfg1, expanded_res["task_ids"][0])
    assert expanded_task.group_name == "g-two"
    assert expanded_task.placement_policy["home_machine"] == "gpu-3"
    assert set(read_json(group_path(cfg1.shared_root, "g-two"))["group"]["worker_set"]) == {"gpu-1", "gpu-2", "gpu-3"}

    # 2. Same-group cross-machine clone from gpu-2 strips gpu-2 from fallback_constraint -> falls back to "group"
    # AND resamples submitting_runtime_id & captured env from gpu-2!
    assert main([*base2, "clone", src.task_id, "--dry-run", "--json"]) == 0
    dry_sanitized = json.loads(capsys.readouterr().out)
    assert dry_sanitized["preview"]["tasks"][0]["sources"]["fallback_machines"] == "cli"
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.gpu2.example")
    assert main([*base2, "clone", src.task_id, "--json"]) == 0
    res2 = json.loads(capsys.readouterr().out)
    t2 = load_task(cfg1, res2["task_ids"][0])
    assert t2.placement_policy["home_machine"] == "gpu-2"
    assert t2.placement_policy["fallback_constraint"] == "group"
    op2 = read_json(submission_path(cfg1.shared_root, t2.submission_operation_id))
    assert (
        op2["task_env"]["submitting_runtime_id"]
        != read_json(submission_path(cfg1.shared_root, src.submission_operation_id))["task_env"][
            "submitting_runtime_id"
        ]
    )
    assert op2["task_env"]["captured_present"].get("HF_ENDPOINT") == "https://mirror.gpu2.example"

    # 3. --no-group automatically resets sharing to private and clears fallback/offer
    assert main([*base3, "clone", src.task_id, "--no-group", "--json"]) == 0
    res3 = json.loads(capsys.readouterr().out)
    assert res3["group"] == {"name": None, "source": "none", "disposition": "none"}
    t3 = load_task(cfg1, res3["task_ids"][0])
    assert t3.group_name is None
    assert t3.placement_policy["sharing_mode"] == "private"
    assert t3.placement_policy["fallback_constraint"] == "group"
    assert t3.placement_policy["offer_after_seconds"] is None

    # 4. --no-group --sharing spillover fails exit 2
    assert main([*base3, "clone", src.task_id, "--no-group", "--sharing", "spillover", "--json"]) == 2
    capsys.readouterr()

    # 5. --sharing private clears fallback and offer_after; --sharing private --offer-after fails exit 2
    assert main([*base1, "clone", src.task_id, "--sharing", "private", "--json"]) == 0
    t5 = load_task(cfg1, json.loads(capsys.readouterr().out)["task_ids"][0])
    assert t5.placement_policy["sharing_mode"] == "private"
    assert t5.placement_policy["fallback_constraint"] == "group"
    assert main([*base1, "clone", src.task_id, "--sharing", "private", "--offer-after", "10m", "--json"]) == 2
    capsys.readouterr()

    # 6. --group g-other resets fallback_constraint to "group"
    assert main([*base2, "clone", src.task_id, "--group", "g-other", "--json"]) == 0
    t6 = load_task(cfg1, json.loads(capsys.readouterr().out)["task_ids"][0])
    assert t6.group_name == "g-other"
    assert t6.placement_policy["fallback_constraint"] == "group"

    # 7. Inherited offer_after_seconds is preserved when --sharing is omitted, and cleared on explicit --sharing spillover
    [timed_src] = submit_specs(
        cfg1,
        [
            {
                "name": "timed-spill",
                "command": ["python", "train.py"],
                "working_directory": str(tmp_path),
                "requested_gpus": 1,
                "home_machine": "gpu-1",
                "sharing_mode": "spillover",
                "offer_after_seconds": 600,
            }
        ],
        group_name="g-two",
    )
    assert main([*base1, "clone", timed_src.task_id, "--json"]) == 0
    t7_preserved = load_task(cfg1, json.loads(capsys.readouterr().out)["task_ids"][0])
    assert t7_preserved.placement_policy["sharing_mode"] == "spillover"
    assert t7_preserved.placement_policy["offer_after_seconds"] == 600

    assert main([*base1, "clone", timed_src.task_id, "--sharing", "spillover", "--json"]) == 0
    t7_reset = load_task(cfg1, json.loads(capsys.readouterr().out)["task_ids"][0])
    assert t7_reset.placement_policy["sharing_mode"] == "spillover"
    assert t7_reset.placement_policy["offer_after_seconds"] is None

    # 8. Leading KEY=VALUE extraction after `--` and explicit `--name` override
    assert main([*base1, "clone", src.task_id, "--name", "custom-fork", "--", "SEED=99", "python", "eval.py"]) == 0
    capsys.readouterr()
    fork_id = read_last_task_id(cfg1.runtime_root.parent / "rt-gpu-1", cfg1, project_id=project_id(cfg1.shared_root))
    fork_task = load_task(cfg1, fork_id)
    assert fork_task.name == "custom-fork"
    assert fork_task.spec.command == ["python", "eval.py"]
    fork_op = read_json(submission_path(cfg1.shared_root, fork_task.submission_operation_id))
    assert fork_op["task_env"]["tasks"][0]["explicit_env"]["SEED"] == "99"


def test_clone_validation_edges_and_cancelled_retry_show_why_loop(tmp_path: Path, monkeypatch, capsys) -> None:
    _, cfg, runtime_root, base = _setup_project(tmp_path, monkeypatch)
    [src] = submit_specs(
        cfg,
        [
            {
                "name": "cancelled-baseline",
                "command": ["python", "train.py"],
                "working_directory": str(tmp_path),
                "requested_gpus": 1,
                "env": {"LR": "1e-3", "SECRET_KEY": "hidden"},
            }
        ],
    )
    att = claim_task(cfg, src.task_id, [0])
    assert att is not None
    ap = attempt_path(cfg.shared_root, src.task_id, att.attempt_number)
    arec = AttemptRecord.from_dict(read_json(ap))
    arec.phase = "cancelled"
    arec.result.update(exit_code=None, category="cancelled", reason="terminated_by_agent")
    arec.termination.update(result="terminated")
    atomic_replace(ap, arec.to_dict())
    t = load_task(cfg, src.task_id)
    t.state = {"projection": "cancelled", "reason": "terminated_by_agent"}
    t.claim_control["active_claim"] = None
    save_task(cfg, t)

    # Target rules: phase handles and names rejected with exit 2
    for bad_target in ("@failed", "@all", "cancelled-baseline"):
        assert main([*base, "clone", bad_target]) == 2
        capsys.readouterr()

    # Conflicting -e and --unset-env fails with exit 2
    assert main([*base, "clone", src.task_id, "-e", "LR=1e-4", "--unset-env", "LR"]) == 2
    capsys.readouterr()

    # Reserved env key in -e, --unset-env, or `env` wrapper fails with exit 2
    assert main([*base, "clone", src.task_id, "-e", "CUDA_VISIBLE_DEVICES=0"]) == 2
    capsys.readouterr()
    assert main([*base, "clone", src.task_id, "--unset-env", "QEXP_TASK_ID"]) == 2
    capsys.readouterr()
    assert main([*base, "clone", src.task_id, "--", "env", "QEXP_FOO=1", "python"]) == 2
    capsys.readouterr()

    # --offer-after on inherited private task without --sharing spillover fails exit 2
    assert main([*base, "clone", src.task_id, "--offer-after", "5m"]) == 2
    capsys.readouterr()

    # [C3a] + [C1] `qexp show` on cancelled task shows Env keys (no values) and Next: qexp clone <id>
    assert main([*base, "show", src.task_id]) == 0
    show_out = capsys.readouterr().out
    assert "Env keys: LR, SECRET_KEY" in show_out
    assert "hidden" not in show_out
    assert f"clone {src.task_id}" in show_out

    # [C1] `qexp why` on cancelled task suggests `qexp clone <id>`
    assert main([*base, "why", src.task_id]) == 0
    why_out = capsys.readouterr().out
    assert f"clone {src.task_id}" in why_out

    # [C1] single-target `qexp retry` on cancelled task preserves JSON next_action=show and adds clone in human stderr
    assert main([*base, "retry", src.task_id, "--format", "json"]) == 1
    retry_json = json.loads(capsys.readouterr().out)["error"]
    assert "show" in retry_json["next_action"]
    assert any("clone" in step["command"] for step in retry_json.get("remediation", []))

    assert main([*base, "retry", src.task_id]) == 1
    retry_err = capsys.readouterr().err
    assert f"show {src.task_id}" in retry_err
    assert f"clone {src.task_id}" in retry_err

    # [F1] When cancelled task is cleanup-blocked (termination_recovery_pending), retry must NOT suggest clone.
    t_cleaning = load_task(cfg, src.task_id)
    t_cleaning.control["cleanup_state"] = "waiting_ack"
    save_task(cfg, t_cleaning)
    assert main([*base, "retry", src.task_id, "--format", "json"]) == 1
    cleaning_retry_json = json.loads(capsys.readouterr().out)["error"]
    assert cleaning_retry_json["code"] == "termination_recovery_pending"
    assert "show" in cleaning_retry_json["next_action"]
    assert "remediation" not in cleaning_retry_json
    assert main([*base, "retry", src.task_id]) == 1
    cleaning_retry_err = capsys.readouterr().err
    cleaning_next_lines = [line for line in cleaning_retry_err.splitlines() if line.startswith("Next:")]
    assert len(cleaning_next_lines) == 1
    assert f"show {src.task_id}" in cleaning_next_lines[0]
    assert f"clone {src.task_id}" not in cleaning_retry_err
    t_cleaning.control["cleanup_state"] = None
    save_task(cfg, t_cleaning)

    # [C2] multi-target `qexp retry` skipping already_cancelled suggests `qexp clone <first_cancelled_id>`
    t2 = submit(cfg, ["echo", "two"], working_dir=tmp_path)
    assert main([*base, "retry", "--yes", src.task_id, t2.task_id]) == 1
    batch_out = capsys.readouterr().out
    assert f"clone {src.task_id}" in batch_out

    # Idempotency replay does not overwrite @last once @last moved
    record_last_task(runtime_root, project_id(cfg.shared_root), src.task_id)
    assert main([*base, "clone", "@last", "--idempotency-key", "idem-1", "--json"]) == 0
    first_clone_id = json.loads(capsys.readouterr().out)["task_ids"][0]
    assert read_last_task_id(runtime_root, cfg, project_id=project_id(cfg.shared_root)) == first_clone_id
    # Replay with same idempotency key returns the same task_id
    other = submit(cfg, ["echo", "newer"], working_dir=tmp_path)
    record_last_task(runtime_root, project_id(cfg.shared_root), other.task_id)
    assert main([*base, "clone", src.task_id, "--idempotency-key", "idem-1", "--json"]) == 0
    replay_id = json.loads(capsys.readouterr().out)["task_ids"][0]
    assert replay_id == first_clone_id
    assert read_last_task_id(runtime_root, cfg, project_id=project_id(cfg.shared_root)) == other.task_id
    assert os.path.exists(machine_path(cfg.shared_root, "gpu-1"))
    assert not group_path(cfg.shared_root, "nonexistent").exists()
