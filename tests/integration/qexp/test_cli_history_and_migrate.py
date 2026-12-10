"""Integration tests for `qexp history` newest-first pagination and `qexp admin migrate`."""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.cli import entrypoint
from qqtools.plugins.qexp.runtime import submission_plan
from qqtools.plugins.qexp.runtime.paths import shared_paths, task_path
from qqtools.plugins.qexp.runtime.registration_protocol import reservation_path
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.task_id_migration import (
    SUPPORTED_REQUIRED_CAPABILITIES,
    TASK_ID_MIGRATION_FENCE,
    _rebuild_observation,
)
from tests.fixtures.qexp_fault_worlds import make_schema6_project

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def test_history_cross_page_mixed_terminal_monotonic_order(tmp_path: Path, capsys) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    specs = [
        ("t1", "succeeded", "2026-12-07T01:00:00Z"),
        ("t2", "failed", "2026-12-07T02:00:00Z"),
        ("t3", "cancelled", "2026-12-07T03:00:00Z"),
        ("t4", "succeeded", "2026-12-07T04:00:00Z"),
        ("t5", "failed", "2026-12-07T05:00:00Z"),
    ]
    created_ids: list[str] = []
    for name, phase, ts in specs:
        rec = submit(cfg, ["true"], name=name)
        created_ids.append(rec.task_id)
        tpath = task_path(cfg.shared_root, rec.task_id)
        doc = read_json(tpath)
        doc["task"]["state"]["projection"] = phase
        doc["task"]["state"]["phase_changed_at"] = ts
        doc["meta"]["updated_at"] = ts
        doc["task"]["state"]["finished_at"] = ts
        atomic_replace(tpath, doc)

    # Rebuild observation index so recency partitions reflect the terminal timestamps.
    _rebuild_observation(cfg)

    seen_ids: list[str] = []
    seen_timestamps: list[str] = []
    cursor: str | None = None
    for _ in range(5):
        argv = ["--project", str(cfg.project_root), "history", "--page-size", "2", "--json"]
        if cursor is not None:
            argv.extend(["--cursor", cursor])
        rc = entrypoint.main(argv)
        assert rc == 0
        page = json.loads(capsys.readouterr().out)
        for item in page["items"]:
            seen_ids.append(item["task_id"])
            seen_timestamps.append(item["phase_changed_at"])
        cursor = page["next_cursor"]
        if cursor is None:
            break

    # Strictly newest-transition-first across all 5 mixed-terminal tasks across pages.
    assert seen_ids == list(reversed(created_ids))
    assert seen_timestamps == sorted(seen_timestamps, reverse=True)

    # The printed Plumbing continuation must preserve the ordering encoded in its cursor.
    assert entrypoint.main(["-p", str(cfg.project_root), "task", "list", "--order", "latest", "--page-size", "2"]) == 0
    first_page = capsys.readouterr().out
    following = next(line.strip() for line in first_page.splitlines() if "--cursor " in line)
    assert entrypoint.main(shlex.split(following)[1:]) == 0
    second_page = capsys.readouterr().out
    assert created_ids[2] in second_page and created_ids[1] in second_page
    assert created_ids[4] not in second_page

    # Single-phase filter works and human output renders cleanly.
    rc = entrypoint.main(["--project", str(cfg.project_root), "history", "--phase", "failed"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Recent completed tasks (newest first):" in out
    assert created_ids[4] in out
    assert created_ids[1] in out
    assert created_ids[0] not in out


def test_history_populates_attempt_duration_exit_code_and_handles_no_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from qqtools.plugins.qexp.runtime.observation import api as obs_api
    from qqtools.plugins.qexp.runtime.paths import attempt_path
    from qqtools.plugins.qexp.runtime.records import AttemptRecord

    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    t_failed = submit(cfg, ["false"], name="fail-job")
    t_ok = submit(cfg, ["true"], name="ok-job")
    t_cancelled = submit(cfg, ["true"], name="cancelled-queued")

    def _write_terminal(task_id: str, phase: str, changed_at: str, *, attempt_num: int | None, exit_code: int | None):
        tpath = task_path(cfg.shared_root, task_id)
        doc = read_json(tpath)
        doc["task"]["state"]["projection"] = phase
        doc["task"]["state"]["phase_changed_at"] = changed_at
        doc["meta"]["updated_at"] = changed_at
        if attempt_num is not None:
            doc["task"]["attempt_control"]["current_attempt_number"] = attempt_num
            doc["task"]["attempt_control"]["next_attempt_number"] = attempt_num + 1
        atomic_replace(tpath, doc)
        if attempt_num is not None:
            from qqtools.plugins.qexp.runtime.tasks import load_task

            task_rec = load_task(cfg, task_id)
            attempt = AttemptRecord.claimed(
                task_rec,
                "host",
                [0],
                "res-1",
                1,
                authority_mode="holder_bound",
                clock_evidence=None,
                attempt_id=f"attempt-{task_id}",
            )
            attempt.attempt_number = attempt_num
            attempt.phase = phase
            attempt.timestamps["process_created_at"] = "2026-12-07T01:00:00Z"
            attempt.timestamps["running_at"] = "2026-12-07T01:00:02Z"
            attempt.timestamps["finished_at"] = "2026-12-07T01:01:30Z"
            attempt.result["exit_code"] = exit_code
            apath = attempt_path(cfg.shared_root, task_id, attempt_num)
            apath.parent.mkdir(parents=True, exist_ok=True)
            atomic_replace(apath, attempt.to_dict())

    _write_terminal(t_failed.task_id, "failed", "2026-12-07T03:00:00Z", attempt_num=1, exit_code=2)
    _write_terminal(t_ok.task_id, "succeeded", "2026-12-07T02:00:00Z", attempt_num=1, exit_code=0)
    _write_terminal(t_cancelled.task_id, "cancelled", "2026-12-07T01:00:00Z", attempt_num=None, exit_code=None)
    _rebuild_observation(cfg)

    # Full page includes started_at, finished_at, exit_code for Attempt rows and null for no-Attempt row.
    assert entrypoint.main(["--project", str(cfg.project_root), "history", "--json"]) == 0
    page = json.loads(capsys.readouterr().out)
    by_id = {item["task_id"]: item for item in page["items"]}
    assert by_id[t_failed.task_id]["started_at"] == "2026-12-07T01:00:00Z"
    assert by_id[t_failed.task_id]["finished_at"] == "2026-12-07T01:01:30Z"
    assert by_id[t_failed.task_id]["exit_code"] == 2
    assert by_id[t_ok.task_id]["exit_code"] == 0
    assert by_id[t_cancelled.task_id]["started_at"] is None
    assert by_id[t_cancelled.task_id]["finished_at"] is None
    assert by_id[t_cancelled.task_id]["exit_code"] is None

    # Human output displays formatted elapsed duration and exit code.
    assert entrypoint.main(["--project", str(cfg.project_root), "history"]) == 0
    human = capsys.readouterr().out
    assert "1m 30s" in human
    assert "exit 2" in human

    # Attempt reads are bounded strictly to page_size accepted rows (even when filtering).
    from qqtools.plugins.qexp import task_list_observation

    attempt_reads: list[str] = []
    original_summary = task_list_observation.read_attempt_summary_fields

    def counted_summary(c, task):
        attempt_reads.append(task.task_id)
        return original_summary(c, task)

    monkeypatch.setattr(task_list_observation, "read_attempt_summary_fields", counted_summary)
    bounded_page = obs_api.list_history_page(cfg, page_size=1)
    assert len(bounded_page["items"]) == 1
    assert len(attempt_reads) == 1

    # check_read revision window still detects concurrent mutation after Attempt reads.
    from qqtools.plugins.qexp.runtime.observation import projection

    monkeypatch.setattr(
        projection,
        "check_read",
        lambda *_args: (_ for _ in ()).throw(obs_api.ObservationError("index_unavailable", "changed")),
    )
    with pytest.raises(obs_api.ObservationError, match="changed"):
        obs_api.list_history_page(cfg, page_size=2)


def test_admin_migrate_bypasses_format7_handles_blocker_apply_and_interrupted_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    cfg = make_schema6_project(tmp_path, monkeypatch)
    runtime_root = tmp_path / "local-machine"

    # 1. Early registration reservation blocker: downstream checks MUST NOT appear as verified.
    res_path = reservation_path(cfg)
    res_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(res_path, {"reservation": {"version": 1, "machine_name": "host"}})
    rc = entrypoint.main(
        [
            "--machine-runtime-root",
            str(runtime_root),
            "admin",
            "migrate",
            str(cfg.project_root),
            "--dry-run",
        ]
    )
    assert rc == 1
    blocked_out = capsys.readouterr().out
    assert "[blocked]" in blocked_out
    assert "[not checked]" in blocked_out
    assert "[manual]" in blocked_out
    assert "[verified]" not in blocked_out
    res_path.unlink()

    # 2. Clean dry-run on schema-6 succeeds via real `qexp admin migrate` (bypassing _resolve_cfg).
    rc = entrypoint.main(
        [
            "--machine-runtime-root",
            str(runtime_root),
            "admin",
            "migrate",
            str(cfg.project_root),
            "--dry-run",
        ]
    )
    assert rc == 0
    dry_out = capsys.readouterr().out
    assert "[verified]" in dry_out
    assert "[manual]" in dry_out
    assert "Ready to apply" in dry_out

    # 3. Interrupted fenced project dry-run reports interrupted state without format-7 rejection.
    schema_path = cfg.shared_root / "schema/version.json"
    schema_doc = read_json(schema_path)
    schema_doc["schema"]["required_capabilities"].append(TASK_ID_MIGRATION_FENCE)
    atomic_replace(schema_path, schema_doc)
    rc = entrypoint.main(
        [
            "--machine-runtime-root",
            str(runtime_root),
            "admin",
            "migrate",
            str(cfg.project_root),
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    interrupted_payload = json.loads(capsys.readouterr().out)
    assert interrupted_payload["state"] == "interrupted"

    # 4. Resume/apply completes cutover to schema 7.
    rc = entrypoint.main(
        [
            "--machine-runtime-root",
            str(runtime_root),
            "admin",
            "migrate",
            str(cfg.project_root),
            "--exclusive-storage",
            "--machines-drained",
        ]
    )
    assert rc == 0
    done_out = capsys.readouterr().out
    assert "Migrated" in done_out
    assert "rename_map.json" in done_out
    assert read_json(schema_path)["schema"]["version"] == 7


def _migration_cli(cfg, runtime, capsys, *, apply=False):
    flags = ["--exclusive-storage", "--machines-drained"] if apply else ["--dry-run"]
    code = entrypoint.main(
        ["--machine-runtime-root", str(runtime), "admin", "migrate", str(cfg.project_root), "--json", *flags]
    )
    streams = capsys.readouterr()
    return code, json.loads(streams.out), streams.err


def _snapshot(*roots):
    return {p: p.read_bytes() if p.is_file() else None for root in roots for p in root.rglob("*")}


def test_inspection_collects_independent_blockers_without_writes(tmp_path, monkeypatch, capsys):
    cfg = make_schema6_project(tmp_path, monkeypatch)
    root = cfg.shared_root
    runtime = tmp_path / "machine"
    project_id = read_json(root / "project/identity.json")["project"]["project_id"]
    for index in range(7):
        atomic_replace(
            runtime / f"cpu-reservations/active/r{index}.json",
            {"reservation": {"reservation_id": f"r{index}", "project_id": project_id, "task_id": "same"}},
        )
    journal = root / "schema/group-ready-members-upgrade.json"
    atomic_replace(journal, {"group_ready_members_upgrade": {"phase": "building", "activation_id": "session-1"}})
    active = shared_paths(root)["group_control_active"] / "remove.json"
    atomic_replace(
        active,
        {"group_control": {"state": "blocked", "operation_id": "remove", "blocked_reason": "membership_uncertified"}},
    )
    atomic_replace(root / "claims/archive/legacy/1.json", {"claim_archive": {"task_id": "other", "claim": {}}})
    (root / "tasks/bad.json").write_text("{")
    (root / "attempts/bad").mkdir()
    (root / "attempts/bad/1.json").write_text(json.dumps({"attempt": {"task_id": "bad", "phase": "running"}}))
    atomic_replace(root / "progress-v3/legacy/bad.json", {"task_id": "other"})
    before = _snapshot(root, runtime)
    for apply in (False, True):
        code, payload, log = _migration_cli(cfg, runtime, capsys, apply=apply)
        assert code == 1 and payload["state"] == "blocked" and payload["blocker"]
        checks = {c["category"]: c for c in payload["checks"]}
        for key in (
            "local_drain",
            "operations",
            "tasks",
            "attempts",
            "claims",
        ):
            assert checks[key]["status"] == "blocked", checks[key]
        assert checks["membership"]["status"] == "not_checked"
        observation = checks["local_drain"]["details"]["observation"]
        assert observation["counts"]["cpu_active"] == 7 and len(observation["examples"]["cpu_active"]) == 5
        for key, path in (
            ("group_ready_members_upgrade", journal),
            ("progress", root / "progress-v3/legacy/bad.json"),
        ):
            assert checks[key]["status"] == "warning"
            assert checks[key]["details"]["warnings"]["examples"][0]["path"] == str(path)
        assert "membership_uncertified" in checks["operations"]["reason"]
        assert "initial inventory" in log
        assert _snapshot(root, runtime) == before


def test_unexpected_work_directory_blocks_preview_and_apply(tmp_path, monkeypatch, capsys):
    cfg = make_schema6_project(tmp_path, monkeypatch)
    directory = cfg.shared_root / "upgrades/task-id-v140"
    directory.mkdir(parents=True)
    before = _snapshot(cfg.shared_root)
    for apply in (True, False):
        code, payload, _ = _migration_cli(cfg, tmp_path / "local-machine", capsys, apply=apply)
        assert code == 1 and str(directory) in payload["blocker"]
        assert _snapshot(cfg.shared_root) == before


def test_verified_rebuild_phase_survives_local_blocker(tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp import task_id_migration as migration

    cfg = make_schema6_project(tmp_path, monkeypatch)
    runtime = tmp_path / "local-machine"
    with monkeypatch.context() as patch:

        def interrupt(*args):
            raise InterruptedError("test interruption")

        patch.setattr(migration, "_rebuild", interrupt)
        assert _migration_cli(cfg, runtime, capsys, apply=True)[0] == 1
    project_id = read_json(cfg.shared_root / "project/identity.json")["project"]["project_id"]
    reservation = runtime / "cpu-reservations/provisional/r.json"
    atomic_replace(reservation, {"reservation": {"reservation_id": "r", "project_id": project_id}})
    work = cfg.shared_root / "upgrades/task-id-v140"
    before = _snapshot(work, runtime)
    for apply in (False, True):
        code, payload, _ = _migration_cli(cfg, runtime, capsys, apply=apply)
        assert (code, payload["state"], payload["phase"]) == (1, "blocked", "rebuild")
        assert "local reservations" in payload["blocker"]
        assert (
            "Keep storage exclusive" in payload["next_action"]
            and "--exclusive-storage --machines-drained" in payload["next_action"]
        )
        assert _snapshot(work, runtime) == before
    reservation.unlink()
    assert _migration_cli(cfg, runtime, capsys, apply=True)[1]["state"] == "completed"


def test_cli_reports_progress_during_slow_inventory(tmp_path, monkeypatch):
    import subprocess
    import sys

    cfg = make_schema6_project(tmp_path, monkeypatch)
    script = """
import sys, time
from qqtools.plugins.qexp import task_id_migration
from qqtools.plugins.qexp.cli.entrypoint import main
inventory = task_id_migration._inventory
def slow_inventory(*args, **kwargs):
    time.sleep(2.5)
    return inventory(*args, **kwargs)
task_id_migration._inventory = slow_inventory
raise SystemExit(main(sys.argv[1:]))
"""
    with subprocess.Popen(
        [
            sys.executable,
            "-c",
            script,
            "--machine-runtime-root",
            str(tmp_path / "machine"),
            "admin",
            "migrate",
            str(cfg.project_root),
            "--dry-run",
            "--json",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as child:
        assert "migration admission" in child.stderr.readline()
        assert child.poll() is None
        stdout, stderr = child.communicate(timeout=30)
    assert child.returncode == 0 and json.loads(stdout)["state"] == "ready"
    assert 2 <= stderr.count("initial inventory") <= 5 and "records=" in stderr


def test_busy_lock_and_unsafe_root_leave_inventory_unchecked(tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp.runtime.locks import schema_lock

    cfg = make_schema6_project(tmp_path, monkeypatch)
    with schema_lock(cfg.shared_root):
        code, data, _ = _migration_cli(cfg, tmp_path / "machine", capsys)
    assert code == 1 and str(cfg.shared_root / "locks/schema.lock") in data["blocker"]
    assert all(check["status"] == "not_checked" for check in data["checks"] if check["category"] == "tasks")
    alias = tmp_path / "alias"
    alias.symlink_to(cfg.project_root, target_is_directory=True)
    code = entrypoint.main(["admin", "migrate", str(alias), "--dry-run", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert code == 1 and all(
        check["status"] == "not_checked" for check in data["checks"] if check["category"] == "attempts"
    )
