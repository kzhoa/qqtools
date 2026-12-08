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

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _make_schema6_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from qqtools.plugins.qexp.runtime.group_discovery import locator
    from qqtools.plugins.qexp.runtime.group_namespace import authority_path

    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    with monkeypatch.context() as patch:
        patch.setattr(submission_plan, "new_task_id", lambda: "legacy-task-0")
        submit_specs(cfg, [{"command": ["true"]}], idempotency_key="k0")
    submit(cfg, ["true"])
    root = cfg.shared_root
    pin = authority_path(root)
    identity = read_json(pin)["group_directory"]
    atomic_replace(
        root / "schema/group-authority.json",
        {
            "group_authority": {
                "version": 1,
                "source": "groups",
                "destination": "groups-v2",
                "phase": "completed",
                "project_id": identity["project_id"],
                "shared_root": str(root),
                "source_identity": identity,
            }
        },
    )
    layout = locator.read_group_service_layout_marker(root)
    atomic_replace(
        root / "schema/group-service.json",
        {
            "version": 1,
            "revision": 1,
            "protocol": "group-service-v1",
            "identity": layout["identity"],
            "state": "active",
            "writer_floor": "1.3.22",
            "activation_epoch": "1" * 32,
            "layout": {"revision": 1, "manifest_digest": layout["manifest_digest"]},
            "bootstrap": {
                "generation": "2" * 32,
                "phase": "complete",
                "stable_pass": 1,
                "post_fence": True,
                "completed_at": layout["created_at"],
                "cursors": {
                    key: {"directory_revision": None, "cookie": 0, "complete": True}
                    for key in (
                        "groups",
                        "submissions",
                        "submission_control",
                        "group_control",
                        "cleanup",
                        "discovery_debt",
                    )
                },
            },
            "diagnostic": None,
            "updated_at": layout["created_at"],
        },
    )
    atomic_replace(root / "schema/group-working-set-v1.json", {"version": 1, "root": str(root), "state": "active"})
    atomic_replace(root / "indexes/group-working-set/initialized-v1.json", {"version": 1})
    atomic_replace(root / "schema/attempt-log-enrollment.json", {"project_id": identity["project_id"]})
    pin.unlink()
    path = cfg.shared_root / "schema/version.json"
    schema = read_json(path)
    caps = sorted(SUPPORTED_REQUIRED_CAPABILITIES)
    schema["schema"].update(
        version=6,
        minimum_reader_version=6,
        required_capabilities=caps,
        writer_capabilities=["ready-v1", "ready-v2"],
    )
    atomic_replace(path, schema)
    base = dict(
        schema["schema"],
        writer_capabilities=["ready-v1"],
        required_capabilities=["cpu-lane-v1", "group-ready-members-v1", "task-dependencies-v1"],
    )
    digest = hashlib.sha256(json.dumps({"schema": base}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    atomic_replace(
        shared_paths(cfg.shared_root)["upgrade"] / "protocol-manifest.json",
        {
            "upgrade_protocol_manifest": {
                "version": 1,
                "capability": "upgrade-journal-v1",
                "source_protocol": "schema-6",
                "protocol": "metadata:upgrade-journal-v1",
                "target_protocol": "metadata:upgrade-journal-v1",
                "schema_digest": digest,
            }
        },
    )
    return cfg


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


def test_admin_migrate_bypasses_format7_handles_blocker_apply_and_interrupted_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    cfg = _make_schema6_project(tmp_path, monkeypatch)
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
    cfg = _make_schema6_project(tmp_path, monkeypatch)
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
            "group_ready_members_upgrade",
            "operations",
            "tasks",
            "attempts",
            "claims",
            "progress",
        ):
            assert checks[key]["status"] == "blocked", checks[key]
        assert checks["membership"]["status"] == "not_checked"
        observation = checks["local_drain"]["details"]["observation"]
        assert observation["counts"]["cpu_active"] == 7 and len(observation["examples"]["cpu_active"]) == 5
        assert (
            f"qexp --project {cfg.project_root} admin migrate schema6 status --group-ready-members"
            in checks["group_ready_members_upgrade"]["reason"]
        )
        assert "session-1" in checks["group_ready_members_upgrade"]["reason"]
        assert "membership_uncertified" in checks["operations"]["reason"]
        assert "initial inventory" in log
        assert _snapshot(root, runtime) == before


def test_unexpected_work_directory_blocks_preview_and_apply(tmp_path, monkeypatch, capsys):
    cfg = _make_schema6_project(tmp_path, monkeypatch)
    directory = cfg.shared_root / "upgrades/task-id-v140"
    directory.mkdir(parents=True)
    before = _snapshot(cfg.shared_root)
    for apply in (True, False):
        code, payload, _ = _migration_cli(cfg, tmp_path / "local-machine", capsys, apply=apply)
        assert code == 1 and str(directory) in payload["blocker"]
        assert _snapshot(cfg.shared_root) == before


def test_verified_rebuild_phase_survives_local_blocker(tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp import task_id_migration as migration

    cfg = _make_schema6_project(tmp_path, monkeypatch)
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

    cfg = _make_schema6_project(tmp_path, monkeypatch)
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

    cfg = _make_schema6_project(tmp_path, monkeypatch)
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
