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
