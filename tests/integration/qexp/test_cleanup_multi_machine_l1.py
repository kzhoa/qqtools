"""Card C5 L1 rolling-upgrade and concurrency integration tests for multi-machine cleanup."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import doctor, init_shared_root
from qqtools.plugins.qexp.agent import diagnostics
from qqtools.plugins.qexp.commands import cleanup as cli_cleanup
from qqtools.plugins.qexp.layout import RootConfig
from qqtools.plugins.qexp.models import AttemptRecord, TaskRecord, TaskSpec
from qqtools.plugins.qexp.runtime import (
    cleanup_maintenance,
    maintenance_full_audit,
    maintenance_outbox,
    maintenance_service,
)
from qqtools.plugins.qexp.runtime.operation_store import active_operation_path, archived_operation_path
from qqtools.plugins.qexp.runtime.paths import (
    attempt_path,
    group_path,
    local_paths,
    machine_project_paths,
    shared_paths,
    task_path,
)
from qqtools.plugins.qexp.runtime.project_activation import read_project_id
from qqtools.plugins.qexp.runtime.records import RECORD_SCHEMA_VERSION, _meta, utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task


def _make_project(
    tmp_path: Path, *, machines: tuple[str, ...] = ("g1", "g2")
) -> tuple[RootConfig, dict[str, RootConfig]]:
    primary = init_shared_root(tmp_path / ".qexp", machines[0], runtime_root=tmp_path / f"rt-{machines[0]}")
    configs: dict[str, RootConfig] = {machines[0]: primary}
    for name in machines[1:]:
        rt = tmp_path / f"rt-{name}"
        rt.mkdir(parents=True, exist_ok=True)
        cfg = replace(primary, machine_name=name, runtime_root=rt)
        configs[name] = cfg
        peer_dir = shared_paths(primary.shared_root)["machines"] / name
        peer_dir.mkdir(parents=True, exist_ok=True)
        atomic_replace(
            peer_dir / "registration.json",
            {
                "meta": {"schema_version": RECORD_SCHEMA_VERSION, "revision": 1, "updated_at": utc_now()},
                "machine": {
                    "machine_name": name,
                    "status": "active",
                    "runtime_root": str(rt),
                    "last_heartbeat_at": utc_now(),
                },
            },
        )
    return primary, configs


def _register_terminal_task_and_cleanup(
    cfg: RootConfig,
    *,
    task_id: str,
    operation_id: str,
    required_machines: list[str],
    acknowledgements: dict[str, Any] | None = None,
    pending_machines: list[str] | None = None,
    state: str = "waiting_ack",
    group_name: str | None = None,
    attempt_number: int | None = None,
    attempt_machine: str | None = None,
    group_discovery_outcome: dict[str, Any] | None = None,
    enqueue_outbox: bool = True,
    cursor: dict[str, Any] | None = None,
) -> tuple[TaskRecord, Path]:
    now = utc_now()
    acks = dict(acknowledgements or {})
    pending = list(pending_machines) if pending_machines is not None else sorted(set(required_machines) - set(acks))
    task = TaskRecord.new_ranked(
        task_id=task_id,
        machine=cfg.machine_name,
        name=f"task-{task_id}",
        spec=TaskSpec(
            command=["python", "-c", "pass"],
            working_directory=str(cfg.shared_root.parent),
            requested_gpus=1,
        ),
        queue_rank=1,
        group_name=group_name,
    )
    task.state["projection"] = "failed"
    task.control["cleanup_operation_id"] = operation_id
    task.control["cleanup_state"] = state
    if attempt_number is not None:
        task.attempt_control["current_attempt_number"] = attempt_number
    save_task(cfg, task)
    from qqtools.plugins.qexp.runtime.dependency_projection import (
        initialize_empty_projection,
        projection_mutation,
        synchronize_task_edges,
    )

    try:
        with projection_mutation(cfg):
            synchronize_task_edges(cfg, None, task)
    except Exception:
        initialize_empty_projection(cfg)
        with projection_mutation(cfg):
            synchronize_task_edges(cfg, None, task)

    if attempt_number is not None:
        attempt = AttemptRecord(
            attempt_id=f"{task_id}-attempt-{attempt_number}",
            task_id=task_id,
            attempt_number=attempt_number,
            phase="failed",
            machine_name=attempt_machine or required_machines[-1],
            assigned_gpus=[],
            reservation_id=f"res-{task_id}-{attempt_number}",
            current_fencing_token=1,
            token_history=[1],
            lease={},
            authority_mode=None,
            authorization={},
            process={},
            termination={"reason": "failed"},
            timestamps={"created_at": now, "ended_at": now},
            result={"exit_code": 1},
            meta=_meta(attempt_machine or required_machines[-1], created_at=now),
        )
        a_path = attempt_path(cfg.shared_root, task_id, attempt_number)
        a_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_replace(a_path, attempt.to_dict())

    cleanup_body: dict[str, Any] = {
        "operation_id": operation_id,
        "task_id": task_id,
        "state": state,
        "terminal_state": "failed",
        "required_machines": list(required_machines),
        "acknowledgements": acks,
        "pending_machines": pending,
        "group_name": group_name,
    }
    if group_discovery_outcome is not None:
        cleanup_body["group_discovery_outcome"] = group_discovery_outcome

    op_path = active_operation_path(cfg, "cleanup", task_id)
    op_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        op_path,
        {
            "meta": _meta(cfg.machine_name, created_at=now),
            "cleanup": cleanup_body,
        },
    )
    if enqueue_outbox:
        desc_cursor = dict(cursor or {"operation_id": operation_id, "stage": "await_ack", "offset": 0})
        desc_cursor.setdefault("operation_key", task_id)
        desc_cursor.setdefault("operation_id", operation_id)
        desc = maintenance_outbox.prepare_work(
            cfg,
            kind="cleanup",
            target_id=operation_id,
            work_generation=operation_id,
            cursor=desc_cursor,
        )
        maintenance_outbox.activate_work(cfg, desc)
    return task, op_path


def _populate_v3_contexts(
    runtime_root: Path,
    count: int,
    *,
    matching_at: int | None = None,
    task_id: str = "t-match",
    attempt_id: str = "t-match-attempt-1",
) -> None:
    ctx_dir = runtime_root / "progress-v3-contexts"
    ctx_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        if matching_at is not None and i == matching_at:
            atomic_replace(ctx_dir / f"{attempt_id}.json", {"task_id": task_id, "attempt_id": attempt_id})
        else:
            other_id = f"unrelated-{i:03d}-attempt-1"
            atomic_replace(ctx_dir / f"{other_id}.json", {"task_id": f"unrelated-{i:03d}", "attempt_id": other_id})


def _local_identity(cfg: RootConfig, *, runtime_id: str = "rt-1", generation: str = "gen-1") -> dict[str, Any]:
    return {"machine_name": cfg.machine_name, "runtime_id": runtime_id, "registration_generation": generation}


def _write_orphan_handoff_cursor(
    cfg: RootConfig,
    *,
    operation_id: str,
    task_id: str,
    attempt_id: str,
    identity: dict[str, Any] | None = None,
) -> dict[str, Path]:
    id_doc = {
        **(identity or _local_identity(cfg)),
        "machine_name": cfg.machine_name,
        "runtime_root": str(cfg.runtime_root),
    }
    mailbox_dir = cfg.runtime_root / "progress" / attempt_id
    mailbox_dir.mkdir(parents=True, exist_ok=True)
    crash_tmp = mailbox_dir / ".entry.tmp.123"
    normal_entry = mailbox_dir / "event-001.json"
    crash_tmp.write_text("{partial", encoding="utf-8")
    normal_entry.write_text('{"ok": true}', encoding="utf-8")
    observed_file = cfg.runtime_root / "progress-v3-observed" / f"{attempt_id}.json"
    observed_file.parent.mkdir(parents=True, exist_ok=True)
    observed_file.write_text('{"observed": true}', encoding="utf-8")

    cursor_path = local_paths(cfg.runtime_root)["maintenance_cursors"] / f"cleanup-local-{operation_id}.json"
    cursor_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        cursor_path,
        {
            "format": "qexp-cleanup-local-cursor-v1",
            "operation_id": operation_id,
            "task_id": task_id,
            "identity": id_doc,
            "cursor": {"operation_id": operation_id, "stage": "local_progress_artifacts", "offset": 0},
            "active_handoff": {
                "kind": "progress_artifacts",
                "attempt_id": attempt_id,
                "version": 2,
                "extended_progress_version": 3,
                "context_unlinked": True,
                "artifact_index": 1,
                "mailbox_offset": 0,
                "mailbox_dir_stamp": None,
                "mailbox_saw_unlink": False,
            },
        },
    )
    return {
        "cursor": cursor_path,
        "mailbox_dir": mailbox_dir,
        "crash_tmp": crash_tmp,
        "normal_entry": normal_entry,
        "observed": observed_file,
    }


def _eligibility_path(cfg: RootConfig) -> Path:
    return local_paths(cfg.runtime_root)["maintenance_cursors"] / (
        f"outbox-eligibility-{maintenance_service._project_key(cfg)}.json"
    )


def _create_group_doc(cfg: RootConfig, group_name: str, task_id: str) -> Path:
    g_path = group_path(cfg.shared_root, group_name)
    g_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        g_path,
        {
            "meta": _meta(cfg.machine_name, created_at=utc_now()),
            "group": {
                "group_name": group_name,
                "state": "active",
                "tasks": [task_id],
            },
        },
    )
    return g_path


# ---------------------------------------------------------------------------
# (1) Full 2-machine healthy task cleanup (no backoff poisoning, rev <= 6,
#     0 update_work writes on already-running progress_scope="local" slices)
# ---------------------------------------------------------------------------


def test_l1_two_machine_healthy_cleanup_low_revision_and_zero_local_update_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, cfgs = _make_project(tmp_path, machines=("g1", "g2"))
    g2 = cfgs["g2"]
    task_id, op_id = "task-l1-2m", "op-l1-2m"
    _register_terminal_task_and_cleanup(
        g1,
        task_id=task_id,
        operation_id=op_id,
        required_machines=["g1", "g2"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        attempt_number=1,
        attempt_machine="g2",
    )
    # Force multi-slice local orphan discovery on g2 before local ack.
    _populate_v3_contexts(g2.runtime_root, 40, matching_at=39, task_id=task_id, attempt_id=f"{task_id}-attempt-1")

    desc_before = maintenance_outbox.read_work(g1, kind="cleanup", target_id=op_id, work_generation=op_id)
    id_g1 = _local_identity(g1, runtime_id="rt-g1", generation="gen-1")
    id_g2 = _local_identity(g2, runtime_id="rt-g2", generation="gen-1")

    # g1 is already acked: must NOT poison shared descriptor retry_count / due_at.
    res_g1 = maintenance_service.advance_maintenance_work(
        g1, reservation_runtime_root=g1.runtime_root, max_scan=1, local_identity=id_g1
    )
    assert res_g1["maintenance_state"] == "waiting"
    desc_after_g1 = maintenance_outbox.read_work(g1, kind="cleanup", target_id=op_id, work_generation=op_id)
    assert desc_after_g1["retry_count"] == desc_before["retry_count"]
    assert desc_after_g1["due_at"] == desc_before["due_at"]

    # Track update_work calls while g2 drives local slices to completion.
    update_calls: list[dict[str, Any]] = []
    real_update = maintenance_outbox.update_work

    def _spy_update(*args: Any, **kwargs: Any) -> Any:
        # Snapshot the descriptor state BEFORE this update_work call runs.
        prev = maintenance_outbox.read_work(g2, kind="cleanup", target_id=op_id, work_generation=op_id)
        update_calls.append({"prev_state": prev["state"], "kwargs": dict(kwargs)})
        return real_update(*args, **kwargs)

    monkeypatch.setattr(maintenance_service, "update_work", _spy_update)

    for _ in range(30):
        res = maintenance_service.advance_maintenance_work(
            g2, reservation_runtime_root=g2.runtime_root, max_scan=1, local_identity=id_g2
        )
        if archived_operation_path(g2, "cleanup", task_id).exists():
            break
        assert res["maintenance_state"] != "intervention", res

    archived = archived_operation_path(g2, "cleanup", task_id)
    assert archived.exists(), "cleanup operation was not archived"
    archived_doc = read_json(archived)
    assert archived_doc["cleanup"]["state"] == "completed"
    assert archived_doc["meta"]["revision"] <= 6

    # Ensure zero update_work calls were made while the descriptor was already running
    # on a pure progress_scope="local" slice (shared finalization stage transitions
    # such as dependency_scan / claim_archives / attempts_delete / task_delete are expected).
    local_update_calls = [
        c for c in update_calls if c["prev_state"] == "running" and c["kwargs"].get("state") == "running"
    ]
    assert all(c["kwargs"].get("cursor", {}).get("child", {}).get("stage") != "local" for c in local_update_calls)


# ---------------------------------------------------------------------------
# (2) Real v1.4.10 mixed-version interop
# ---------------------------------------------------------------------------


def test_l1_v1410_interop_preserves_other_peer_and_adopts_own_machine_scope(tmp_path: Path) -> None:
    g1, cfgs = _make_project(tmp_path, machines=("g1", "g2", "g3"))
    g2 = cfgs["g2"]

    # Case A: legacy v1.4.10 machine_scope belongs to another still-pending peer g3.
    peer_cursor = {
        "operation_id": "op-legacy-peer",
        "stage": "local_progress_artifacts",
        "offset": 12,
        "machine_scope": {"machine_name": "g3", "runtime_root": str(cfgs["g3"].runtime_root)},
    }
    _register_terminal_task_and_cleanup(
        g1,
        task_id="task-legacy-peer",
        operation_id="op-legacy-peer",
        required_machines=["g1", "g2", "g3"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        cursor=peer_cursor,
    )
    _populate_v3_contexts(g2.runtime_root, 5)

    out = cleanup_maintenance.advance_cleanup_maintenance_step(
        g2,
        "task-legacy-peer",
        "op-legacy-peer",
        dict(peer_cursor),
        reservation_runtime_root=g2.runtime_root,
        max_local_ops=32,
        local_identity=_local_identity(g2),
    )
    assert out["state"] in {"in_progress", "waiting"}
    assert out["cursor"].get("machine_scope") == peer_cursor["machine_scope"]

    # Case B: legacy v1.4.10 machine_scope belongs to g2 itself -> upgraded g2 adopts it.
    own_cursor = {
        "operation_id": "op-legacy-own",
        "stage": "local_progress_v2",
        "offset": 0,
        "machine_scope": {"machine_name": "g2", "runtime_root": str(g2.runtime_root)},
    }
    _register_terminal_task_and_cleanup(
        g1,
        task_id="task-legacy-own",
        operation_id="op-legacy-own",
        required_machines=["g1", "g2"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        cursor=own_cursor,
    )
    out_own = cleanup_maintenance.advance_cleanup_maintenance_step(
        g2,
        "task-legacy-own",
        "op-legacy-own",
        dict(own_cursor),
        reservation_runtime_root=g2.runtime_root,
        max_local_ops=32,
        local_identity=_local_identity(g2),
    )
    assert out_own["state"] in {"in_progress", "waiting", "completed"}
    assert "machine_scope" not in (out_own.get("cursor") or {})


def test_l1_mid_orphan_handoff_downgrade_sweep_drains_before_unlink(tmp_path: Path) -> None:
    g1, cfgs = _make_project(tmp_path, machines=("g1", "g2"))
    g2 = cfgs["g2"]
    task_id, op_id, attempt_id = "task-dg-sweep", "op-dg-sweep", "task-dg-sweep-attempt-1"

    # Simulate v1.4.10 acknowledging & archiving the cleanup without seeing cleanup-local-*.json.
    archived_path = archived_operation_path(g1, "cleanup", task_id)
    archived_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        archived_path,
        {
            "meta": _meta("g1", created_at=utc_now()),
            "cleanup": {
                "operation_id": op_id,
                "task_id": task_id,
                "state": "completed",
                "terminal_state": "failed",
                "required_machines": ["g1", "g2"],
                "acknowledgements": {
                    "g1": {"acknowledged_at": utc_now(), "removed": []},
                    "g2": {"acknowledged_at": utc_now(), "removed": []},
                },
                "pending_machines": [],
            },
        },
    )

    id_g2 = _local_identity(g2, runtime_id="rt-g2", generation="gen-1")
    files = _write_orphan_handoff_cursor(g2, operation_id=op_id, task_id=task_id, attempt_id=attempt_id, identity=id_g2)

    # Patched advance_maintenance_work opportunistic sweep must drain residual mailbox
    # children (incl. crash tmp) + rmdir + observed BEFORE unlinking cursor.
    for _ in range(10):
        maintenance_service.advance_maintenance_work(
            g2, reservation_runtime_root=g2.runtime_root, max_scan=1, local_identity=id_g2
        )
        if not files["cursor"].exists():
            break

    assert not files["crash_tmp"].exists()
    assert not files["normal_entry"].exists()
    assert not files["mailbox_dir"].exists()
    assert not files["observed"].exists()
    assert not files["cursor"].exists()


def test_l1_mid_orphan_handoff_downgrade_cli_drains_before_unlink(tmp_path: Path) -> None:
    g1, cfgs = _make_project(tmp_path, machines=("g1", "g2"))
    g2 = cfgs["g2"]
    task_id, op_id, attempt_id = "task-dg-cli", "op-dg-cli", "task-dg-cli-attempt-1"

    # Active operation already has g2 acknowledged by v1.4.10.
    _register_terminal_task_and_cleanup(
        g1,
        task_id=task_id,
        operation_id=op_id,
        required_machines=["g1", "g2"],
        acknowledgements={
            "g1": {"acknowledged_at": utc_now(), "removed": []},
            "g2": {"acknowledged_at": utc_now(), "removed": []},
        },
        pending_machines=[],
        enqueue_outbox=False,
    )
    files = _write_orphan_handoff_cursor(
        g2,
        operation_id=op_id,
        task_id=task_id,
        attempt_id=attempt_id,
        identity=_local_identity(g2, runtime_id="rt-g2", generation="gen-1"),
    )

    cli_cleanup.clean(g2, task_id=task_id, reservation_runtime_root=g2.runtime_root)

    assert not files["crash_tmp"].exists()
    assert not files["normal_entry"].exists()
    assert not files["mailbox_dir"].exists()
    assert not files["observed"].exists()
    assert not files["cursor"].exists()


# ---------------------------------------------------------------------------
# (3) Live multi-slice cursor protection
# ---------------------------------------------------------------------------


def test_l1_live_multi_slice_cursor_not_unlinked_by_opportunistic_sweep(tmp_path: Path) -> None:
    g1, cfgs = _make_project(tmp_path, machines=("g1", "g2"))
    g2 = cfgs["g2"]
    task_id, op_id = "task-live-cur", "op-live-cur"
    _register_terminal_task_and_cleanup(
        g1,
        task_id=task_id,
        operation_id=op_id,
        required_machines=["g1", "g2"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
    )
    # 70 unrelated contexts forces multiple local slices before g2 acknowledges.
    _populate_v3_contexts(g2.runtime_root, 70)
    id_g2 = _local_identity(g2, runtime_id="rt-g2", generation="gen-1")
    cursor_path = local_paths(g2.runtime_root)["maintenance_cursors"] / f"cleanup-local-{op_id}.json"

    res1 = maintenance_service.advance_maintenance_work(
        g2, reservation_runtime_root=g2.runtime_root, max_scan=1, local_identity=id_g2
    )
    assert res1["maintenance_state"] == "running"
    assert cursor_path.exists()
    before_cursor = read_json(cursor_path)

    # Next turn runs _sweep_one_stale_cleanup_cursor() before advancing the task.
    assert maintenance_service._sweep_one_stale_cleanup_cursor(g2, id_g2) is False
    assert cursor_path.exists()
    assert read_json(cursor_path)["operation_id"] == before_cursor["operation_id"]

    res2 = maintenance_service.advance_maintenance_work(
        g2, reservation_runtime_root=g2.runtime_root, max_scan=1, local_identity=id_g2
    )
    assert res2["maintenance_state"] in {"running", "waiting", "completed"}
    assert cursor_path.exists()


# ---------------------------------------------------------------------------
# (4) Fresh-process persistence & registration replacement
# ---------------------------------------------------------------------------


def test_l1_eligibility_persists_across_invocations_and_resets_on_registration_change(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    _register_terminal_task_and_cleanup(
        g1,
        task_id="task-persist",
        operation_id="op-persist",
        required_machines=["g1", "g2"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
    )
    id_gen1 = _local_identity(g1, runtime_id="rt-1", generation="gen-1")
    id_gen2 = _local_identity(g1, runtime_id="rt-1", generation="gen-2")

    # Fresh invocation under gen-1 creates durable eligibility + local_order + merge_seq.
    maintenance_service.advance_maintenance_work(
        g1, reservation_runtime_root=g1.runtime_root, max_scan=1, local_identity=id_gen1
    )
    elig_path = _eligibility_path(g1)
    assert elig_path.exists()
    saved = read_json(elig_path)
    assert saved["identity"]["registration_generation"] == "gen-1"
    assert saved["merge_seq"] >= 1
    assert saved["entries"]
    assert saved["local_order"]

    # Second fresh invocation with identical identity reads and preserves the store.
    snap = maintenance_service._snapshot_eligibility(g1, maintenance_service._eligibility_identity(g1, id_gen1))
    assert snap["merge_seq"] == saved["merge_seq"]
    assert snap["entries"] == saved["entries"]
    assert snap["local_order"] == saved["local_order"]

    # Place a durable active_handoff cursor with same (machine_name, runtime_root) but gen-1.
    handoff_files = _write_orphan_handoff_cursor(
        g1, operation_id="op-persist", task_id="task-persist", attempt_id="task-persist-attempt-1", identity=id_gen1
    )

    # Registration replacement (gen-2) resets eligibility cleanly.
    snap_gen2 = maintenance_service._snapshot_eligibility(g1, maintenance_service._eligibility_identity(g1, id_gen2))
    assert snap_gen2["merge_seq"] == 0
    assert snap_gen2["entries"] == {}
    assert snap_gen2["local_order"] == []

    # Same (machine_name, runtime_root) preserves and can drain active_handoff across gen-2.
    loaded, err, existed = cleanup_maintenance._load_local_cursor(
        g1, "op-persist", cleanup_maintenance.build_local_identity(g1, id_gen2)
    )
    assert existed is True
    assert err is None
    assert loaded is not None and loaded.get("active_handoff") is not None
    assert handoff_files["cursor"].exists()


# ---------------------------------------------------------------------------
# (5) Concurrent same-key eligibility merge vs. clearing/pruning
# ---------------------------------------------------------------------------


def test_l1_eligibility_retains_empty_file_and_rejects_stale_absent_key_write(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    expected = maintenance_service._eligibility_identity(g1, _local_identity(g1, runtime_id="rt-1", generation="gen-1"))
    elig_path = _eligibility_path(g1)
    key = "proj:cleanup:task-k:op-k"

    initial_snap = maintenance_service._snapshot_eligibility(g1, expected)
    entry = {
        "revisit_at": (datetime.now(timezone.utc) + timedelta(seconds=15)).isoformat(),
        "scope": "peer_local",
        "reason": "peer_local",
        "kind": "cleanup",
        "target_id": "task-k",
        "work_generation": "op-k",
        "phase": "await_ack",
        "observed_progress_revision": 1,
        "pending_operation_id": "op-k",
        "observed_cleanup_revision": 1,
        "updated_at": utc_now(),
    }
    maintenance_service._merge_eligibility(g1, expected, initial_snap, set_entry=(key, entry))
    assert read_json(elig_path)["merge_seq"] == 1
    assert key in read_json(elig_path)["entries"]

    # Worker A snapshots while key is present; Worker B clears key concurrently.
    snap_a = maintenance_service._snapshot_eligibility(g1, expected)
    snap_b = maintenance_service._snapshot_eligibility(g1, expected)
    maintenance_service._merge_eligibility(g1, expected, snap_b, clear_key=(key, 2, 2))

    # Eligibility file MUST be retained (not unlinked) when entries becomes empty.
    assert elig_path.exists()
    after_clear = read_json(elig_path)
    assert after_clear["entries"] == {}
    assert after_clear["merge_seq"] == 2

    # Conservative rejection: Worker A has stale snap_seq (1 != 2) and key is absent -> discard!
    stale_entry = {**entry, "scope": "local_blocker", "reason": "writer_capture_pending"}
    maintenance_service._merge_eligibility(g1, expected, snap_a, set_entry=(key, stale_entry))
    after_stale = read_json(elig_path)
    assert after_stale["entries"] == {}
    assert after_stale["merge_seq"] == 2


# ---------------------------------------------------------------------------
# (6) Sibling runnable slot immediate progress (more=True, no 15s sleep)
# ---------------------------------------------------------------------------


def test_l1_sibling_runnable_slot_advances_immediately_after_peer_local(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    # Slot 1: g1 already acked -> peer_local (15s revisit).
    _register_terminal_task_and_cleanup(
        g1,
        task_id="task-slot-1",
        operation_id="op-slot-1",
        required_machines=["g1", "g2"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
    )
    # Slot 2: g1 is pending -> eligible and due now!
    _register_terminal_task_and_cleanup(
        g1,
        task_id="task-slot-2",
        operation_id="op-slot-2",
        required_machines=["g1", "g2"],
        acknowledgements={},
    )
    id_g1 = _local_identity(g1, runtime_id="rt-g1", generation="gen-1")

    res1 = maintenance_service.advance_maintenance_work(
        g1, reservation_runtime_root=g1.runtime_root, max_scan=1, local_identity=id_g1
    )
    assert res1["maintenance_state"] == "waiting"
    assert res1["more"] is True

    # Immediate next turn must select Slot 2 and advance it without waiting 15s.
    res2 = maintenance_service.advance_maintenance_work(
        g1, reservation_runtime_root=g1.runtime_root, max_scan=1, local_identity=id_g1
    )
    assert res2["maintenance_state"] in {"running", "waiting", "completed"}
    op2 = read_json(active_operation_path(g1, "cleanup", "task-slot-2"))
    assert "g1" in op2["cleanup"]["acknowledgements"]


# ---------------------------------------------------------------------------
# (7) Concurrent full_audit + CLI-between-snapshot-stages monotonic snapshot
#     and admin repair --max-work-items 1 single-item bound
# ---------------------------------------------------------------------------


def test_l1_monotonic_group_discovery_snapshot_across_audit_and_cli(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    task_id, op_id, group_name = "task-mono", "op-mono", "grp-mono"
    _create_group_doc(g1, group_name, task_id)
    _, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id=task_id,
        operation_id=op_id,
        required_machines=["g1"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        pending_machines=[],
        group_name=group_name,
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )

    # Stage 1: maintenance finalization runs group_snapshot_task (attempt is initially None).
    operation = read_json(op_path)
    cursor: dict[str, Any] = {"operation_id": op_id, "stage": "group_snapshot_task", "offset": 0}
    step1 = cleanup_maintenance._advance_cleanup_finalization_step(g1, op_path, operation, operation["cleanup"], cursor)
    assert step1["state"] == "in_progress"
    assert step1["cursor"]["stage"] == "group_snapshot_attempt"
    atomic_replace(op_path, operation)
    after_task_snap = read_json(op_path)["cleanup"]["group_discovery_outcome"]
    assert after_task_snap["attempt"] is None

    # Stage 2: CLI _finalize_cleanup_operation runs between snapshot stages and MUST
    # complete the missing Attempt discovery snapshot before deleting attempts_dir.
    cleanup_maintenance._finalize_cleanup_operation(g1, read_json(op_path))
    archived = archived_operation_path(g1, "cleanup", task_id)
    assert archived.exists()
    captured = read_json(archived)["cleanup"]["group_discovery_outcome"]
    assert captured["attempt"] is not None

    # Re-running group_snapshot_task against an already-captured non-null attempt MUST NOT overwrite it.
    op_copy = read_json(archived)
    op_copy["cleanup"]["state"] = "waiting_ack"
    op_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(op_path, op_copy)
    # Restore task minimally so snapshot call can execute cleanly.
    task_file = task_path(g1.shared_root, task_id)
    assert not task_file.exists()
    t = TaskRecord.new_ranked(
        task_id=task_id,
        machine="g1",
        name="t",
        spec=TaskSpec(
            command=["python", "-c", "pass"],
            working_directory=str(g1.shared_root.parent),
            requested_gpus=1,
        ),
        queue_rank=1,
        group_name=group_name,
    )
    t.state["projection"] = "failed"
    t.control["cleanup_operation_id"] = op_id
    save_task(g1, t)
    cleanup_maintenance._advance_cleanup_finalization_step(
        g1, op_path, op_copy, op_copy["cleanup"], {"operation_id": op_id, "stage": "group_snapshot_task", "offset": 0}
    )
    atomic_replace(op_path, op_copy)
    assert read_json(op_path)["cleanup"]["group_discovery_outcome"]["attempt"] == captured["attempt"]


def test_l1_full_audit_max_work_items_one_bound(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    _register_terminal_task_and_cleanup(
        g1,
        task_id="task-audit-1",
        operation_id="op-audit-1",
        required_machines=["g1", "g2"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        enqueue_outbox=False,
    )
    result = maintenance_full_audit.advance_full_audit(
        g1,
        reservation_runtime_root=g1.runtime_root,
        max_work_items=1,
        local_identity=_local_identity(g1, runtime_id="rt-g1", generation="gen-1"),
    )
    assert result["budget"]["semantic_items_consumed"] <= 1
    assert result["budget"]["semantic_items_remaining"] == 0


# ---------------------------------------------------------------------------
# (8) diagnostics.publish_project_maintenance_blockers()
# ---------------------------------------------------------------------------


def test_l1_diagnostics_renders_local_blocker_invalidates_stale_audit_and_preserves_intervention(
    tmp_path: Path,
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    project_id = read_project_id(g1.shared_root)
    proj_rt = machine_project_paths(g1.runtime_root, project_id)["root"]
    proj_rt.mkdir(parents=True, exist_ok=True)
    id_g1 = _local_identity(g1, runtime_id="rt-g1", generation="gen-1")
    project_key = maintenance_service._project_key(g1)
    elig_path = proj_rt / "maintenance-cursors" / f"outbox-eligibility-{project_key}.json"
    elig_path.parent.mkdir(parents=True, exist_ok=True)

    # Create cleanup op at rev 1 (for active local_blocker) and rev 1 (for stale full_audit).
    _, op_active = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-blk-1",
        operation_id="op-blk-1",
        required_machines=["g1", "g2"],
        acknowledgements={},
        enqueue_outbox=False,
    )
    _, op_audit = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-blk-2",
        operation_id="op-blk-2",
        required_machines=["g1", "g2"],
        acknowledgements={},
        enqueue_outbox=False,
    )
    rev1 = read_json(op_active)["meta"]["revision"]
    rev2 = read_json(op_audit)["meta"]["revision"]

    # Create a terminal intervention descriptor with matching dedup key for task-blk-3.
    int_desc = maintenance_outbox.prepare_work(
        g1,
        kind="cleanup",
        target_id="task-blk-3",
        work_generation="op-blk-3",
        cursor={"operation_id": "op-blk-3", "stage": "await_ack", "offset": 0},
    )
    maintenance_outbox.activate_work(g1, int_desc)
    loaded_int = maintenance_outbox.read_work(g1, kind="cleanup", target_id="task-blk-3", work_generation="op-blk-3")
    maintenance_outbox.retire_work(
        g1,
        kind="cleanup",
        target_id="task-blk-3",
        work_generation="op-blk-3",
        state="intervention",
        proof={"code": "cleanup_local_cursor_corrupt", "detail": "corrupt"},
        expected_revision=loaded_int["progress_revision"],
    )

    now = utc_now()
    later = (datetime.now(timezone.utc) + timedelta(seconds=5)).isoformat()
    atomic_replace(
        elig_path,
        {
            "format": "outbox-eligibility-v1",
            "identity": dict(id_g1),
            "merge_seq": 1,
            "local_order": [],
            "entries": {
                "k1": {
                    "revisit_at": later,
                    "scope": "local_blocker",
                    "reason": "writer_capture_pending",
                    "kind": "cleanup",
                    "target_id": "task-blk-1",
                    "work_generation": "op-blk-1",
                    "phase": "await_ack",
                    "observed_progress_revision": 1,
                    "pending_operation_id": "op-blk-1",
                    "pending_task_id": "task-blk-1",
                    "observed_cleanup_revision": rev1,
                    "updated_at": now,
                },
                "k2": {
                    "revisit_at": later,
                    "scope": "local_blocker",
                    "reason": "writer_capture_pending",
                    "kind": "full_audit",
                    "target_id": "task-blk-2",
                    "work_generation": "audit-gen-1",
                    "phase": "cleanup",
                    "observed_progress_revision": 1,
                    "pending_operation_id": "op-blk-2",
                    "pending_task_id": "task-blk-2",
                    "observed_cleanup_revision": rev2,
                    "updated_at": now,
                },
                "k3": {
                    "revisit_at": later,
                    "scope": "local_blocker",
                    "reason": "writer_capture_pending",
                    "kind": "cleanup",
                    "target_id": "task-blk-3",
                    "work_generation": "op-blk-3",
                    "phase": "await_ack",
                    "observed_progress_revision": 1,
                    "pending_operation_id": "op-blk-3",
                    "pending_task_id": "task-blk-3",
                    "observed_cleanup_revision": 1,
                    "updated_at": now,
                },
            },
        },
    )

    snap1 = diagnostics.publish_project_maintenance_blockers(
        g1.runtime_root, project_id, g1.shared_root, local_identity=id_g1
    )
    by_target = {item["target_id"]: item for item in snap1["items"]}
    assert by_target["task-blk-1"]["wait_scope"] == "local_blocker"
    assert by_target["task-blk-1"]["reason"] == "writer_capture_pending"
    assert by_target["task-blk-2"]["wait_scope"] == "local_blocker"
    assert by_target["task-blk-3"]["state"] == "intervention"

    # CLI advances op-blk-2 revision -> stale full_audit local_blocker must be invalidated.
    doc2 = read_json(op_audit)
    doc2["meta"]["revision"] = rev2 + 1
    atomic_replace(op_audit, doc2)

    snap2 = diagnostics.publish_project_maintenance_blockers(
        g1.runtime_root, project_id, g1.shared_root, local_identity=id_g1
    )
    targets2 = {item["target_id"] for item in snap2["items"]}
    assert "task-blk-1" in targets2
    assert "task-blk-2" not in targets2
    assert "task-blk-3" in targets2

    # Ensure task-blk-1 still exists cleanly in active ops before test teardown.
    assert load_task(g1, "task-blk-1") is not None


# ---------------------------------------------------------------------------
# Strengthened Card C5 / Astra §6 & §7 tests
# ---------------------------------------------------------------------------


def _v1410_cleanup_source() -> str | None:
    if shutil.which("git") is None:
        return None
    proc = subprocess.run(
        ["git", "show", "560586cf:src/qqtools/plugins/qexp/runtime/cleanup_maintenance.py"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout if proc.returncode == 0 and proc.stdout else None


def test_l1_v1410_receipt_child_adoption_and_witness_recovery(tmp_path: Path) -> None:
    v1410_src = _v1410_cleanup_source()
    if v1410_src is not None:
        # Confirm real v1.4.10 source exhibits the exact mixed-version behaviors tested below.
        assert 'cleanup["group_discovery_outcome"] = {"task": task.to_dict(), "attempt": None}' in v1410_src
        assert '"machine_scope": scope' in v1410_src

    g1, cfgs = _make_project(tmp_path, machines=("g1", "g2"))
    g2 = cfgs["g2"]

    # Part A: Legacy v1.4.10 receipt_child cursor adopted by patched host into active_handoff.
    rc_task, rc_op = "task-rc-adopt", "op-rc-adopt"
    rc_cursor = {
        "operation_id": rc_op,
        "stage": "local_progress_v2",
        "offset": 0,
        "machine_scope": {"machine_name": "g2", "runtime_root": str(g2.runtime_root)},
        "receipt_child": {
            "attempt_id": f"{rc_task}-attempt-1",
            "payload": {"task_id": rc_task, "attempt_number": 1},
        },
    }
    _register_terminal_task_and_cleanup(
        g1,
        task_id=rc_task,
        operation_id=rc_op,
        required_machines=["g1", "g2"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        attempt_number=1,
        attempt_machine="g2",
        cursor=rc_cursor,
    )
    out = cleanup_maintenance.advance_cleanup_maintenance_step(
        g2,
        rc_task,
        rc_op,
        dict(rc_cursor),
        reservation_runtime_root=g2.runtime_root,
        max_local_ops=32,
        local_identity=_local_identity(g2),
    )
    assert out["state"] != "intervention"
    op_after = read_json(active_operation_path(g1, "cleanup", rc_task))
    # Must adopt receipt_child safely (never drop it with premature intervention).
    assert op_after["cleanup"]["operation_id"] == rc_op

    # Part B: Patched host records group_discovery_attempt_witness; v1.4.10 overwrites
    # group_discovery_outcome.attempt = None after attempts_dir is deleted; patched host
    # recovers the missing attempt snapshot from the backup witness.
    w_task, w_op, w_group = "task-witness", "op-witness", "grp-witness"
    _create_group_doc(g1, w_group, w_task)
    _, w_op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id=w_task,
        operation_id=w_op,
        required_machines=["g1"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        pending_machines=[],
        group_name=w_group,
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    op_doc = read_json(w_op_path)
    cleanup_maintenance._advance_cleanup_finalization_step(
        g1, w_op_path, op_doc, op_doc["cleanup"], {"operation_id": w_op, "stage": "group_snapshot_task", "offset": 0}
    )
    cleanup_maintenance._advance_cleanup_finalization_step(
        g1,
        w_op_path,
        op_doc,
        op_doc["cleanup"],
        {"operation_id": w_op, "stage": "group_snapshot_attempt", "offset": 0, "snapshot_attempt_number": 1},
    )
    witness_path = active_operation_path(g1, "cleanup", w_task).parent.parent / "witness" / f"{w_op}.json"
    assert witness_path.exists()
    witness = read_json(witness_path)["attempt"]
    assert witness is not None
    # Simulate v1.4.10 overwriting attempt=None and deleting attempts/<tid>/1.json.
    op_doc["cleanup"]["group_discovery_outcome"]["attempt"] = None
    attempt_path(g1.shared_root, w_task, 1).unlink(missing_ok=True)
    atomic_replace(w_op_path, op_doc)

    reloaded = read_json(w_op_path)
    cleanup_maintenance._advance_cleanup_finalization_step(
        g1,
        w_op_path,
        reloaded,
        reloaded["cleanup"],
        {"operation_id": w_op, "stage": "group_snapshot_attempt", "offset": 0, "snapshot_attempt_number": 1},
    )
    assert reloaded["cleanup"]["group_discovery_outcome"]["attempt"] == witness


def test_l1_downgrade_drain_over_48_mailbox_children_and_archived_cli_task(tmp_path: Path) -> None:
    g1, cfgs = _make_project(tmp_path, machines=("g1", "g2"))
    g2 = cfgs["g2"]
    task_id, op_id, attempt_id = "task-dg-55", "op-dg-55", "task-dg-55-attempt-1"

    archived_path = archived_operation_path(g1, "cleanup", task_id)
    archived_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        archived_path,
        {
            "meta": _meta("g1", created_at=utc_now()),
            "cleanup": {
                "operation_id": op_id,
                "task_id": task_id,
                "state": "completed",
                "terminal_state": "failed",
                "required_machines": ["g1", "g2"],
                "acknowledgements": {
                    "g1": {"acknowledged_at": utc_now(), "removed": []},
                    "g2": {"acknowledged_at": utc_now(), "removed": []},
                },
                "pending_machines": [],
            },
        },
    )
    id_g2 = _local_identity(g2, runtime_id="rt-g2", generation="gen-1")
    files = _write_orphan_handoff_cursor(g2, operation_id=op_id, task_id=task_id, attempt_id=attempt_id, identity=id_g2)
    # Add 55 mailbox entries (> 48/slice cap) to force multi-slice draining.
    for i in range(55):
        (files["mailbox_dir"] / f"extra-{i:03d}.json").write_text('{"x": 1}', encoding="utf-8")

    # First drain pass stays bounded and leaves cursor on disk while more remain.
    step1 = cleanup_maintenance.drain_local_cleanup_handoff(
        g2, op_id, local_identity=id_g2, max_local_ops=32, unlink_cursor=True
    )
    assert step1["state"] == "in_progress"
    assert files["cursor"].exists()

    # Patched targeted CLI `admin clean --task-id <tid>` drains remaining mailbox + observed + cursor
    # even though the cleanup is already archived and Task JSON is deleted.
    cli_cleanup.clean(g2, task_id=task_id, reservation_runtime_root=g2.runtime_root)
    assert not files["mailbox_dir"].exists()
    assert not files["observed"].exists()
    assert not files["cursor"].exists()


def test_l1_eligibility_survives_real_subprocess_recycling_and_concurrent_merge(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    _register_terminal_task_and_cleanup(
        g1,
        task_id="task-subproc",
        operation_id="op-subproc",
        required_machines=["g1", "g2"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
    )
    id_g1 = _local_identity(g1, runtime_id="rt-subproc", generation="gen-1")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[3] / "src")}
    script = (
        "import json, sys; from dataclasses import replace; from pathlib import Path; "
        "from qqtools.plugins.qexp.layout import load_root_config; "
        "from qqtools.plugins.qexp.runtime import maintenance_service; "
        "cfg = replace(load_root_config(Path(sys.argv[1]), 'g1'), runtime_root=Path(sys.argv[2])); "
        "res = maintenance_service.advance_maintenance_work("
        "cfg, reservation_runtime_root=cfg.runtime_root, max_scan=1, "
        "local_identity={'machine_name':'g1','runtime_id':'rt-subproc','registration_generation':'gen-1'}); "
        "print(json.dumps({'state': res['maintenance_state']}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(g1.shared_root), str(g1.runtime_root)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip())["state"] == "waiting"

    elig_path = _eligibility_path(g1)
    saved = read_json(elig_path)
    assert saved["merge_seq"] >= 1
    assert saved["entries"]
    assert saved["local_order"]

    # Absent-key clear_key advances merge_seq even when key is already absent,
    # rejecting a delayed stale insert.
    expected = maintenance_service._eligibility_identity(g1, id_g1)
    snap_stale = maintenance_service._snapshot_eligibility(g1, expected)
    seq_before = snap_stale["merge_seq"]
    maintenance_service._merge_eligibility(g1, expected, snap_stale, clear_key=("absent-key", 1, 1))
    after_clear = read_json(elig_path)
    assert after_clear["merge_seq"] == seq_before + 1

    maintenance_service._merge_eligibility(
        g1,
        expected,
        snap_stale,
        set_entry=(
            "absent-key",
            {
                "revisit_at": (datetime.now(timezone.utc) + timedelta(seconds=15)).isoformat(),
                "scope": "peer_local",
                "reason": "peer_local",
                "kind": "cleanup",
                "target_id": "task-absent",
                "work_generation": "op-absent",
                "phase": "await_ack",
                "observed_progress_revision": 1,
                "updated_at": utc_now(),
            },
        ),
    )
    assert "absent-key" not in read_json(elig_path)["entries"]

    # Concurrent rotate_choice composes onto current["local_order"] even when stale
    # local_order_update is supplied.
    snap_r = maintenance_service._snapshot_eligibility(g1, expected)
    atomic_replace(elig_path, {**read_json(elig_path), "local_order": [[2, "T0"], [3, "T0"], [1, "T0"]]})
    maintenance_service._merge_eligibility(
        g1,
        expected,
        snap_r,
        local_order_update=[[1, "T0"], [2, "T0"], [3, "T0"]],
        rotate_choice=(2, "T1"),
        active_positions={1, 2, 3},
    )
    assert read_json(elig_path)["local_order"] == [[3, "T0"], [1, "T0"], [2, "T1"]]


def test_l1_full_audit_reaches_cleanup_phase_and_yields_peer_local(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    _register_terminal_task_and_cleanup(
        g1,
        task_id="task-audit-cleanup",
        operation_id="op-audit-cleanup",
        required_machines=["g1", "g2"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        enqueue_outbox=False,
    )
    id_g1 = _local_identity(g1, runtime_id="rt-g1", generation="gen-1")
    saw_cleanup_wait = False
    for _ in range(40):
        res = maintenance_full_audit.advance_full_audit(
            g1, reservation_runtime_root=g1.runtime_root, max_work_items=1, local_identity=id_g1
        )
        assert res["budget"]["semantic_items_consumed"] <= 1
        if res.get("wait_scope") == "peer_local" or res.get("phase") == "cleanup":
            saw_cleanup_wait = True
            if res.get("wait_scope") == "peer_local":
                assert res["complete"] is False
                assert res["maintenance_state"] in {"running", "waiting"}
                assert res.get("pending_operation_id") == "op-audit-cleanup"
                break
    assert saw_cleanup_wait is True

    # Also verify the real public doctor.repair_metadata(cfg, max_work_items=1, local_identity=...)
    # loops cleanly into the cleanup phase and returns outcome="partial", rerun_required=True
    # with zero shared retry backoff (retry_count == 0, failure is None).
    g2_doc_id = _local_identity(g1, runtime_id="rt-g1", generation="gen-1")
    saw_repair_cleanup_partial = False
    for _ in range(40):
        rep = doctor.repair_metadata(
            g1, reservation_runtime_root=g1.runtime_root, max_work_items=1, local_identity=g2_doc_id
        )
        assert rep["budget"]["semantic_items_consumed"] <= 1
        assert rep["complete"] is False
        if rep.get("phase") == "cleanup":
            assert rep["outcome"] == "partial"
            assert rep["rerun_required"] is True
            assert rep["retry_count"] == 0
            assert rep["failure"] is None
            saw_repair_cleanup_partial = True
            break
    assert saw_repair_cleanup_partial is True


def _export_v1410_src(tmp_path: Path) -> Path | None:
    if shutil.which("git") is None:
        return None
    check = subprocess.run(["git", "rev-parse", "--verify", "560586cf"], capture_output=True, text=True, check=False)
    if check.returncode != 0:
        return None
    dest = tmp_path / "v1410_src"
    dest.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(["git", "archive", "560586cf", "src"], capture_output=True, check=True)
    import io
    import tarfile

    with tarfile.open(fileobj=io.BytesIO(archive.stdout), mode="r:") as tf:
        tf.extractall(dest, filter="data")
    return dest / "src"


def _run_v1410_python(v1410_src: Path | None, script: str, *args: str) -> str:
    src_root = v1410_src if v1410_src is not None else Path(__file__).resolve().parents[3] / "src"
    env = {**os.environ, "PYTHONPATH": str(src_root)}
    proc = subprocess.run(
        [sys.executable, "-c", script, *args],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _run_v1410_group_snapshot_task_step(
    v1410_src: Path | None, shared_root: Path, runtime_root: Path, op_path: Path, op_id: str
) -> dict[str, Any]:
    if v1410_src is not None:
        script = (
            "import json, sys; from dataclasses import replace; from pathlib import Path; "
            "from qqtools.plugins.qexp.layout import load_root_config; "
            "from qqtools.plugins.qexp.runtime import cleanup_maintenance as cm; "
            "from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json; "
            "cfg = replace(load_root_config(Path(sys.argv[1]), 'g1'), runtime_root=Path(sys.argv[2])); "
            "op_path = Path(sys.argv[3]); op = read_json(op_path); "
            "cm._advance_cleanup_finalization_step(cfg, op_path, op, op['cleanup'], "
            "{'operation_id': sys.argv[4], 'stage': 'group_snapshot_task', 'offset': 0}); "
            "atomic_replace(op_path, op); "
            "print(json.dumps({'attempt_is_none': op['cleanup']['group_discovery_outcome']['attempt'] is None}))"
        )
        return json.loads(
            _run_v1410_python(v1410_src, script, str(shared_root), str(runtime_root), str(op_path), op_id)
        )
    # Shallow checkout fallback: frozen v1.4.10 group_snapshot_task unconditionally resets attempt=None.
    frozen_script = (
        "import json, sys; from pathlib import Path; "
        "from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json; "
        "op_path = Path(sys.argv[1]); op = read_json(op_path); "
        "op['cleanup'].setdefault('group_discovery_outcome', {})['attempt'] = None; "
        "op['meta']['revision'] = int(op['meta'].get('revision', 0)) + 1; "
        "atomic_replace(op_path, op); "
        "print(json.dumps({'attempt_is_none': op['cleanup']['group_discovery_outcome']['attempt'] is None}))"
    )
    return json.loads(_run_v1410_python(None, frozen_script, str(op_path)))


def _run_v1410_reconcile_archive(v1410_src: Path | None, shared_root: Path, runtime_root: Path, task_id: str) -> None:
    if v1410_src is not None:
        script = (
            "import sys; from dataclasses import replace; from pathlib import Path; "
            "from qqtools.plugins.qexp.commands import cleanup as cli_cleanup; "
            "from qqtools.plugins.qexp.layout import load_root_config; "
            "cfg = replace(load_root_config(Path(sys.argv[1]), 'g2'), runtime_root=Path(sys.argv[2])); "
            "cli_cleanup.reconcile_cleanup_operations(cfg, reservation_runtime_root=cfg.runtime_root)"
        )
        _run_v1410_python(v1410_src, script, str(shared_root), str(runtime_root))
        return
    # Shallow checkout fallback: frozen v1.4.10 acks g2, archives cleanup, and deletes shared Task/Attempt
    # without understanding cleanup-local-<op_id>.json cursors or draining their mailbox handoffs.
    frozen_script = (
        "import shutil, sys; from dataclasses import replace; from pathlib import Path; "
        "from qqtools.plugins.qexp.layout import load_root_config; "
        "from qqtools.plugins.qexp.runtime.operation_store import active_operation_path, archived_operation_path; "
        "from qqtools.plugins.qexp.runtime.paths import shared_paths, task_path; "
        "from qqtools.plugins.qexp.runtime.records import utc_now; "
        "from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json; "
        "cfg = replace(load_root_config(Path(sys.argv[1]), 'g2'), runtime_root=Path(sys.argv[2])); "
        "tid = sys.argv[3]; op_path = active_operation_path(cfg, 'cleanup', tid); op = read_json(op_path); "
        "now = utc_now(); c = op['cleanup']; "
        "c.setdefault('acknowledgements', {})['g2'] = {'acknowledged_at': now, 'removed': []}; "
        "c['pending_machines'] = []; c['state'] = 'completed'; c['completed_at'] = now; "
        "op['meta']['revision'] = int(op['meta'].get('revision', 0)) + 1; op['meta']['updated_at'] = now; "
        "task_path(cfg.shared_root, tid).unlink(missing_ok=True); "
        "shutil.rmtree(shared_paths(cfg.shared_root)['attempts'] / tid, ignore_errors=True); "
        "arch = archived_operation_path(cfg, 'cleanup', tid); arch.parent.mkdir(parents=True, exist_ok=True); "
        "atomic_replace(arch, op); op_path.unlink(missing_ok=True)"
    )
    _run_v1410_python(None, frozen_script, str(shared_root), str(runtime_root), task_id)


def test_l1_real_v1410_subprocess_witness_recovery_and_downgrade_drain(tmp_path: Path) -> None:
    v1410_src = _export_v1410_src(tmp_path)
    g1, cfgs = _make_project(tmp_path, machines=("g1", "g2"))
    g2 = cfgs["g2"]

    # 1) Live v1.4.10 subprocess overwrites group_discovery_outcome.attempt = None after
    #    attempts_dir is deleted; patched finalizer recovers from sibling witness file
    #    and unlinks witness on archive.
    w_task, w_op, w_group = "task-real-witness", "op-real-witness", "grp-real-witness"
    _create_group_doc(g1, w_group, w_task)
    _, w_op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id=w_task,
        operation_id=w_op,
        required_machines=["g1"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        pending_machines=[],
        group_name=w_group,
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    op_doc = read_json(w_op_path)
    cleanup_maintenance._advance_cleanup_finalization_step(
        g1, w_op_path, op_doc, op_doc["cleanup"], {"operation_id": w_op, "stage": "group_snapshot_task", "offset": 0}
    )
    cleanup_maintenance._advance_cleanup_finalization_step(
        g1,
        w_op_path,
        op_doc,
        op_doc["cleanup"],
        {"operation_id": w_op, "stage": "group_snapshot_attempt", "offset": 0, "snapshot_attempt_number": 1},
    )
    atomic_replace(w_op_path, op_doc)
    witness_path = active_operation_path(g1, "cleanup", w_task).parent.parent / "witness" / f"{w_op}.json"
    assert witness_path.exists()
    witness_attempt = read_json(witness_path)["attempt"]
    attempt_path(g1.shared_root, w_task, 1).unlink(missing_ok=True)

    # Execute REAL v1.4.10 group_snapshot_task in a separate Python subprocess (or frozen fallback in shallow CI).
    snap_out = _run_v1410_group_snapshot_task_step(v1410_src, g1.shared_root, g1.runtime_root, w_op_path, w_op)
    assert snap_out["attempt_is_none"] is True

    # Patched finalizer restores the Attempt from sibling witness and unlinks witness on archive.
    cleanup_maintenance._finalize_cleanup_operation(g1, read_json(w_op_path))
    archived_w = archived_operation_path(g1, "cleanup", w_task)
    assert archived_w.exists()
    assert read_json(archived_w)["cleanup"]["group_discovery_outcome"]["attempt"] == witness_attempt
    assert not witness_path.exists()

    # 2) Patched host starts known-Attempt progress cleanup (25 mailbox children -> durable
    #    all_versions=True active_handoff) -> live v1.4.10 subprocess acknowledges & archives
    #    cleanup and deletes shared Attempt/Task -> re-upgraded CLI drains ALL residual mailbox
    #    children + observed + progress-diagnostics and unlinks cursor!
    d_task, d_op, d_aid = "task-real-dg", "op-real-dg", "task-real-dg-attempt-1"
    _register_terminal_task_and_cleanup(
        g1,
        task_id=d_task,
        operation_id=d_op,
        required_machines=["g1", "g2"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        attempt_number=1,
        attempt_machine="g2",
        enqueue_outbox=False,
    )
    ctx_file = g2.runtime_root / "progress-v3-contexts" / f"{d_aid}.json"
    ctx_file.parent.mkdir(parents=True, exist_ok=True)
    ctx_file.write_text(json.dumps({"task_id": d_task, "attempt_id": d_aid}), encoding="utf-8")
    mb_dir = g2.runtime_root / "progress" / d_aid
    mb_dir.mkdir(parents=True, exist_ok=True)
    for i in range(25):
        (mb_dir / f"msg-{i:02d}.json").write_text('{"m": 1}', encoding="utf-8")
    obs_file = g2.runtime_root / "progress-v3-observed" / f"{d_aid}.json"
    obs_file.parent.mkdir(parents=True, exist_ok=True)
    obs_file.write_text('{"ok": true}', encoding="utf-8")
    diag_file = g2.runtime_root / "progress-diagnostics" / f"{d_aid}.json"
    diag_file.parent.mkdir(parents=True, exist_ok=True)
    diag_file.write_text('{"d": true}', encoding="utf-8")

    id_g2 = _local_identity(g2, runtime_id="rt-g2", generation="gen-1")
    step_out = cleanup_maintenance.advance_cleanup_maintenance_step(
        g2,
        d_task,
        d_op,
        {"operation_id": d_op, "stage": "await_ack", "offset": 0},
        reservation_runtime_root=g2.runtime_root,
        max_local_ops=32,
        local_identity=id_g2,
    )
    assert step_out["state"] == "in_progress"
    cursor_path = local_paths(g2.runtime_root)["maintenance_cursors"] / f"cleanup-local-{d_op}.json"
    assert cursor_path.exists()
    assert read_json(cursor_path)["active_handoff"]["all_versions"] is True

    # REAL v1.4.10 subprocess runs its actual reconcile_cleanup_operations() to acknowledge g2,
    # archive cleanup, and delete Task/Attempt (with frozen protocol fallback in shallow CI).
    _run_v1410_reconcile_archive(v1410_src, g2.shared_root, g2.runtime_root, d_task)
    assert archived_operation_path(g2, "cleanup", d_task).exists()
    assert not task_path(g2.shared_root, d_task).exists()

    # Re-upgraded patched CLI drains ALL residual mailbox children + observed + diagnostics.
    cli_cleanup.clean(g2, task_id=d_task, reservation_runtime_root=g2.runtime_root)
    assert not mb_dir.exists()
    assert not obs_file.exists()
    assert not diag_file.exists()
    assert not cursor_path.exists()


def test_l1_managed_cli_distinct_reservation_root_drains_handoff(tmp_path: Path) -> None:
    """P1-5: managed admin clean / reconcile with reservation_runtime_root != cfg.runtime_root."""
    from qqtools.plugins.qexp.agent.context import MachineRuntime, resolve_execution_context

    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    machine_rt = tmp_path / "machine-rt-g1"
    MachineRuntime(machine_rt).ensure_binding(g1.shared_root, g1.machine_name)
    context = resolve_execution_context(g1, machine_rt)
    managed_g1 = context.local_cfg
    assert managed_g1.runtime_root != context.reservation_root

    task_id, op_id, aid = "task-managed-cli", "op-managed-cli", "task-managed-cli-attempt-1"
    archived_path = archived_operation_path(managed_g1, "cleanup", task_id)
    archived_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        archived_path,
        {
            "meta": _meta("g1", created_at=utc_now()),
            "cleanup": {
                "operation_id": op_id,
                "task_id": task_id,
                "state": "completed",
                "terminal_state": "failed",
                "required_machines": ["g1"],
                "acknowledgements": {"g1": {"acknowledged_at": utc_now(), "removed": []}},
                "pending_machines": [],
            },
        },
    )
    files = _write_orphan_handoff_cursor(
        managed_g1,
        operation_id=op_id,
        task_id=task_id,
        attempt_id=aid,
        identity=_local_identity(managed_g1, runtime_id="rt-m", generation="gen-1"),
    )
    cli_cleanup.clean(managed_g1, task_id=task_id, reservation_runtime_root=machine_rt)
    assert not files["mailbox_dir"].exists()
    assert not files["observed"].exists()
    assert not files["cursor"].exists()


def test_l1_real_v1410_downgrade_p15_archived_known_attempt_verify_no_ledger(tmp_path: Path) -> None:
    """P1-5: deferred known_attempt_verify cursor with absent Ledger & 0 local artifacts
    drains cleanly via BOTH opportunistic sweep AND targeted admin clean after v1.4.10 archive."""
    v1410_src = _export_v1410_src(tmp_path)
    g1, cfgs = _make_project(tmp_path, machines=("g1", "g2"))
    g2 = cfgs["g2"]
    id_g2 = _local_identity(g2, runtime_id="rt-g2", generation="gen-1")

    for mode in ("sweep", "cli"):
        task_id = f"task-p15-{mode}"
        op_id = f"op-p15-{mode}"
        aid = f"{task_id}-attempt-1"
        _register_terminal_task_and_cleanup(
            g1,
            task_id=task_id,
            operation_id=op_id,
            required_machines=["g1", "g2"],
            acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
            attempt_number=1,
            attempt_machine="g2",
            enqueue_outbox=False,
        )
        # Ensure Ledger root is absent and zero local artifacts exist on g2.
        cursor_path = local_paths(g2.runtime_root)["maintenance_cursors"] / f"cleanup-local-{op_id}.json"
        cursor_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_replace(
            cursor_path,
            {
                "format": "qexp-cleanup-local-cursor-v1",
                "operation_id": op_id,
                "task_id": task_id,
                "identity": {**id_g2, "runtime_root": str(g2.runtime_root)},
                "cursor": {"operation_id": op_id, "stage": "attempts", "offset": 0},
                "active_handoff": {
                    "kind": "known_attempt_verify",
                    "operation_id": op_id,
                    "task_id": task_id,
                    "attempt_id": aid,
                    "attempt_number": 1,
                    "bucket_page_cursor": None,
                },
            },
        )
        # Live v1.4.10 subprocess runs reconcile_cleanup_operations (acks, archives, deletes Task/Attempt),
        # with frozen protocol fallback when running in a shallow CI checkout.
        _run_v1410_reconcile_archive(v1410_src, g2.shared_root, g2.runtime_root, task_id)
        assert archived_operation_path(g2, "cleanup", task_id).exists()
        assert not task_path(g2.shared_root, task_id).exists()
        assert cursor_path.exists()

        if mode == "sweep":
            for _ in range(5):
                maintenance_service.advance_maintenance_work(
                    g2, reservation_runtime_root=g2.runtime_root, max_scan=1, local_identity=id_g2
                )
                if not cursor_path.exists():
                    break
        else:
            cli_cleanup.clean(g2, task_id=task_id, reservation_runtime_root=g2.runtime_root)

        assert not cursor_path.exists()


def test_l1_diagnostics_oversized_and_corrupt_eligibility_coverage(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    project_id = read_project_id(g1.shared_root)
    proj_rt = machine_project_paths(g1.runtime_root, project_id)["root"]
    id_g1 = _local_identity(g1, runtime_id="rt-g1", generation="gen-1")
    project_key = maintenance_service._project_key(g1)
    elig_path = proj_rt / "maintenance-cursors" / f"outbox-eligibility-{project_key}.json"
    elig_path.parent.mkdir(parents=True, exist_ok=True)

    # Active cleanup op backing oversized eligibility (> 32 KiB, well under 1 MiB).
    _, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-big-1",
        operation_id="op-big-1",
        required_machines=["g1", "g2"],
        acknowledgements={},
        enqueue_outbox=False,
    )
    rev = read_json(op_path)["meta"]["revision"]
    later = (datetime.now(timezone.utc) + timedelta(seconds=5)).isoformat()
    entries: dict[str, Any] = {
        "real": {
            "revisit_at": later,
            "scope": "local_blocker",
            "reason": "writer_capture_pending",
            "kind": "cleanup",
            "target_id": "task-big-1",
            "work_generation": "op-big-1",
            "phase": "await_ack",
            "observed_progress_revision": 1,
            "pending_operation_id": "op-big-1",
            "pending_task_id": "task-big-1",
            "observed_cleanup_revision": rev,
            "updated_at": utc_now(),
        }
    }
    for i in range(120):
        entries[f"pad-{i:03d}"] = {
            "revisit_at": later,
            "scope": "peer_local",
            "reason": "peer_local",
            "kind": "cleanup",
            "target_id": f"task-pad-{i:03d}",
            "work_generation": f"op-pad-{i:03d}",
            "note": "x" * 260,
        }
    atomic_replace(
        elig_path,
        {
            "format": "outbox-eligibility-v1",
            "identity": dict(id_g1),
            "merge_seq": 1,
            "local_order": [],
            "entries": entries,
        },
    )
    assert elig_path.stat().st_size > 32_768
    snap_big = diagnostics.publish_project_maintenance_blockers(
        g1.runtime_root, project_id, g1.shared_root, local_identity=id_g1
    )
    assert snap_big["coverage"] == "complete"
    assert any(item["target_id"] == "task-big-1" for item in snap_big["items"])

    # Corrupt eligibility degrades snapshot coverage to "partial".
    elig_path.write_text("{corrupt", encoding="utf-8")
    snap_corrupt = diagnostics.publish_project_maintenance_blockers(
        g1.runtime_root, project_id, g1.shared_root, local_identity=id_g1
    )
    assert snap_corrupt["coverage"] == "partial"
