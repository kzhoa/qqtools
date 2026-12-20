import json
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.doctor import repair_metadata
from qqtools.plugins.qexp.runtime import maintenance as maintenance_runtime
from qqtools.plugins.qexp.runtime import maintenance_full_audit
from qqtools.plugins.qexp.runtime.maintenance import advance_maintenance_work
from qqtools.plugins.qexp.runtime.maintenance_outbox import (
    activate_work,
    prepare_work,
    read_work,
    retire_work,
    select_due_work,
    update_work,
)
from qqtools.plugins.qexp.runtime.operation_store import iter_active_operation_paths, write_active_operation
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.project_activation import read_project_activation
from qqtools.plugins.qexp.runtime.ready_v3 import ReadyIndex, read_ready_v3_state, ready_v3_state_path
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _base_args(cfg) -> list[str]:
    machine_runtime_root = cfg.runtime_root.parent / "machine-runtime"
    MachineRuntime(machine_runtime_root).ensure_binding(cfg.shared_root, cfg.machine_name)
    return [
        "--project",
        str(cfg.shared_root),
        "--runtime-root",
        str(cfg.runtime_root),
        "--machine-runtime-root",
        str(machine_runtime_root),
    ]


def _maintenance_descriptor(cfg) -> tuple[Path, dict]:
    root = cfg.shared_root / "operations" / "maintenance-v1"
    pointer = read_json(root / "full-audit.current.json")
    path = root / pointer["descriptor_file"]
    return path, read_json(path)


def _degrade_ready_v3(cfg) -> None:
    state_file = ready_v3_state_path(cfg.shared_root)
    doc = read_json(state_file)
    doc["ready_v3"]["state"] = "degraded"
    doc["ready_v3"]["degraded_reason"] = "test_degraded"
    atomic_replace(state_file, doc)


def test_full_repair_resumes_one_shared_budget_item_at_a_time(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")

    results = []
    for _ in range(64):
        result = repair_metadata(
            cfg,
            reservation_runtime_root=cfg.runtime_root,
            max_work_items=1,
        )
        results.append(result)
        budget = result["budget"]
        assert budget["semantic_items_consumed"] <= 1
        assert budget["operations_consumed"] <= 256
        assert budget["semantic_items_remaining"] >= 0
        assert budget["operations_remaining"] >= 0
        assert result["scope"]["kind"] == "full_audit"
        assert result["scope"]["capture_id"] == result["scope"]["work_generation"]
        assert result["remaining_work"] is None
        if result["complete"]:
            break

    assert results[-1]["complete"] is True
    assert results[-1]["rerun_required"] is False
    assert results[-1]["outcome"] in {"no_change", "repaired"}
    generation = results[0]["scope"]["work_generation"]
    assert all(item["scope"]["work_generation"] == generation for item in results)
    assert len({item["phase"] for item in results}) > 1

    successor = repair_metadata(
        cfg,
        reservation_runtime_root=cfg.runtime_root,
        max_work_items=1,
    )
    assert successor["scope"]["work_generation"] != generation


def test_full_audit_ready_v3_rebuild_backs_off_on_transient_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    submit(cfg, ["echo", "ok"])
    _degrade_ready_v3(cfg)

    for _ in range(128):
        progress = repair_metadata(cfg, reservation_runtime_root=cfg.runtime_root, max_work_items=1)
        if progress["phase"] == "ready_v3" and not progress["cursor"]:
            break
    else:
        pytest.fail("full audit did not reach ready_v3 maintenance")

    def transient_lock_busy(*_args, **_kwargs):
        raise BlockingIOError("ready_v3 lock busy")

    with monkeypatch.context() as busy:
        busy.setattr(ReadyIndex, "rebuild", transient_lock_busy)
        waiting = repair_metadata(cfg, reservation_runtime_root=cfg.runtime_root, max_work_items=1)

    assert waiting["outcome"] == "partial"
    assert waiting["phase"] == "ready_v3"
    assert waiting["failure"]["phase"] == "ready_v3"
    assert waiting["failure"]["type"] == "BlockingIOError"
    assert waiting["retry_count"] == 1
    assert "ready_v3_unavailable" in waiting["prior_degraded_reasons"]

    monkeypatch.setattr(maintenance_full_audit, "_retry_due", lambda *_args, **_kwargs: True)
    resumed = repair_metadata(cfg, reservation_runtime_root=cfg.runtime_root, max_work_items=1)

    assert resumed["outcome"] == "partial"
    assert resumed["phase"] == "task_observation"
    assert "ready_v3" in resumed["repaired"]
    assert read_ready_v3_state(cfg)["state"] == "active"


def test_ready_v3_descriptor_retries_transient_lock_before_retirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    submit(cfg, ["echo", "ok"])
    _degrade_ready_v3(cfg)
    descriptor = prepare_work(
        cfg,
        kind="ready_v3",
        target_id="project",
        work_generation="ready-v3-lock-test",
        phase="rebuild",
    )
    descriptor = activate_work(cfg, descriptor)

    def transient_lock_busy(*_args, **_kwargs):
        raise BlockingIOError("ready_v3 lock busy")

    with monkeypatch.context() as busy:
        busy.setattr(ReadyIndex, "rebuild", transient_lock_busy)
        for _ in range(16):
            waiting = advance_maintenance_work(cfg, reservation_runtime_root=cfg.runtime_root)
            if waiting.get("descriptor_identity") == descriptor["identity"]:
                break
        else:
            pytest.fail("ready_v3 descriptor was not selected")

    assert waiting["maintenance_state"] == "waiting", waiting
    persisted = read_work(
        cfg,
        kind="ready_v3",
        target_id="project",
        work_generation=descriptor["identity"]["work_generation"],
    )
    assert persisted is not None
    assert persisted["state"] == "waiting"
    assert persisted["failure"]["code"] == "BlockingIOError"

    update_work(
        cfg,
        kind="ready_v3",
        target_id="project",
        work_generation=descriptor["identity"]["work_generation"],
        state="waiting",
        due_at="2000-01-01T00:00:00+00:00",
    )
    for _ in range(16):
        completed = advance_maintenance_work(cfg, reservation_runtime_root=cfg.runtime_root)
        if completed.get("descriptor_identity") == descriptor["identity"]:
            break
    else:
        pytest.fail("ready_v3 descriptor did not resume")

    assert completed["maintenance_state"] == "completed"
    assert read_ready_v3_state(cfg)["state"] == "active"
    retired = read_work(
        cfg,
        kind="ready_v3",
        target_id="project",
        work_generation=descriptor["identity"]["work_generation"],
    )
    assert retired is not None
    assert retired["state"] == "completed"


def test_partial_repair_json_and_strict_exit_contract(tmp_path: Path, capsys) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    base = _base_args(cfg)

    assert main([*base, "admin", "repair", "--max-work-items", "1", "--format=json"]) == 0
    partial = json.loads(capsys.readouterr().out)
    assert partial["complete"] is False
    assert partial["outcome"] == "partial"
    assert partial["rerun_required"] is True
    assert partial["budget"]["semantic_items_consumed"] == 1
    assert partial["budget"]["exhaustion_reason"] == "semantic_items"
    assert "incomplete" in partial["message"].lower()
    assert partial["next_action"]

    assert (
        main(
            [
                *base,
                "admin",
                "repair",
                "--max-work-items",
                "1",
                "--strict",
                "--format=json",
            ]
        )
        == 1
    )
    strict_partial = json.loads(capsys.readouterr().out)
    assert strict_partial["complete"] is False
    assert strict_partial["outcome"] == "partial"
    assert strict_partial["scope"]["work_generation"] == partial["scope"]["work_generation"]


def test_full_repair_report_bounds_deferred_phase_details(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")

    result = repair_metadata(
        cfg,
        reservation_runtime_root=cfg.runtime_root,
        max_work_items=1,
    )

    assert len(result["deferred_phases"]) <= 16
    assert result["deferred_phase_count"] >= len(result["deferred_phases"])
    assert isinstance(result["cursor"], dict)
    assert result["next_due_at"] is None or isinstance(result["next_due_at"], str)


def test_full_audit_cursor_resumes_across_runtime_roots(tmp_path: Path) -> None:
    cfg_a = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt-a")
    cfg_b = RootConfig(cfg_a.shared_root, cfg_a.project_root, cfg_a.machine_name, tmp_path / "rt-b")

    results = []
    for index in range(128):
        cfg = cfg_a if index % 2 == 0 else cfg_b
        result = repair_metadata(cfg, reservation_runtime_root=cfg.runtime_root, max_work_items=1)
        results.append(result)
        assert result["intervention"] is None
        if result["complete"]:
            break

    assert results[-1]["complete"] is True
    generation = results[0]["scope"]["work_generation"]
    assert all(result["scope"]["work_generation"] == generation for result in results)


def test_current_audit_recovers_record_first_checkpoint(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    repair_metadata(cfg, reservation_runtime_root=cfg.runtime_root, max_work_items=1)
    repair_metadata(cfg, reservation_runtime_root=cfg.runtime_root, max_work_items=1)
    descriptor_path, descriptor = _maintenance_descriptor(cfg)
    pointer_path = descriptor_path.parent / "full-audit.current.json"
    pointer = read_json(pointer_path)
    assert pointer["progress_revision"] == descriptor["progress_revision"] > 0
    atomic_replace(pointer_path, {**pointer, "progress_revision": pointer["progress_revision"] - 1})

    with maintenance_full_audit._repair_lock(cfg) as acquired:
        assert acquired
        recovered = maintenance_full_audit._load_descriptor(cfg, maintenance_full_audit._read_pointer(cfg))
    assert recovered == descriptor
    assert read_json(pointer_path) == pointer
    assert read_json(descriptor_path) == descriptor


def test_maintenance_outbox_selects_queue_order_not_directory_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    records = [
        activate_work(
            cfg,
            prepare_work(cfg, kind="ready", target_id=f"target-{index}", work_generation=f"work-{index}"),
        )
        for index in range(3)
    ]

    def reverse_directory_entry(path: Path, offset: int) -> tuple[str | None, int]:
        names = sorted((item.name for item in path.iterdir()), reverse=True)
        return (names[offset], offset + 1) if offset < len(names) else (None, offset)

    monkeypatch.setattr(
        "qqtools.plugins.qexp.runtime.maintenance_outbox.read_directory_entry",
        reverse_directory_entry,
    )

    selected = select_due_work(cfg)

    assert selected["descriptor"]["identity"] == records[0]["identity"]


def test_maintenance_outbox_restart_preserves_rotation_and_new_arrivals_join_tail(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    first = activate_work(cfg, prepare_work(cfg, kind="ready", target_id="first", work_generation="first"))
    second = activate_work(cfg, prepare_work(cfg, kind="ready", target_id="second", work_generation="second"))

    assert select_due_work(cfg)["descriptor"]["identity"] == first["identity"]
    retire_work(cfg, kind="ready", target_id="first", work_generation="first", proof={"test": True})
    third = activate_work(cfg, prepare_work(cfg, kind="ready", target_id="third", work_generation="third"))

    assert select_due_work(cfg)["descriptor"]["identity"] == second["identity"]
    retire_work(cfg, kind="ready", target_id="second", work_generation="second", proof={"test": True})
    assert select_due_work(cfg)["descriptor"]["identity"] == third["identity"]


def test_maintenance_selection_is_independent_of_retired_queue_history(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    for index in range(70):
        record = activate_work(
            cfg,
            prepare_work(cfg, kind="ready", target_id=f"old-{index}", work_generation=f"old-{index}"),
        )
        retire_work(
            cfg,
            kind="ready",
            target_id=record["identity"]["target_id"],
            work_generation=record["identity"]["work_generation"],
            proof={"test": True},
        )
    current = activate_work(cfg, prepare_work(cfg, kind="ready", target_id="current", work_generation="current"))

    selected = select_due_work(cfg, max_scan=1)

    assert selected["descriptor"]["identity"] == current["identity"]


def test_future_due_cycle_yields_with_earliest_retry(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    due_times = ["2099-01-02T00:00:00+00:00", "2099-01-01T00:00:00+00:00"]
    for index, due_at in enumerate(due_times):
        activate_work(cfg, prepare_work(cfg, kind="ready", target_id=f"future-{index}", work_generation=f"w-{index}"))
        update_work(
            cfg,
            kind="ready",
            target_id=f"future-{index}",
            work_generation=f"w-{index}",
            state="waiting",
            due_at=due_at,
            publish_activation=False,
        )

    first = select_due_work(cfg, max_scan=1)
    second = select_due_work(cfg, max_scan=1)

    assert first["descriptor"] is None and first["more"] is True
    assert second == {"descriptor": None, "next_due_at": due_times[1], "more": False}


def test_prepared_operation_waits_for_producer_handoff(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    prepared = prepare_work(
        cfg,
        kind="cleanup",
        target_id="missing-operation",
        work_generation="missing-operation",
        phase="operation",
        cursor={"operation_key": "missing-operation"},
    )

    result = advance_maintenance_work(cfg, reservation_runtime_root=cfg.runtime_root)
    persisted = read_work(
        cfg,
        kind="cleanup",
        target_id="missing-operation",
        work_generation="missing-operation",
    )

    assert result["maintenance_state"] == "waiting"
    assert persisted is not None
    assert persisted["state"] == "prepared"
    assert persisted["failure"]["code"] == "producer_handoff_pending"
    assert persisted["identity"] == prepared["identity"]


def test_outbox_fails_closed_when_committed_descriptor_progress_is_lost(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    prepared = prepare_work(
        cfg,
        kind="cleanup",
        target_id="crashed-prepare",
        work_generation="crashed-prepare",
        phase="operation",
        cursor={"operation_key": "crashed-prepare"},
    )
    active = cfg.shared_root / "operations" / "maintenance-v1" / "active"
    [descriptor_path] = list(active.glob("*.json"))
    descriptor_path.unlink()

    selected = select_due_work(cfg)
    persisted = read_work(
        cfg,
        kind="cleanup",
        target_id="crashed-prepare",
        work_generation="crashed-prepare",
    )

    assert selected["descriptor"] is None
    assert persisted is not None
    assert persisted["identity"] == prepared["identity"]
    assert persisted["state"] == "intervention"
    assert persisted["retirement_proof"]["code"] == "maintenance_progress_lost"


def test_queue_reconstruction_does_not_reset_lost_progress(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    active = activate_work(
        cfg,
        prepare_work(
            cfg,
            kind="ready",
            target_id="reconstruct-progress",
            work_generation="generation",
            cursor={"step": 0},
        ),
    )
    progressed = update_work(
        cfg,
        kind="ready",
        target_id="reconstruct-progress",
        work_generation="generation",
        cursor={"step": 1},
        publish_activation=False,
    )
    root = cfg.shared_root / "operations" / "maintenance-v1"
    [descriptor_path] = list((root / "active").glob("*.json"))
    descriptor_path.unlink()
    (root / "queue.json").unlink(missing_ok=True)

    selected = select_due_work(cfg)
    persisted = read_work(cfg, kind="ready", target_id="reconstruct-progress", work_generation="generation")

    assert active["identity"] == progressed["identity"]
    assert selected["descriptor"] is None
    assert persisted is not None
    assert persisted["state"] == "intervention"
    assert persisted["retirement_proof"]["code"] == "maintenance_progress_lost"


def test_queue_reconstruction_preserves_healthy_current_progress(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    records = [
        activate_work(
            cfg,
            prepare_work(
                cfg,
                kind="ready",
                target_id=f"healthy-{index}",
                work_generation=f"generation-{index}",
                cursor={"step": 0},
            ),
        )
        for index in range(3)
    ]
    records[1] = update_work(
        cfg,
        kind="ready",
        target_id="healthy-1",
        work_generation="generation-1",
        cursor={"step": 1},
        publish_activation=False,
    )
    root = cfg.shared_root / "operations" / "maintenance-v1"
    (root / "queue.json").unlink(missing_ok=True)

    selected = {}
    for _ in range(32):
        result = select_due_work(cfg, max_scan=1)
        descriptor = result["descriptor"]
        if descriptor is not None:
            selected[descriptor["identity"]["target_id"]] = descriptor
        if len(selected) == 3:
            break

    assert set(selected) == {"healthy-0", "healthy-1", "healthy-2"}
    for record in records:
        recovered = selected[record["identity"]["target_id"]]
        assert recovered["identity"] == record["identity"]
        assert recovered["cursor"] == record["cursor"]
        assert recovered["progress_revision"] == record["progress_revision"]


def test_prepare_retry_recovers_crash_after_json_slot_before_queue_confirmation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    from qqtools.plugins.qexp.runtime import maintenance_outbox

    commit_slot = maintenance_outbox._commit_queue_slot
    crashed = False

    def crash_once(cfg_arg, state_arg, record, filename):
        nonlocal crashed
        if not crashed:
            crashed = True
            raise OSError("crash after JSON slot")
        return commit_slot(cfg_arg, state_arg, record, filename)

    with monkeypatch.context() as crash:
        crash.setattr(maintenance_outbox, "_commit_queue_slot", crash_once)
        with pytest.raises(OSError, match="crash after JSON slot"):
            prepare_work(
                cfg,
                kind="ready",
                target_id="interrupted-prepare",
                work_generation="generation",
                cursor={"step": 0},
            )

    recovered = prepare_work(
        cfg,
        kind="ready",
        target_id="interrupted-prepare",
        work_generation="generation",
        cursor={"step": 0},
    )
    root = cfg.shared_root / "operations" / "maintenance-v1"

    assert recovered["queue_position"] == 1
    assert len(list((root / "queue" / "slots").glob("*.json"))) == 1
    assert len(list((root / "active").glob("*.json"))) == 1
    assert select_due_work(cfg)["descriptor"]["identity"] == recovered["identity"]


def test_prepare_retry_recovers_interrupted_slot_after_derived_db_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    from qqtools.plugins.qexp.runtime import maintenance_outbox

    commit_slot = maintenance_outbox._commit_queue_slot
    crashed = False

    def crash_once(cfg_arg, state_arg, record, filename):
        nonlocal crashed
        if not crashed:
            crashed = True
            raise OSError("crash after JSON slot")
        return commit_slot(cfg_arg, state_arg, record, filename)

    with monkeypatch.context() as crash:
        crash.setattr(maintenance_outbox, "_commit_queue_slot", crash_once)
        with pytest.raises(OSError, match="crash after JSON slot"):
            prepare_work(
                cfg,
                kind="ready",
                target_id="interrupted-db-loss",
                work_generation="generation",
                cursor={"step": 0},
            )

    root = cfg.shared_root / "operations" / "maintenance-v1"
    (root / "queue.json").unlink(missing_ok=True)
    recovered = prepare_work(
        cfg,
        kind="ready",
        target_id="interrupted-db-loss",
        work_generation="generation",
        cursor={"step": 0},
    )

    assert recovered["queue_position"] == 1
    assert len(list((root / "queue" / "slots").glob("*.json"))) == 1
    assert len(list((root / "active").glob("*.json"))) == 1


def test_oversized_prepare_does_not_leave_a_live_queue_entry(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")

    with pytest.raises(ValueError, match="maintenance_descriptor"):
        prepare_work(
            cfg,
            kind="ready",
            target_id="oversized",
            work_generation="generation",
            cursor={"payload": "x" * 100_000},
        )

    healthy = activate_work(
        cfg,
        prepare_work(
            cfg,
            kind="ready",
            target_id="healthy-after-oversized",
            work_generation="generation",
        ),
    )
    selected = select_due_work(cfg)

    assert selected["descriptor"] is not None
    assert selected["descriptor"]["identity"] == healthy["identity"]


def test_stale_activation_cannot_reopen_retired_generation(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    active = activate_work(
        cfg,
        prepare_work(cfg, kind="ready", target_id="retired", work_generation="generation"),
    )
    retired = retire_work(
        cfg,
        kind="ready",
        target_id="retired",
        work_generation="generation",
        proof={"test": True},
    )

    replayed = activate_work(cfg, active)
    prepared_again = prepare_work(cfg, kind="ready", target_id="retired", work_generation="generation")

    assert retired["state"] == "completed"
    assert replayed["state"] == "completed"
    assert prepared_again["state"] == "completed"
    assert replayed["progress_revision"] == retired["progress_revision"]
    assert select_due_work(cfg)["descriptor"] is None


def test_retirement_record_survives_crash_before_identity_index_flip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    activate_work(cfg, prepare_work(cfg, kind="ready", target_id="retiring", work_generation="generation"))
    from qqtools.plugins.qexp.runtime import maintenance_outbox

    replace = maintenance_outbox.atomic_replace

    def crash_before_index_flip(path: Path, value: dict, *args, **kwargs):
        if path.parent.name == "index" and value.get("location") == "retired":
            raise OSError("crash before retirement index flip")
        return replace(path, value, *args, **kwargs)

    with monkeypatch.context() as crash:
        crash.setattr(maintenance_outbox, "atomic_replace", crash_before_index_flip)
        with pytest.raises(OSError, match="crash before retirement index flip"):
            retire_work(
                cfg,
                kind="ready",
                target_id="retiring",
                work_generation="generation",
                proof={"test": True},
            )

    assert select_due_work(cfg)["descriptor"] is None
    persisted = read_work(cfg, kind="ready", target_id="retiring", work_generation="generation")
    assert persisted is not None
    assert persisted["state"] == "completed"


def test_long_descriptor_identity_publishes_bounded_exact_activation_key(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    record = prepare_work(
        cfg,
        kind="ready",
        target_id="t" * 96,
        work_generation="g" * 96,
    )

    activated = activate_work(cfg, record)
    checkpoint = read_project_activation(cfg.shared_root)["project_activation"]

    assert checkpoint["reason"].startswith("mw:")
    assert checkpoint["reason"].endswith(f":{activated['progress_revision']}")
    assert len(checkpoint["reason"].encode("utf-8")) <= 128


def test_ready_v3_repair_advances_prepared_building_descriptor(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    for _ in range(18):
        submit(cfg, ["true"])
    _degrade_ready_v3(cfg)

    started = ReadyIndex(cfg).advance_build(max_tasks=1)
    build_id = started["build_id"]
    assert started["state"] == "building"
    assert isinstance(build_id, str) and build_id

    descriptor = prepare_work(
        cfg,
        kind="ready_v3",
        target_id="project",
        work_generation=build_id,
        phase="backfill",
        cursor={"mode": "build", "build_id": build_id},
    )
    persisted = read_work(cfg, kind="ready_v3", target_id="project", work_generation=build_id)
    assert persisted is not None
    assert persisted["state"] == "prepared"
    assert persisted["cursor"]["build_id"] == build_id

    for _ in range(32):
        first_slice = advance_maintenance_work(cfg, reservation_runtime_root=cfg.runtime_root)
        if first_slice.get("descriptor_identity") == descriptor["identity"]:
            break
    else:
        pytest.fail("ready_v3 prepared descriptor was not selected")
    mid_state = read_ready_v3_state(cfg)
    assert first_slice["maintenance_state"] != "intervention"
    assert mid_state is not None
    assert mid_state["state"] == "building"
    assert mid_state["build_id"] == build_id

    for _ in range(32):
        second_slice = advance_maintenance_work(cfg, reservation_runtime_root=cfg.runtime_root)
        if second_slice.get("descriptor_identity") == descriptor["identity"]:
            break
    else:
        pytest.fail("ready_v3 building descriptor did not resume")
    final_state = read_ready_v3_state(cfg)
    assert second_slice["maintenance_state"] == "completed"
    assert final_state is not None
    assert final_state["state"] == "active"


@pytest.mark.parametrize("action", ["cancel", "remove"])
def test_group_control_converges_despite_slow_outbox_selection(tmp_path, monkeypatch, action):
    from qqtools.plugins.qexp.commands.group import change_worker, group_control
    from qqtools.plugins.qexp.runtime import maintenance_service
    from qqtools.plugins.qexp.runtime.operation_store import locate_operation_path
    from qqtools.plugins.qexp.runtime.work_budget import InvocationLedger
    from qqtools.plugins.qexp.scheduling.offline_authority import cancel_task
    from tests.helpers.qexp_discovery import discover_group, isolated_group

    cfg = isolated_group(tmp_path, tail=0)
    tasks = [submit(cfg, ["true"], group="experiment") for _ in range(2)]
    if action == "cancel":
        operation_id = group_control(cfg, "experiment", "cancel")["cancellation_operation"]["operation_id"]
    else:
        for task in tasks:
            cancel_task(cfg, task.task_id)
        operation_id = change_worker(cfg, "experiment", "g1", "remove")["worker_control"]["operation_id"]
    discover_group(cfg)
    # Discovery satisfied the external dependency. Grant the next scheduled turn.
    update_work(
        cfg, kind="group_cancel", target_id=operation_id, work_generation=operation_id, due_at="2000-01-01T00:00:00Z"
    )
    now = [0]
    original_select = maintenance_service.select_due_work

    def select(*args, **kwargs):
        result = original_select(*args, **kwargs)
        now[0] += 51_000_000
        return result

    monkeypatch.setattr(maintenance_service, "select_due_work", select)
    monkeypatch.setattr(
        maintenance_full_audit,
        "create_invocation_ledger",
        lambda limit: InvocationLedger(semantic_item_limit=limit, clock_ns=lambda: now[0]),
    )
    for _ in range(64):
        progress = advance_maintenance_work(cfg, reservation_runtime_root=cfg.runtime_root)
        record = read_json(locate_operation_path(cfg, "group_control", operation_id))["group_control"]
        if record["state"] == "completed":
            break
    else:
        pytest.fail(f"Group control did not converge: {record}; last progress: {progress}")
    descriptor = read_work(cfg, kind="group_cancel", target_id=operation_id, work_generation=operation_id)
    assert descriptor["state"] == "completed"
    assert descriptor["retry_count"] == 0
    assert record["completed_at"] is not None
    if action == "cancel":
        from qqtools.plugins.qexp.runtime.tasks import load_task

        assert all(load_task(cfg, task.task_id).state["projection"] == "cancelled" for task in tasks)


@pytest.mark.parametrize("slow_stage", ["selection", "descriptor", "context", "status"])
def test_audit_first_step_survives_slow_setup(tmp_path, monkeypatch, slow_stage):
    from types import SimpleNamespace

    from qqtools.plugins.qexp import doctor
    from qqtools.plugins.qexp.agent import context
    from qqtools.plugins.qexp.runtime import maintenance_service
    from qqtools.plugins.qexp.runtime.work_budget import InvocationLedger

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    now = [0]
    monkeypatch.setattr(
        maintenance_full_audit,
        "create_invocation_ledger",
        lambda limit: InvocationLedger(semantic_item_limit=limit, clock_ns=lambda: now[0]),
    )
    monkeypatch.setattr(
        maintenance_runtime, "create_invocation_ledger", maintenance_full_audit.create_invocation_ledger
    )
    initial = maintenance_full_audit.advance_full_audit(
        cfg, reservation_runtime_root=cfg.runtime_root, max_work_items=1
    )
    path, before = _maintenance_descriptor(cfg)

    def delay(function):
        def wrapped(*args, **kwargs):
            result = function(*args, **kwargs)
            now[0] += 51_000_000
            return result

        return wrapped

    if slow_stage == "selection":
        monkeypatch.setattr(maintenance_service, "select_due_work", delay(maintenance_service.select_due_work))
    elif slow_stage == "descriptor":
        monkeypatch.setattr(maintenance_full_audit, "_load_descriptor", delay(maintenance_full_audit._load_descriptor))
    elif slow_stage == "context":
        monkeypatch.setattr(
            context,
            "resolve_execution_context",
            delay(lambda _: SimpleNamespace(local_cfg=cfg, reservation_root=cfg.runtime_root)),
        )
    else:
        monkeypatch.setattr(doctor, "inspect_submission_control", delay(doctor.inspect_submission_control))

    for _ in range(3):
        if slow_stage == "selection":
            progress = maintenance_service._advance_outbox(cfg, reservation_runtime_root=cfg.runtime_root, max_scan=1)
        elif slow_stage in {"context", "status"}:
            progress = repair_metadata(
                cfg, reservation_runtime_root=None if slow_stage == "context" else cfg.runtime_root, max_work_items=1
            )
        else:
            progress = maintenance_full_audit.advance_full_audit(
                cfg, reservation_runtime_root=cfg.runtime_root, max_work_items=1
            )
        after = read_json(path)
        assert progress["budget"]["semantic_items_consumed"] == 1
        assert progress["budget"]["operations_consumed"] <= 256
        assert progress["budget"]["elapsed_ms"] >= 51
        assert progress["scope"] == initial["scope"]
        assert after["progress_revision"] > before["progress_revision"]
        assert (after["phase"], after["cursor"]) != (before["phase"], before["cursor"])
        before = after


@pytest.mark.parametrize("unavailable", ["deadline", "lock"])
def test_unexamined_audit_is_not_idle_or_meaningful_progress(tmp_path, monkeypatch, unavailable):
    from contextlib import contextmanager

    from qqtools.plugins.qexp.runtime import maintenance_service
    from qqtools.plugins.qexp.runtime.work_budget import InvocationLedger

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    now = [0]
    monkeypatch.setattr(
        maintenance_full_audit,
        "create_invocation_ledger",
        lambda limit: InvocationLedger(semantic_item_limit=limit, clock_ns=lambda: now[0]),
    )
    initial = maintenance_full_audit.advance_full_audit(
        cfg, reservation_runtime_root=cfg.runtime_root, max_work_items=1
    )
    generation = initial["scope"]["work_generation"]
    key = dict(kind="full_audit", target_id="project", work_generation=generation)
    before = read_work(cfg, **key)
    if unavailable == "deadline":

        def exhausted(limit):
            ledger = InvocationLedger(semantic_item_limit=limit, clock_ns=lambda: now[0])
            now[0] += 51_000_000
            return ledger

        monkeypatch.setattr(maintenance_full_audit, "create_invocation_ledger", exhausted)
    else:

        @contextmanager
        def busy(_cfg):
            yield False

        monkeypatch.setattr(maintenance_full_audit, "_repair_lock", busy)
    progress = maintenance_service._advance_outbox(cfg, reservation_runtime_root=cfg.runtime_root, max_scan=1)
    assert progress["maintenance_state"] not in {"idle", "completed"}
    assert progress["budget"]["semantic_items_consumed"] == 0
    assert read_work(cfg, **key) == before


@pytest.mark.parametrize("action", ["cancel", "remove"])
def test_group_coverage_wait_backs_off_and_resumes_with_cleared_failure(tmp_path, monkeypatch, action):
    from qqtools.plugins.qexp.commands.group import change_worker, group_control
    from qqtools.plugins.qexp.runtime import maintenance_service
    from qqtools.plugins.qexp.runtime.operation_store import locate_operation_path
    from qqtools.plugins.qexp.runtime.work_budget import InvocationLedger
    from qqtools.plugins.qexp.scheduling.offline_authority import cancel_task
    from tests.helpers.qexp_discovery import discover_group, isolated_group

    cfg = isolated_group(tmp_path, tail=0)
    task = submit(cfg, ["true"], group="experiment")
    if action == "cancel":
        operation_id = group_control(cfg, "experiment", "cancel")["cancellation_operation"]["operation_id"]
    else:
        cancel_task(cfg, task.task_id)
        operation_id = change_worker(cfg, "experiment", "g1", "remove")["worker_control"]["operation_id"]
    key = dict(kind="group_cancel", target_id=operation_id, work_generation=operation_id)
    path = locate_operation_path(cfg, "group_control", operation_id)
    monkeypatch.setattr(
        maintenance_full_audit,
        "create_invocation_ledger",
        lambda limit: InvocationLedger(semantic_item_limit=limit, clock_ns=lambda: 0),
    )
    update_work(
        cfg,
        **key,
        state="waiting",
        due_at="2000-01-01T00:00:00+00:00",
        retry_count=9,
        failure={"code": "maintenance_budget_unavailable"},
    )

    def advance_selected():
        for _ in range(32):
            result = maintenance_service._advance_outbox(cfg, reservation_runtime_root=cfg.runtime_root, max_scan=1)
            identity = result.get("descriptor_identity", result.get("descriptor", {}).get("identity", {}))
            if identity.get("target_id") == operation_id:
                return result
        pytest.fail("group control was not selected")

    # The first call may adopt a new control state; subsequent unchanged coverage
    # waits must retain progress evidence and back off instead of running hot.
    advance_selected()
    previous = read_work(cfg, **key)
    control_before = read_json(path)["group_control"]
    if action == "cancel":
        operation_before = path.read_bytes()
    from qqtools.plugins.qexp.runtime import maintenance_outbox

    wakes = []
    original_wake = maintenance_outbox.project_activation_transaction

    def capture_wake(cfg, reason):
        wakes.append(reason)
        return original_wake(cfg, reason)

    monkeypatch.setattr(maintenance_outbox, "project_activation_transaction", capture_wake)

    for second in (1, 3):
        monkeypatch.setattr(maintenance_outbox, "utc_now", lambda: f"2020-01-01T00:00:{second:02}Z")
        update_work(cfg, **key, due_at="2000-01-01T00:00:00+00:00")
        wakes.clear()
        before_revision = read_json(path)["meta"]["revision"]
        result = advance_selected()
        current = read_work(cfg, **key)
        assert result["maintenance_state"] == "waiting"
        assert current["retry_count"] == previous["retry_count"] + 1
        assert not wakes
        assert current["meaningful_progress_at"] == previous["meaningful_progress_at"]
        if action == "cancel":
            assert path.read_bytes() == operation_before
        else:
            assert read_json(path)["meta"]["revision"] > before_revision
        assert current["failure"]["code"] == "membership_coverage_pending"
        assert read_json(path)["group_control"]["discovery"] == control_before["discovery"]
        previous = current

    discover_group(cfg)
    update_work(cfg, **key, due_at="2000-01-01T00:00:00+00:00")
    result = advance_selected()
    current = read_work(cfg, **key)
    assert result["maintenance_state"] in {"running", "completed"}
    assert current["retry_count"] == 0
    assert current["failure"] is None


@pytest.mark.parametrize("publish_activation", [False, True])
def test_descriptor_failure_omission_preserves_and_explicit_none_clears(tmp_path, publish_activation):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    key = dict(kind="group_cancel", target_id="test-operation", work_generation="test-generation")
    prepare_work(cfg, **key, phase="reconcile")
    failure = {"code": "maintenance_budget_unavailable", "type": "TransientWait"}
    update_work(cfg, **key, failure=failure, publish_activation=publish_activation)
    update_work(cfg, **key, state="running", publish_activation=publish_activation)
    assert read_work(cfg, **key)["failure"] == failure
    update_work(cfg, **key, failure=None, publish_activation=publish_activation)
    assert read_work(cfg, **key)["failure"] is None


def test_audit_overrun_does_not_admit_a_second_step(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.runtime.work_budget import InvocationLedger

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    now = [0]
    monkeypatch.setattr(
        maintenance_full_audit,
        "create_invocation_ledger",
        lambda limit: InvocationLedger(semantic_item_limit=limit, clock_ns=lambda: now[0]),
    )
    maintenance_full_audit.advance_full_audit(cfg, reservation_runtime_root=cfg.runtime_root, max_work_items=1)
    original = maintenance_full_audit._load_descriptor

    def slow_load(*args, **kwargs):
        result = original(*args, **kwargs)
        now[0] += 51_000_000
        return result

    monkeypatch.setattr(maintenance_full_audit, "_load_descriptor", slow_load)
    progress = maintenance_full_audit.advance_full_audit(
        cfg, reservation_runtime_root=cfg.runtime_root, max_work_items=4
    )
    assert progress["budget"]["semantic_items_consumed"] == 1
    assert progress["budget"]["semantic_items_remaining"] == 3
    assert progress["budget"]["exhaustion_reason"] == "deadline"


@pytest.mark.parametrize("state", ["completed", "superseded", "intervention"])
def test_retirement_retains_failure_only_for_intervention(tmp_path, state):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    key = dict(kind="group_cancel", target_id="test-operation", work_generation="test-generation")
    prepare_work(cfg, **key, phase="reconcile")
    failure = {"code": "maintenance_budget_unavailable", "type": "TransientWait"}
    update_work(cfg, **key, failure=failure, retry_count=9)
    retire_work(cfg, **key, state=state, proof={"source": "test"})
    result = read_work(cfg, **key)
    assert result["state"] == state
    assert result["failure"] == (failure if state == "intervention" else None)
    assert result["retry_count"] == (9 if state == "intervention" else 0)


@pytest.mark.parametrize("wake", [True, False])
def test_prepare_activation_survives_handoff_deferral_and_preserves_later_schedule(tmp_path, wake):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    key = dict(kind="group_cancel", target_id="remove", work_generation="remove")
    prepared = prepare_work(cfg, **key)
    update_work(cfg, **key, state="prepared", due_at="2099-01-01T00:00:00Z", publish_activation=False)
    active = activate_work(cfg, prepared, publish_activation=wake)
    assert active["state"] == "pending"
    waiting = update_work(cfg, **key, state="waiting", retry_count=5, due_at="2099-01-01T00:00:00Z")
    assert activate_work(cfg, prepared, publish_activation=wake) == waiting


def test_active_operation_enumeration_is_hard_bounded(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    for index in range(65):
        write_active_operation(
            cfg,
            "cleanup",
            f"operation-{index:03d}",
            {"cleanup": {"state": "preparing"}},
        )

    paths = list(iter_active_operation_paths(cfg, "cleanup", limit=64))
    next_paths = list(iter_active_operation_paths(cfg, "cleanup", limit=64))

    assert len(paths) == 64
    active_directory = shared_paths(cfg.shared_root)["cleanup_active"]
    assert all(path.parent == active_directory for path in paths)
    assert len(next_paths) == 1
    assert not set(paths).intersection(next_paths)


@pytest.mark.parametrize("kind", ["availability", "group_control", "cleanup"])
def test_active_operation_cursor_finishes_a_cycle_without_scanning_archive(tmp_path: Path, kind: str) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    key = "availability_operation" if kind == "availability" else kind
    active = write_active_operation(cfg, kind, "current", {key: {"state": "prepared"}})
    archive = shared_paths(cfg.shared_root)[kind]
    atomic_replace(archive / "completed.json", {key: {"state": "completed"}})
    cursor: dict = {}
    assert list(iter_active_operation_paths(cfg, kind, limit=1, cursor=cursor)) == [active]
    assert list(iter_active_operation_paths(cfg, kind, limit=1, cursor=cursor)) == []
    assert cursor["cycle"] == 1
    assert list(iter_active_operation_paths(cfg, kind, limit=1, cursor=cursor)) == [active]


def test_full_audit_supersedes_completed_v2_and_repairs_crashed_pointers(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.runtime.project_format import project_id
    from qqtools.plugins.qexp.runtime.records import utc_now

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    now = utc_now()
    pid = project_id(cfg.shared_root)
    v2_generation = "historical-v2-audit"
    v2_identity = {
        "project_id": pid,
        "kind": "full_audit",
        "target_id": "project",
        "work_generation": v2_generation,
    }
    root = maintenance_full_audit._maintenance_root(cfg)
    root.mkdir(parents=True, exist_ok=True)
    v2_descriptor_path = root / f"{v2_generation}.json"
    pointer_path = root / "full-audit.current.json"
    v2_record = {
        "schema_version": 2,
        "identity": v2_identity,
        "capture_id": v2_generation,
        "source_capture": {"identity": pid, "epoch": None, "sequence": None},
        "source_revision": None,
        "build_identity": None,
        "state": "completed",
        "phase": "final_verification",
        "cursor": {},
        "progress_revision": 10,
        "completed_phases": list(maintenance_full_audit.V2_PHASES),
        "phase_evidence": {name: {"completed_at": now} for name in maintenance_full_audit.V2_PHASES},
        "prior_degraded_reasons": [],
        "last_progress_at": now,
        "meaningful_progress_at": now,
        "created_at": now,
        "due_at": now,
        "retry_count": 0,
        "failure": None,
    }
    atomic_replace(v2_descriptor_path, v2_record)
    # Simulate a crash after writing the completed v2 descriptor at rev 10 while pointer lagged at rev 9.
    atomic_replace(
        pointer_path,
        {
            "schema_version": 2,
            "identity": v2_identity,
            "descriptor_file": f"{v2_generation}.json",
            "progress_revision": 9,
        },
    )

    inspected = maintenance_full_audit.advance_full_audit(
        cfg,
        reservation_runtime_root=cfg.runtime_root,
        max_work_items=1,
        create_successor=False,
    )
    assert inspected["complete"] is True
    assert inspected["intervention"] is None
    repaired_v2_pointer = read_json(pointer_path)
    assert repaired_v2_pointer["schema_version"] == 2
    assert repaired_v2_pointer["progress_revision"] == 10

    superseded = maintenance_full_audit.advance_full_audit(
        cfg,
        reservation_runtime_root=cfg.runtime_root,
        max_work_items=1,
        create_successor=True,
    )
    assert superseded["intervention"] is None
    v3_generation = superseded["scope"]["work_generation"]
    assert v3_generation != v2_generation
    v3_pointer = read_json(pointer_path)
    assert v3_pointer["schema_version"] == 3
    v3_descriptor_path = root / v3_pointer["descriptor_file"]
    v3_record = read_json(v3_descriptor_path)
    assert v3_record["schema_version"] == 3
    assert read_json(v2_descriptor_path) == v2_record

    # Simulate a crash after advancing the v3 descriptor while its pointer lagged behind.
    stale_v3_revision = v3_record["progress_revision"]
    atomic_replace(v3_descriptor_path, {**v3_record, "progress_revision": stale_v3_revision + 1})
    with maintenance_full_audit._repair_lock(cfg) as acquired:
        assert acquired
        recovered_v3 = maintenance_full_audit._load_descriptor(cfg, maintenance_full_audit._read_pointer(cfg))
    assert recovered_v3["progress_revision"] == stale_v3_revision + 1
    repaired_v3_pointer = read_json(pointer_path)
    assert repaired_v3_pointer["schema_version"] == 3
    assert repaired_v3_pointer["progress_revision"] == stale_v3_revision + 1
