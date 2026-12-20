from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).parents[4]
RUNTIME_ROOT = PROJECT_ROOT / "src/qqtools/plugins/qexp/runtime"


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.add(node.module)
            else:
                imports.update(alias.name for alias in node.names)
    return imports


def test_shared_maintenance_steps_have_narrow_named_contracts() -> None:
    from qqtools.plugins.qexp.runtime import maintenance_steps

    assert tuple(inspect.signature(maintenance_steps.advance_rank_authority_step).parameters) == (
        "cfg",
        "cursor",
    )
    assert tuple(inspect.signature(maintenance_steps.advance_ready_v3_step).parameters) == (
        "cfg",
        "cursor",
        "prior_degraded_reasons",
    )
    assert tuple(inspect.signature(maintenance_steps.advance_task_observation_step).parameters) == (
        "cfg",
        "cursor",
    )
    assert tuple(inspect.signature(maintenance_steps.advance_submission_control_step).parameters) == (
        "cfg",
        "cursor",
    )

    assert tuple(maintenance_steps.RankAuthorityStepResult.__dataclass_fields__) == (
        "cursor",
        "completed",
        "repaired",
        "blocked",
        "failure",
        "meaningful_progress",
    )
    assert tuple(maintenance_steps.ReadyV3StepResult.__dataclass_fields__) == (
        "cursor",
        "completed",
        "repaired",
        "blocked",
        "failure",
        "prior_degraded_reasons",
        "build_identity",
        "meaningful_progress",
    )
    assert tuple(maintenance_steps.TaskObservationStepResult.__dataclass_fields__) == (
        "cursor",
        "completed",
        "detail",
        "failure",
        "meaningful_progress",
    )
    assert tuple(maintenance_steps.SubmissionControlStepResult.__dataclass_fields__) == (
        "cursor",
        "completed",
        "detail",
        "failure",
        "meaningful_progress",
    )


def test_maintenance_facade_exposes_the_distinct_orchestration_owners() -> None:
    from qqtools.plugins.qexp.runtime import maintenance, maintenance_full_audit, maintenance_service

    assert maintenance.advance_full_audit is maintenance_full_audit.advance_full_audit
    assert maintenance.create_invocation_ledger is maintenance_full_audit.create_invocation_ledger
    assert maintenance.advance_maintenance_work is maintenance_service.advance_maintenance_work
    assert set(maintenance.__all__) == {
        "CONTEXT_RESOLUTION_OPERATIONS",
        "FULL_AUDIT_OPERATION_RESERVATION",
        "PHASES",
        "PHASE_OPERATION_RESERVATIONS",
        "advance_full_audit",
        "advance_maintenance_work",
        "create_invocation_ledger",
    }


def test_maintenance_orchestration_dependency_direction_is_acyclic() -> None:
    facade_imports = _imports(RUNTIME_ROOT / "maintenance.py")
    audit_imports = _imports(RUNTIME_ROOT / "maintenance_full_audit.py")
    service_imports = _imports(RUNTIME_ROOT / "maintenance_service.py")

    assert {"maintenance_full_audit", "maintenance_service"} <= facade_imports
    assert "maintenance_service" not in audit_imports
    assert "maintenance" not in audit_imports
    assert "maintenance_full_audit" in service_imports
    assert "maintenance" not in service_imports


def test_maintenance_service_uses_only_narrow_full_audit_interfaces() -> None:
    service_path = RUNTIME_ROOT / "maintenance_service.py"
    tree = ast.parse(service_path.read_text(encoding="utf-8"), filename=str(service_path))

    referenced = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "maintenance_full_audit"
    }

    assert referenced == {
        "FULL_AUDIT_OPERATION_RESERVATION",
        "PHASE_OPERATION_RESERVATIONS",
        "advance_full_audit",
        "create_invocation_ledger",
    }


def test_outbox_full_audit_delegates_with_the_service_invocation_ledger(monkeypatch, tmp_path) -> None:
    from qqtools.plugins.qexp.runtime import maintenance_full_audit, maintenance_service

    descriptor = {
        "identity": {
            "project_id": "project",
            "kind": "full_audit",
            "target_id": "project",
            "work_generation": "generation",
        },
        "state": "running",
        "phase": "submission",
        "cursor": {},
        "due_at": "2000-01-01T00:00:00+00:00",
    }
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        maintenance_service,
        "select_due_work",
        lambda _cfg, *, max_scan, include_idle_blocking=False: {
            "descriptor": descriptor,
            "more": False,
            "next_due_at": None,
        },
    )

    def advance(_cfg, **kwargs):
        captured.update(kwargs)
        assert kwargs["admission"].ledger is kwargs["ledger"]
        assert kwargs["ledger"].operations_reserved == maintenance_full_audit.FULL_AUDIT_OPERATION_RESERVATION
        kwargs["admission"].release()
        return {"maintenance_state": "running", "phase": "cleanup", "cursor": {"offset": 1}}

    monkeypatch.setattr(maintenance_full_audit, "advance_full_audit", advance)
    monkeypatch.setattr(maintenance_service, "update_work", lambda *_args, **_kwargs: None)

    result = maintenance_service.advance_maintenance_work(
        SimpleNamespace(shared_root=tmp_path),
        reservation_runtime_root=None,
    )

    ledger = captured["ledger"]
    assert ledger.semantic_item_limit == 1
    assert captured == {
        "reservation_runtime_root": None,
        "max_work_items": 1,
        "ledger": ledger,
        "admission": captured["admission"],
        "create_if_missing": False,
        "create_successor": False,
        "create_successor_on_change": True,
    }
    assert result["maintenance_state"] == "running"


def test_ready_v3_step_copies_caller_owned_continuation(monkeypatch) -> None:
    from qqtools.plugins.qexp.runtime import maintenance_steps

    cursor = {"mode": "audit", "offset": 7}
    degraded_reasons = ["existing"]
    monkeypatch.setattr(maintenance_steps.ReadyIndex, "inspect_health", lambda _self: [])

    result = maintenance_steps.advance_ready_v3_step(
        SimpleNamespace(shared_root=Path("/unused")),
        cursor=cursor,
        prior_degraded_reasons=degraded_reasons,
    )

    assert result.completed is True
    assert result.cursor == {}
    assert result.prior_degraded_reasons == ("existing",)
    assert cursor == {"mode": "audit", "offset": 7}
    assert degraded_reasons == ["existing"]


def test_orphan_progress_override_survives_checkpoint_failure_path() -> None:
    from qqtools.plugins.qexp.runtime import maintenance_full_audit

    step = maintenance_full_audit.FullAuditStepResult(
        cursor={"orphan": {"stage": "process"}},
        completed=False,
        repaired=(),
        blocked=(),
        failure=None,
        detail=None,
        meaningful_progress=False,
    )

    assert not maintenance_full_audit._cursor_made_meaningful_progress(
        step,
        current_cursor=step.cursor,
        previous_cursor={"orphan": {"stage": "attempt"}},
    )


def test_observation_step_reports_progress_without_cursor_change(monkeypatch) -> None:
    from qqtools.plugins.qexp.runtime import maintenance_steps

    class Maintenance:
        def __init__(self, _cfg) -> None:
            self.closed = False

        def advance(self) -> dict[str, object]:
            return {"state": "building", "processed": 1}

        def close(self) -> None:
            self.closed = True

    cursor = {"requested": True}
    monkeypatch.setattr(maintenance_steps, "inspect_observation", lambda _cfg: {"state": "building"})
    monkeypatch.setattr(maintenance_steps, "ObservationMaintenance", Maintenance)

    result = maintenance_steps.advance_task_observation_step(object(), cursor=cursor)

    assert result.cursor == cursor
    assert result.completed is False
    assert result.meaningful_progress is True
    assert result.detail["processed"] == 1
    assert cursor == {"requested": True}


def test_ready_v3_step_preserves_detected_reason_when_transient_recovery_fails(monkeypatch) -> None:
    from qqtools.plugins.qexp.runtime import maintenance_full_audit, maintenance_steps

    issue = "ready_v3_dirty_markers"
    cfg = SimpleNamespace(shared_root=Path("/unused"))
    record = {"cursor": {"mode": "dirty"}, "prior_degraded_reasons": []}
    monkeypatch.setattr(
        maintenance_steps.ReadyIndex,
        "inspect_health",
        lambda _self: [SimpleNamespace(code=issue)],
    )
    monkeypatch.setattr(
        maintenance_steps.ReadyIndex,
        "recover_dirty",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(BlockingIOError(11, "transient lock contention")),
    )

    with pytest.raises(BlockingIOError, match="transient lock contention"):
        maintenance_full_audit._advance_ready_v3_phase(cfg, record)

    assert record["prior_degraded_reasons"] == [issue]


def test_maintenance_domain_owners_do_not_import_command_or_repair_orchestration() -> None:
    step_owner_forbidden = {
        "doctor",
        "commands",
        "commands.cleanup",
        "qqtools.plugins.qexp.doctor",
        "qqtools.plugins.qexp.commands",
        "qqtools.plugins.qexp.commands.cleanup",
    }

    for filename in ("maintenance_steps.py", "cleanup_maintenance.py"):
        imports = _imports(RUNTIME_ROOT / filename)
        assert not imports & step_owner_forbidden, (
            f"{filename} reverses into command/repair orchestration: {sorted(imports & step_owner_forbidden)}"
        )

    facade_forbidden = {
        "doctor",
        "commands.cleanup",
        "qqtools.plugins.qexp.doctor",
        "qqtools.plugins.qexp.commands.cleanup",
    }
    imports = _imports(RUNTIME_ROOT / "maintenance.py")
    assert not imports & facade_forbidden, (
        f"maintenance.py reverses into repair/cleanup orchestration: {sorted(imports & facade_forbidden)}"
    )


@pytest.mark.parametrize("delay_stage", ["selection", "handoff"])
@pytest.mark.parametrize("operation_limit", [256, 32])
def test_outbox_admits_one_step_before_slow_selection(monkeypatch, delay_stage, operation_limit):
    from qqtools.plugins.qexp.runtime import maintenance_full_audit, maintenance_service
    from qqtools.plugins.qexp.runtime.work_budget import InvocationLedger

    now = [0]
    ledger = InvocationLedger(semantic_item_limit=1, operation_limit=operation_limit, clock_ns=lambda: now[0])
    descriptor = {
        "identity": {"kind": "group_cancel", "target_id": "operation", "work_generation": "operation"},
        "progress_revision": 1,
        "state": "prepared" if delay_stage == "handoff" else "running",
        "phase": "reconcile",
        "cursor": {},
        "retry_count": 191,
    }
    updates = []
    advances = []

    def delay(stage):
        if stage == delay_stage:
            now[0] += 51_000_000

    def select(_cfg, *, max_scan, include_idle_blocking=False):
        delay("selection")
        return {"descriptor": descriptor}

    def committed(*_args):
        delay("handoff")
        return True

    def advance(*_args, **_kwargs):
        advances.append(True)
        return {"state": "running", "meaningful_progress": True}

    monkeypatch.setattr(maintenance_full_audit, "create_invocation_ledger", lambda _: ledger)
    monkeypatch.setattr(maintenance_service, "select_due_work", select)
    monkeypatch.setattr(maintenance_service, "_prepared_truth_committed", committed)
    monkeypatch.setattr(
        maintenance_service, "activate_work", lambda *args, **kwargs: {**descriptor, "state": "pending"}
    )
    monkeypatch.setattr(maintenance_service, "_advance_operation_work", advance)
    monkeypatch.setattr(maintenance_service, "read_work", lambda *args, **kwargs: descriptor)

    def update(cfg, **kwargs):
        updates.append(kwargs)
        return {**descriptor, **kwargs}

    monkeypatch.setattr(maintenance_service, "update_work", update)

    result = maintenance_service._advance_outbox(None, reservation_runtime_root=None, max_scan=1)

    if operation_limit == 256:
        assert advances == [True]
        assert result["maintenance_state"] == "running"
        assert result["budget"]["semantic_items_consumed"] == 1
        assert result["budget"]["operations_consumed"] == 144
        assert result["budget"]["deadline_overrun_ms"] == 1
        assert updates[-1]["retry_count"] == 0
        assert updates[-1]["failure"] is None
    else:
        assert advances == []
        assert result["maintenance_state"] == "pending"
        assert result["budget"]["exhaustion_reason"] == "operations"
        assert not updates
    assert ledger.operations_reserved == 0


@pytest.mark.parametrize("has_descriptor", [False, True])
def test_outbox_releases_unused_admission_without_running_uncommitted_work(monkeypatch, has_descriptor):
    from qqtools.plugins.qexp.runtime import maintenance_full_audit, maintenance_service
    from qqtools.plugins.qexp.runtime.work_budget import InvocationLedger

    ledger = InvocationLedger(semantic_item_limit=1)
    descriptor = {
        "identity": {"kind": "group_cancel", "target_id": "operation", "work_generation": "operation"},
        "progress_revision": 1,
        "state": "prepared",
        "phase": "operation",
        "cursor": {},
    }
    monkeypatch.setattr(maintenance_full_audit, "create_invocation_ledger", lambda _: ledger)
    monkeypatch.setattr(
        maintenance_service,
        "select_due_work",
        lambda *args, **kwargs: {"descriptor": descriptor if has_descriptor else None},
    )
    monkeypatch.setattr(maintenance_service, "_prepared_truth_committed", lambda *args: False)
    monkeypatch.setattr(maintenance_service, "update_work", lambda *args, **kwargs: {**descriptor, **kwargs})

    result = maintenance_service._advance_outbox(None, reservation_runtime_root=None, max_scan=1)

    assert result["maintenance_state"] == ("waiting" if has_descriptor else "idle")
    assert result["idle_blocking"] is False
    assert result["budget"]["semantic_items_consumed"] == 0
    assert result["budget"]["operations_remaining"] == 224
    assert ledger.operations_reserved == 0


def test_group_step_preserves_early_schedule_and_rejects_replayed_due_retry(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from qqtools.plugins.qexp import init_shared_root
    from qqtools.plugins.qexp.runtime import group_control_step
    from qqtools.plugins.qexp.runtime.group_control_step import GroupControlStep
    from qqtools.plugins.qexp.runtime.maintenance_outbox import read_work, update_work

    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "runtime")
    operation = {"meta": {}, "group_control": {"operation_id": "remove", "state": "waiting_ack"}}
    key = dict(kind="group_cancel", target_id="remove", work_generation="remove")
    GroupControlStep.admit(cfg, operation).settle(cfg, operation)
    future = update_work(cfg, **key, due_at="2099-01-01T00:00:00Z")
    early = GroupControlStep.admit(cfg, operation)
    assert not early.due
    for _ in range(2):
        early.settle(cfg, operation)
        assert read_work(cfg, **key) == future

    class AfterDeadline(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2099, 1, 2, tzinfo=timezone.utc)

    monkeypatch.setattr(group_control_step, "datetime", AfterDeadline)
    early.settle(cfg, operation)
    assert read_work(cfg, **key) == future
    due = GroupControlStep.admit(cfg, operation)
    competing = GroupControlStep.admit(cfg, operation)
    due.settle(cfg, operation)
    settled = read_work(cfg, **key)
    assert settled["retry_count"] == future["retry_count"] + 1
    for stale in (early, competing, due):
        stale.settle(cfg, operation)
        assert read_work(cfg, **key) == settled


def test_cleanup_capture_roots_requires_bound_resolver_for_managed_cleanup(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.runtime import cleanup_maintenance
    from qqtools.plugins.qexp.runtime.maintenance_hooks import _CURRENT_HOOKS, MaintenanceHooks, maintenance_hooks

    cfg = SimpleNamespace(runtime_root=tmp_path / "project-runtime")
    token = _CURRENT_HOOKS.set(MaintenanceHooks())
    try:
        with pytest.raises(RuntimeError, match="capture_roots_resolver"):
            cleanup_maintenance._cleanup_capture_roots(cfg, tmp_path / "machine-runtime")
        assert cleanup_maintenance._cleanup_capture_roots(cfg, None) == [cfg.runtime_root]
        assert cleanup_maintenance._cleanup_capture_roots(cfg, cfg.runtime_root) == [cfg.runtime_root]
        expected = [cfg.runtime_root, tmp_path / "legacy-runtime"]
        with maintenance_hooks(capture_roots_resolver=lambda _cfg, _root: expected):
            assert cleanup_maintenance._cleanup_capture_roots(cfg, tmp_path / "machine-runtime") == expected
    finally:
        _CURRENT_HOOKS.reset(token)


@pytest.mark.parametrize("outcome", ["waiting", "running", "intervention", "completed", "handoff", "no_budget"])
@pytest.mark.parametrize("winner", ["running", "waiting", "completed"])
def test_cleanup_slice_cannot_overwrite_peer_revision(monkeypatch, outcome, winner):
    from qqtools.plugins.qexp.runtime import maintenance_full_audit, maintenance_service
    from qqtools.plugins.qexp.runtime.work_budget import InvocationLedger

    if outcome == "no_budget":
        monkeypatch.setattr(
            maintenance_full_audit,
            "create_invocation_ledger",
            lambda _: InvocationLedger(semantic_item_limit=1, operation_limit=32),
        )
    if outcome == "handoff":
        monkeypatch.setattr(maintenance_service, "_prepared_truth_committed", lambda *args: False)

    descriptor = {
        "identity": {"kind": "cleanup", "target_id": "op", "work_generation": "op"},
        "progress_revision": 7,
        "state": "prepared" if outcome == "handoff" else "running",
        "phase": "operation",
        "cursor": {"operation_key": "task"},
        "retry_count": 0,
    }
    monkeypatch.setattr(maintenance_service, "select_due_work", lambda *a, **kw: {"descriptor": descriptor})
    monkeypatch.setattr(
        maintenance_service,
        "_advance_operation_work",
        lambda *a, **kw: {"state": outcome, "reason": "cleanup_acknowledgement_pending"},
    )
    monkeypatch.setattr(maintenance_service, "read_work", lambda *a, **kw: descriptor)
    writes = []

    def peer_advanced(cfg, **kwargs):
        writes.append(kwargs["expected_revision"])
        return {
            **descriptor,
            "progress_revision": 8,
            "state": winner,
            "cursor": {"peer": 8},
            "due_at": "2030-01-01T00:00:00Z",
        }

    monkeypatch.setattr(maintenance_service, "update_work", peer_advanced)
    monkeypatch.setattr(maintenance_service, "retire_work", peer_advanced)
    result = maintenance_service._advance_outbox(None, reservation_runtime_root=None, max_scan=1)
    if outcome == "no_budget":
        assert writes == []
        assert result["maintenance_state"] == "waiting"
        assert result["idle_blocking"] is True
        assert result["more"] is False
        assert result["next_due_at"] is not None
        return
    assert writes == [7]
    assert result["maintenance_state"] == winner
    assert result["cursor"] == {"peer": 8}
    assert result["idle_blocking"] is (winner == "waiting")
    if winner == "waiting":
        assert result["next_due_at"] == "2030-01-01T00:00:00Z"


def _write_full_audit_state(
    cfg,
    *,
    generation: str,
    schema_version: int,
    state: str,
    completed_phases: list[str],
    phase: str,
    progress_revision: int,
    pointer_schema_version: int | None = None,
    pointer_progress_revision: int | None = None,
    failure: dict[str, str] | None = None,
) -> tuple[Path, Path, dict, dict]:
    from qqtools.plugins.qexp.runtime import maintenance_full_audit
    from qqtools.plugins.qexp.runtime.project_format import project_id
    from qqtools.plugins.qexp.runtime.records import utc_now
    from qqtools.plugins.qexp.runtime.store import atomic_replace

    now = utc_now()
    pid = project_id(cfg.shared_root)
    identity = {
        "project_id": pid,
        "kind": "full_audit",
        "target_id": "project",
        "work_generation": generation,
    }
    record = {
        "schema_version": schema_version,
        "identity": identity,
        "capture_id": generation,
        "source_capture": {"identity": pid, "epoch": None, "sequence": None},
        "source_revision": None,
        "build_identity": None,
        "state": state,
        "phase": phase,
        "cursor": {},
        "progress_revision": progress_revision,
        "completed_phases": list(completed_phases),
        "phase_evidence": {name: {"completed_at": now} for name in completed_phases},
        "prior_degraded_reasons": [],
        "last_progress_at": now,
        "meaningful_progress_at": now,
        "created_at": now,
        "due_at": now,
        "retry_count": 0,
        "failure": failure,
    }
    pointer = {
        "schema_version": schema_version if pointer_schema_version is None else pointer_schema_version,
        "identity": identity,
        "descriptor_file": f"{generation}.json",
        "progress_revision": progress_revision if pointer_progress_revision is None else pointer_progress_revision,
    }
    root = maintenance_full_audit._maintenance_root(cfg)
    root.mkdir(parents=True, exist_ok=True)
    descriptor_path = root / f"{generation}.json"
    pointer_path = root / "full-audit.current.json"
    atomic_replace(descriptor_path, record)
    atomic_replace(pointer_path, pointer)
    return pointer_path, descriptor_path, pointer, record


def test_full_audit_schema_v3_removes_orphan_recovery_phase() -> None:
    from qqtools.plugins.qexp.runtime import maintenance_full_audit

    assert maintenance_full_audit.DESCRIPTOR_SCHEMA_VERSION == 3
    assert maintenance_full_audit.V2_DESCRIPTOR_SCHEMA_VERSION == 2
    assert len(maintenance_full_audit.PHASES) == 8
    assert "orphan_recovery" not in maintenance_full_audit.PHASES
    assert len(maintenance_full_audit.V2_PHASES) == 9
    assert "orphan_recovery" in maintenance_full_audit.V2_PHASES
    assert "orphan_recovery" not in maintenance_full_audit.PHASE_OPERATION_RESERVATIONS


def test_completed_v2_descriptor_is_readable_and_superseded_by_v3(tmp_path: Path) -> None:
    from qqtools.plugins.qexp import init_shared_root
    from qqtools.plugins.qexp.runtime import maintenance_full_audit
    from qqtools.plugins.qexp.runtime.store import read_json

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    pointer_path, v2_path, v2_pointer, v2_record = _write_full_audit_state(
        cfg,
        generation="legacy-v2-done",
        schema_version=2,
        state="completed",
        completed_phases=list(maintenance_full_audit.V2_PHASES),
        phase="final_verification",
        progress_revision=12,
    )

    inspected = maintenance_full_audit.advance_full_audit(
        cfg,
        reservation_runtime_root=cfg.runtime_root,
        max_work_items=1,
        create_successor=False,
    )
    assert inspected["complete"] is True
    assert inspected["maintenance_state"] == "completed"
    assert inspected["intervention"] is None
    assert inspected["scope"]["work_generation"] == "legacy-v2-done"
    assert read_json(pointer_path) == v2_pointer
    assert read_json(v2_path) == v2_record

    superseded = maintenance_full_audit.advance_full_audit(
        cfg,
        reservation_runtime_root=cfg.runtime_root,
        max_work_items=1,
        create_successor=True,
    )
    assert superseded["intervention"] is None
    new_generation = superseded["scope"]["work_generation"]
    assert new_generation != "legacy-v2-done"
    new_pointer = read_json(pointer_path)
    assert new_pointer["schema_version"] == 3
    assert new_pointer["descriptor_file"] == f"{new_generation}.json"
    new_descriptor = read_json(pointer_path.parent / new_pointer["descriptor_file"])
    assert new_descriptor["schema_version"] == 3
    assert "orphan_recovery" not in new_descriptor["completed_phases"]
    assert read_json(v2_path) == v2_record


@pytest.mark.parametrize("state", ["pending", "running", "waiting", "intervention"])
def test_nonterminal_v2_descriptor_fails_closed_without_migration(tmp_path: Path, state: str) -> None:
    from qqtools.plugins.qexp import init_shared_root
    from qqtools.plugins.qexp.runtime import maintenance_full_audit
    from qqtools.plugins.qexp.runtime.store import read_json

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    failure = {"code": "orphan_recovery_stalled", "phase": "orphan_recovery", "type": "Intervention"}
    pointer_path, v2_path, v2_pointer, v2_record = _write_full_audit_state(
        cfg,
        generation=f"legacy-v2-{state}",
        schema_version=2,
        state=state,
        completed_phases=list(maintenance_full_audit.V2_PHASES[:3]),
        phase="orphan_recovery",
        progress_revision=5,
        failure=failure if state == "intervention" else None,
    )

    progress = maintenance_full_audit.advance_full_audit(
        cfg,
        reservation_runtime_root=cfg.runtime_root,
        max_work_items=1,
        create_successor=True,
    )
    assert progress["complete"] is False
    assert progress["maintenance_state"] == "intervention"
    assert progress["blocked"] == ["maintenance_descriptor_v2_nonterminal"]
    assert progress["intervention"]["code"] == "maintenance_descriptor_v2_nonterminal"
    assert "v1.4.11" in progress["intervention"]["message"]
    assert "v1.4.12" in progress["intervention"]["message"]
    assert "fresh v3 audit" not in progress["intervention"]["message"]
    assert read_json(pointer_path) == v2_pointer
    assert read_json(v2_path) == v2_record


@pytest.mark.parametrize("schema_version", [2, 3])
@pytest.mark.parametrize("drift", ["stale_revision", "mismatched_schema"])
def test_stale_pointer_repair_preserves_target_descriptor_schema_version(
    tmp_path: Path, schema_version: int, drift: str
) -> None:
    from qqtools.plugins.qexp import init_shared_root
    from qqtools.plugins.qexp.runtime import maintenance_full_audit
    from qqtools.plugins.qexp.runtime.store import read_json

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    phases = maintenance_full_audit.V2_PHASES if schema_version == 2 else maintenance_full_audit.PHASES
    pointer_schema = schema_version if drift == "stale_revision" else (3 if schema_version == 2 else 2)
    pointer_revision = 8 if drift == "stale_revision" else 9
    pointer_path, _descriptor_path, _pointer, record = _write_full_audit_state(
        cfg,
        generation=f"repair-v{schema_version}-{drift}",
        schema_version=schema_version,
        state="completed",
        completed_phases=list(phases),
        phase="final_verification",
        progress_revision=9,
        pointer_schema_version=pointer_schema,
        pointer_progress_revision=pointer_revision,
    )

    with maintenance_full_audit._repair_lock(cfg) as acquired:
        assert acquired
        pointer = maintenance_full_audit._read_pointer(cfg)
        assert pointer is not None
        loaded = maintenance_full_audit._load_descriptor(cfg, pointer)

    assert loaded == record
    repaired_pointer = read_json(pointer_path)
    assert repaired_pointer["schema_version"] == schema_version
    assert repaired_pointer["progress_revision"] == 9
    assert pointer["schema_version"] == schema_version
    assert pointer["progress_revision"] == 9


def test_corrupt_schema_v2_descriptor_with_terminal_phases_remains_untrusted(tmp_path: Path) -> None:
    from qqtools.plugins.qexp import init_shared_root
    from qqtools.plugins.qexp.runtime import maintenance_full_audit

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    _write_full_audit_state(
        cfg,
        generation="legacy-v2-corrupt",
        schema_version=2,
        state="running",
        completed_phases=list(maintenance_full_audit.V2_PHASES),
        phase="final_verification",
        progress_revision=9,
    )

    progress = maintenance_full_audit.advance_full_audit(
        cfg,
        reservation_runtime_root=cfg.runtime_root,
        max_work_items=1,
        create_successor=True,
    )
    assert progress["complete"] is False
    assert progress["maintenance_state"] == "intervention"
    assert progress["blocked"] == ["maintenance_descriptor_untrusted"]
    assert progress["intervention"]["code"] == "maintenance_descriptor_untrusted"


@pytest.mark.parametrize("interrupt_at", ["before_descriptor", "before_pointer"])
def test_v2_to_v3_successor_recovers_after_publication_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt_at: str
) -> None:
    """Crash between work publication, v3 descriptor write, and pointer swap recovers cleanly."""
    from qqtools.plugins.qexp import init_shared_root
    from qqtools.plugins.qexp.runtime import maintenance_full_audit
    from qqtools.plugins.qexp.runtime.store import read_json

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    pointer_path, v2_path, v2_pointer, v2_record = _write_full_audit_state(
        cfg,
        generation="legacy-v2-done",
        schema_version=2,
        state="completed",
        completed_phases=list(maintenance_full_audit.V2_PHASES),
        phase="final_verification",
        progress_revision=9,
    )

    real_write_record = maintenance_full_audit._write_record
    real_publish_pointer = maintenance_full_audit._publish_pointer
    written_descriptors: list[Path] = []
    if interrupt_at == "before_descriptor":

        def crash_before_descriptor(path: Path, record: dict[str, object]) -> None:
            raise RuntimeError("simulated crash after work publication before v3 descriptor write")

        monkeypatch.setattr(maintenance_full_audit, "_write_record", crash_before_descriptor)
    else:

        def track_and_write(path: Path, record: dict[str, object]) -> None:
            written_descriptors.append(path)
            real_write_record(path, record)

        def crash_before_pointer(target_cfg: object, record: dict[str, object]) -> None:
            raise RuntimeError("simulated crash after v3 descriptor write before pointer swap")

        monkeypatch.setattr(maintenance_full_audit, "_write_record", track_and_write)
        monkeypatch.setattr(maintenance_full_audit, "_publish_pointer", crash_before_pointer)

    interrupted = maintenance_full_audit.advance_full_audit(
        cfg,
        reservation_runtime_root=cfg.runtime_root,
        max_work_items=1,
        create_successor=True,
    )
    assert interrupted["blocked"] == ["maintenance_descriptor_failed"]

    assert read_json(pointer_path) == v2_pointer
    assert read_json(v2_path) == v2_record
    if interrupt_at == "before_pointer":
        assert len(written_descriptors) == 1
        assert written_descriptors[0].exists()
        assert written_descriptors[0] != v2_path

    monkeypatch.setattr(maintenance_full_audit, "_write_record", real_write_record)
    monkeypatch.setattr(maintenance_full_audit, "_publish_pointer", real_publish_pointer)

    recovered = maintenance_full_audit.advance_full_audit(
        cfg,
        reservation_runtime_root=cfg.runtime_root,
        max_work_items=1,
        create_successor=True,
    )
    assert "maintenance_descriptor_untrusted" not in recovered["blocked"]
    assert recovered["scope"]["work_generation"] != "legacy-v2-done"
    new_pointer = read_json(pointer_path)
    assert new_pointer["schema_version"] == 3
    assert new_pointer["identity"]["work_generation"] == recovered["scope"]["work_generation"]
    assert read_json(v2_path) == v2_record
