"""Unit tests for ``qexp_v2.app.queries`` foundation (models, facade, __init__)."""

from __future__ import annotations

import contextvars
import threading
from dataclasses import FrozenInstanceError, dataclass
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.app import queries as q_pkg
from qqtools.plugins.qexp.app.queries import (
    AgentDiagnosticsView,
    AgentStatusView,
    AttemptDetailView,
    AttemptSummaryView,
    BindingInspectView,
    CoverageEnvelope,
    CoverageState,
    DoctorCheckItem,
    GroupListView,
    GroupShowView,
    GroupWorkersView,
    HintAction,
    HistoryPageView,
    IntegrityVerifyView,
    MachineDetailView,
    MachineDoctorView,
    MachineListView,
    MachineStatusView,
    ObservationMeta,
    OperationInspectView,
    PrelaunchObservationView,
    ProgressView,
    ProjectDoctorView,
    ProjectStatusView,
    PsSummaryView,
    QueryFacade,
    QueueIdleSummary,
    QueueMachineSummary,
    QueueSharedPoolSummary,
    QueueView,
    ReadyIndexInspectView,
    ReservationsView,
    TaskAttemptsView,
    TaskListView,
    TaskLogRangeView,
    TaskPageView,
    TaskReadinessView,
    TaskShowView,
    TaskWhyView,
    UpgradeStatusView,
)
from qqtools.plugins.qexp.app.queries import models as q_models
from qqtools.plugins.qexp.kernel import ProofVerdict, ReasonRef, RuntimeId, ScopeKey, ValidationError
from qqtools.plugins.qexp.projections.coverage import vector as proj_vector
from qqtools.plugins.qexp.storage import DurableStore, LockHierarchy, LockKey, ReadOnlyViolationError, StrictJsonCodec


def _verified_cov() -> CoverageEnvelope:
    return CoverageEnvelope(state=CoverageState.VERIFIED, verdict=ProofVerdict.VERIFIED)


def _unverified_cov(code: str = "fence_lock_missing") -> CoverageEnvelope:
    return CoverageEnvelope(
        state=CoverageState.UNVERIFIED,
        verdict=ProofVerdict.UNVERIFIED,
        reason=ReasonRef(namespace="projections", code=code),
        dirty_scope_ids=(ScopeKey("obs:00"),),
    )


def _all_sample_viewmodels() -> list[Any]:
    cov = _verified_cov()
    unv = _unverified_cov()
    reason = ReasonRef(namespace="query", code="sample_note")
    hint = HintAction(label="Inspect", command="qexp show t1", reason=reason)
    meta = ObservationMeta(
        observed_at="2026-01-01T00:00:00Z",
        project_id="proj1",
        shared_root="/tmp/proj/.qexp",
        runtime_root="/tmp/rt",
        machine_name="m0",
        coverage=cov,
        warnings=("w1",),
    )
    prog = ProgressView(
        status="available",
        source="sdk",
        protocol_version=3,
        activity={"stage": "train", "current": 2, "total": 10},
        overall={"current": 1, "total": 2, "unit": "epoch"},
        metrics={"loss": 0.25},
        completeness={"complete": True, "omitted_metrics": 0, "reasons": []},
        reported_at="2026-01-01T00:00:00Z",
        advanced_at="2026-01-01T00:00:01Z",
        eta_seconds=12.5,
        reason=reason,
    )
    att_sum = AttemptSummaryView(
        attempt_id="t1-a1",
        task_id="t1",
        attempt_number=1,
        phase="running",
        machine_name="m0",
        lane="gpu",
        exit_code=0,
        reason=reason,
    )
    att_det = AttemptDetailView(
        attempt_id="t1-a1",
        task_id="t1",
        attempt_number=1,
        phase="running",
        machine_name="m0",
        lane="gpu",
        gpu_ids=(0, 1),
        cpu_slots=0,
        fencing_token=3,
        launch_id="launch-1",
        evidence={"intent_pending": False},
        progress=prog,
        reason=reason,
    )
    readiness = TaskReadinessView(
        task_id="t1",
        found=True,
        ready=True,
        coverage=cov,
        phase="queued",
        paused=False,
        group_name="g1",
        lane="gpu",
    )
    pool = QueueSharedPoolSummary(
        scope_key="ready:standalone",
        owner_key="standalone",
        bucket_name="gpu.1",
        lane="gpu",
        width=1,
        entry_count=2,
    )
    q_mach = QueueMachineSummary(
        machine_name="m0",
        registration_status="active",
        capacity_known=True,
        visible_gpus=(0,),
        usable_gpus=1,
        free_cpus=4,
        gather={"phase": "IDLE"},
        candidates=({"task_id": "t1"},),
    )
    idle = QueueIdleSummary(
        configured_enabled=True,
        capability_status="blocked",
        training_admission_impact="none",
        lease_phase="PREPARING",
        resolved_gpu_ids=(0,),
        blocking_reasons=(reason,),
        advisory_state="waiting",
        detail="waiting for idle delay",
        reason=reason,
    )
    chk = DoctorCheckItem(name="schema", status="ok", summary="Format-7", reason=reason)
    return [
        meta,
        hint,
        prog,
        att_sum,
        att_det,
        TaskShowView(
            task_id="t1",
            name="train",
            phase="running",
            coverage=cov,
            group_name="g1",
            lane="gpu",
            requested_gpus=2,
            queue_rank=1,
            placement_machines=("m0",),
            current_attempt=att_det,
            attempt_count=1,
            progress=prog,
            hints=(hint,),
            meta=meta,
        ),
        TaskListView(
            items=({"task_id": "t1"},), coverage=cov, total_matched=1, scanned_count=1, filters={"lane": "gpu"}
        ),
        TaskPageView(
            items=({"task_id": "t1"},), coverage=cov, next_cursor="c1", has_more=True, total_matched=2, scanned_count=2
        ),
        TaskWhyView(
            task_id="t1", phase="queued", coverage=unv, reasons=("dep_wait",), last_attempt=att_sum, hints=(hint,)
        ),
        TaskAttemptsView(task_id="t1", attempts=(att_sum,), coverage=cov, total_count=1),
        TaskLogRangeView(
            task_id="t1",
            attempt_id="t1-a1",
            log_path="/tmp/a.log",
            content="ok\n",
            offset=0,
            bytes_read=3,
            total_bytes=3,
            eof=True,
            coverage=cov,
        ),
        readiness,
        PsSummaryView(
            phase_counts={"running": 1},
            paused_queued_count=0,
            total_tasks=1,
            coverage=cov,
            active_sample=({"task_id": "t1"},),
            meta=meta,
        ),
        HistoryPageView(
            items=({"task_id": "t0"},), coverage=cov, next_cursor=None, has_more=False, total_matched=1, scanned_count=1
        ),
        ProjectStatusView(
            project_id="proj1",
            shared_root="/tmp/proj/.qexp",
            schema_format=7,
            coverage=cov,
            phase_counts={"queued": 1},
            total_tasks=1,
            registered_machines=("m0",),
            mount_qualified=True,
            readiness=(readiness,),
        ),
        pool,
        q_mach,
        idle,
        QueueView(
            coverage=cov,
            machines=(q_mach,),
            lanes={"gpu": ({"task_id": "t1"},)},
            owners={"standalone": ({"task_id": "t1"},)},
            paused_queued_task_ids=("t2",),
            shared_pools=(pool,),
            waiting_breakdown={"gpu_waiting": ("t1",)},
            gather_statuses=({"phase": "IDLE"},),
            gather_recommendations=("none",),
            idle_summary=idle,
            file_reads=2,
            task_hydrations=1,
            bytes_read=128,
        ),
        GroupListView(groups=({"name": "g1"},), coverage=cov, total_count=1),
        GroupShowView(
            group_name="g1",
            dispatch_state="active",
            coverage=cov,
            worker_count=1,
            workers=({"machine": "m0"},),
            phase_counts={"queued": 1},
        ),
        GroupWorkersView(group_name="g1", workers=({"machine": "m0"},), coverage=cov, total_count=1),
        MachineListView(machines=({"name": "m0"},), coverage=cov, total_count=1),
        MachineDetailView(
            machine_name="m0",
            coverage=cov,
            registration_status="active",
            snapshot_age_seconds=1.2,
            visible_gpus=(0, 1),
            usable_gpus=2,
            free_cpus=8,
            groups=("g1",),
            agent_state={"state": "active"},
        ),
        MachineStatusView(
            runtime_root="/tmp/rt",
            healthy=True,
            coverage=cov,
            machine_name="m0",
            agent_running=True,
            gpu_policy={"mode": "auto"},
            idle_summary=idle,
            held_gpu_ids=(0,),
            held_cpu_slots=2,
            reasons=(reason,),
        ),
        AgentStatusView(
            runtime_root="/tmp/rt",
            coverage=cov,
            lifecycle_state="ACTIVE",
            summary_health_state="healthy",
            telemetry_coverage="complete",
            pid=1234,
            sample_seq=5,
            lanes={"heartbeat": "healthy"},
            gpu_probe={"status": "ok"},
            idle_summary=idle,
            reasons=(reason,),
        ),
        AgentDiagnosticsView(
            runtime_root="/tmp/rt", mode="active", coverage=cov, items=({"code": "x"},), reasons=(reason,)
        ),
        ReservationsView(
            runtime_root="/tmp/rt",
            coverage=cov,
            held_gpu_ids=(0,),
            held_cpu_slots=2,
            hot_count=1,
            total_entries=1,
            by_project_gpus={"proj1": (0,)},
            by_project_cpus={"proj1": 2},
        ),
        chk,
        MachineDoctorView(runtime_root="/tmp/rt", healthy=True, coverage=cov, checks=(chk,), hints=(hint,)),
        ProjectDoctorView(
            shared_root="/tmp/proj/.qexp",
            healthy=True,
            coverage=cov,
            project_id="proj1",
            schema_format=7,
            checks=(chk,),
        ),
        IntegrityVerifyView(
            shared_root="/tmp/proj/.qexp", verified=True, coverage=cov, checks=(chk,), findings=({"ok": True},)
        ),
        BindingInspectView(
            runtime_root="/tmp/rt",
            coverage=cov,
            project_id="proj1",
            enabled=True,
            consistent=True,
            local_state={"enabled": True},
            shared_state={"status": "active"},
        ),
        OperationInspectView(
            operation_id="op1", coverage=cov, kind="submission", status="committed", detail={"count": 1}
        ),
        ReadyIndexInspectView(
            shared_root="/tmp/proj/.qexp",
            coverage=cov,
            owner_count=1,
            owners=({"owner": "standalone"},),
            dirty_scopes=("obs:00",),
            catalog_present=True,
        ),
        UpgradeStatusView(
            shared_root="/tmp/proj/.qexp",
            schema_format=7,
            active_upgrade=False,
            status="no_active_upgrade",
            coverage=cov,
            message="Format-7",
        ),
        PrelaunchObservationView(
            project_id="proj1",
            attempt_id="t1-a1",
            status="clear",
            coverage=cov,
            intent_pending=False,
            evidence={"ok": True},
        ),
    ]


def test_coverage_reexport_identity_zero_duplication() -> None:
    assert q_models.CoverageEnvelope is proj_vector.CoverageEnvelope
    assert q_models.CoverageState is proj_vector.CoverageState
    assert q_pkg.CoverageEnvelope is proj_vector.CoverageEnvelope
    assert q_pkg.CoverageState is proj_vector.CoverageState


def test_all_viewmodels_frozen_and_strict_json_serializable() -> None:
    codec = StrictJsonCodec()
    models = _all_sample_viewmodels()
    assert len(models) == 37

    for vm in models:
        # Frozen dataclass immutability
        first_field = next(iter(vm.__dataclass_fields__))
        with pytest.raises(FrozenInstanceError):
            setattr(vm, first_field, None)

        # Canonical serialization via to_dict() + StrictJsonCodec
        payload = vm.to_dict()
        assert type(payload) is dict
        encoded = codec.encode_canonical_bytes(payload)
        decoded = codec.decode_object(encoded, max_bytes=65_536)
        assert decoded == payload

    # Deep immutability on nested mapping fields
    ps = PsSummaryView(
        phase_counts={"running": 1},
        paused_queued_count=0,
        total_tasks=1,
        coverage=_verified_cov(),
        active_sample=({"task_id": "t1", "nested": {"k": [1, 2]}},),
    )
    with pytest.raises(TypeError):
        ps.phase_counts["running"] = 99  # type: ignore[index]
    with pytest.raises(TypeError):
        ps.active_sample[0]["task_id"] = "mutated"  # type: ignore[index]
    assert type(ps.active_sample[0]["nested"]["k"]) is tuple


def test_viewmodel_validation_rejects_invalid_types_and_missing_fields() -> None:
    cov = _verified_cov()
    with pytest.raises(TypeError):
        TaskShowView(task_id="t1", name="train", phase="queued")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        TaskShowView(task_id="", name="train", phase="queued", coverage=cov)
    with pytest.raises(ValidationError):
        TaskShowView(task_id="t1", name="train", phase="queued", coverage=cov, requested_gpus=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TaskShowView(task_id="t1", name="train", phase="queued", coverage="bad")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ProgressView(status="available", eta_seconds=float("nan"))
    with pytest.raises(ValidationError):
        ProgressView(status="available", metrics={"bad": float("inf")})
    with pytest.raises(ValidationError):
        HintAction(label="Go", reason="not-a-reason-ref")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        PsSummaryView(phase_counts={"queued": True}, paused_queued_count=0, total_tasks=0, coverage=cov)  # type: ignore[dict-item]
    with pytest.raises(ValidationError):
        ReservationsView(runtime_root="/tmp/rt", coverage=cov, held_gpu_ids=(-1,))
    # Non-string mapping key mixed with string key must raise ValidationError (not TypeError from sorted()).
    with pytest.raises(ValidationError):
        PsSummaryView(
            phase_counts={"queued": 1, 2: 3},  # type: ignore[dict-item]
            paused_queued_count=0,
            total_tasks=0,
            coverage=cov,
        )
    # Reversed union spelling (None | str) and typing.Union resolve cleanly via get_type_hints.

    @dataclass(frozen=True, slots=True)
    class _ReversedUnionView(q_models._ViewModelBase):
        label: None | str = None
        count: int | None = None

    assert _ReversedUnionView().label is None
    assert _ReversedUnionView(label="ok", count=3).to_dict() == {"label": "ok", "count": 3}
    with pytest.raises(ValidationError):
        _ReversedUnionView(label=123)  # type: ignore[arg-type]


def test_query_facade_process_wide_guard_blocks_main_and_worker_threads(tmp_path: Path) -> None:
    store = DurableStore()
    locks = LockHierarchy()
    facade = QueryFacade(
        tmp_path / "rt", shared_root=tmp_path / ".qexp", process_wide_guard=True, store=store, locks=locks
    )

    thread_error: list[BaseException] = []

    def _run() -> None:
        with pytest.raises(ReadOnlyViolationError):
            store.atomic_replace_json(tmp_path / "blocked.json", {"a": 1}, max_bytes=1024)
        with pytest.raises(ReadOnlyViolationError):
            store.ensure_directory(tmp_path / "blocked_dir")
        key = LockKey("shared", 10, tmp_path / ".qexp" / "locks" / "schema.lock")
        with pytest.raises(ReadOnlyViolationError):
            with locks.exclusive(key, create=True):
                pass

        def _worker() -> None:
            try:
                store.atomic_replace_json(tmp_path / "blocked_thread.json", {"a": 1}, max_bytes=1024)
            except BaseException as exc:  # noqa: BLE001
                thread_error.append(exc)

        t = threading.Thread(target=_worker)
        t.start()
        t.join(timeout=5.0)

    facade.run_read_only(_run)
    assert len(thread_error) == 1
    assert isinstance(thread_error[0], ReadOnlyViolationError)
    assert not (tmp_path / "blocked.json").exists()
    assert not (tmp_path / "blocked_thread.json").exists()
    assert not (tmp_path / "blocked_dir").exists()
    assert not (tmp_path / ".qexp").exists()


def test_query_facade_scoped_guard_propagates_only_via_copy_context(tmp_path: Path) -> None:
    store = DurableStore()
    facade = QueryFacade(tmp_path / "rt", shared_root=tmp_path / ".qexp", process_wide_guard=False, store=store)

    propagated_errors: list[BaseException] = []
    unscoped_ok: list[bool] = []

    def _inside_scoped() -> None:
        with pytest.raises(ReadOnlyViolationError):
            store.atomic_replace_json(tmp_path / "scoped_main.json", {"x": 1}, max_bytes=1024)

        runner = facade.capture_read_only_runner()
        ctx = contextvars.copy_context()

        def _with_runner() -> None:
            try:
                runner(store.atomic_replace_json, tmp_path / "scoped_t1.json", {"x": 1}, max_bytes=1024)
            except BaseException as exc:  # noqa: BLE001
                propagated_errors.append(exc)

        def _with_ctx() -> None:
            try:
                facade.run_in_thread_context(
                    ctx,
                    store.atomic_replace_json,
                    tmp_path / "scoped_t2.json",
                    {"x": 1},
                    max_bytes=1024,
                )
            except BaseException as exc:  # noqa: BLE001
                propagated_errors.append(exc)

        def _without_ctx() -> None:
            store.atomic_replace_json(tmp_path / "unscoped.json", {"ok": True}, max_bytes=1024)
            unscoped_ok.append(True)

        threads = [threading.Thread(target=fn) for fn in (_with_runner, _with_ctx, _without_ctx)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

    facade.run_read_only(_inside_scoped)
    assert len(propagated_errors) == 2
    assert all(isinstance(err, ReadOnlyViolationError) for err in propagated_errors)
    assert unscoped_ok == [True]
    assert not (tmp_path / "scoped_main.json").exists()
    assert not (tmp_path / "scoped_t1.json").exists()
    assert not (tmp_path / "scoped_t2.json").exists()
    assert (tmp_path / "unscoped.json").exists()


def test_query_facade_runner_enforces_guard_even_from_unguarded_or_empty_context(tmp_path: Path) -> None:
    store = DurableStore()
    facade = QueryFacade(tmp_path / "rt", shared_root=tmp_path / ".qexp", process_wide_guard=False, store=store)

    unguarded_runner = facade.capture_read_only_runner()
    with pytest.raises(ReadOnlyViolationError):
        unguarded_runner(store.atomic_replace_json, tmp_path / "should_block_1.json", {"x": 1}, max_bytes=1024)

    empty_ctx = contextvars.Context()
    with pytest.raises(ReadOnlyViolationError):
        facade.run_in_thread_context(
            empty_ctx,
            store.atomic_replace_json,
            tmp_path / "should_block_2.json",
            {"x": 1},
            max_bytes=1024,
        )

    assert not (tmp_path / "should_block_1.json").exists()
    assert not (tmp_path / "should_block_2.json").exists()


def test_query_facade_captured_runner_supports_overlapping_threads(tmp_path: Path) -> None:
    store = DurableStore()
    facade = QueryFacade(tmp_path / "rt", shared_root=tmp_path / ".qexp", process_wide_guard=False, store=store)
    barrier = threading.Barrier(2, timeout=5.0)
    errors: list[BaseException] = []
    results: list[str] = []

    def _run_parent() -> None:
        runner = facade.capture_read_only_runner()

        def _task(idx: int) -> None:
            barrier.wait()
            try:
                store.atomic_replace_json(tmp_path / f"overlap_{idx}.json", {"i": idx}, max_bytes=1024)
            except ReadOnlyViolationError:
                results.append(f"blocked:{idx}")

        def _worker(idx: int) -> None:
            try:
                runner(_task, idx)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t1 = threading.Thread(target=_worker, args=(1,))
        t2 = threading.Thread(target=_worker, args=(2,))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

    facade.run_read_only(_run_parent)
    assert errors == []
    assert sorted(results) == ["blocked:1", "blocked:2"]
    assert not (tmp_path / "overlap_1.json").exists()
    assert not (tmp_path / "overlap_2.json").exists()


def test_query_facade_shared_lock_readonly_missing_creates_nothing(tmp_path: Path) -> None:
    missing_root = tmp_path / "absent_project" / ".qexp"
    lock_path = missing_root / "locks" / "schema.lock"
    key = LockKey("shared", 10, lock_path)
    facade = QueryFacade(shared_root=missing_root)

    with facade.read_only_context():
        with facade.shared_lock_readonly(key) as acq:
            assert acq.acquired is False
            assert acq.is_missing is True
            cov = facade.coverage_for_lock_failure(acq, scope_keys=(ScopeKey("obs:00"),))

    assert cov is not None
    assert cov.state is CoverageState.UNVERIFIED
    assert cov.verdict is ProofVerdict.UNVERIFIED
    assert cov.reason == ReasonRef(namespace="projections", code="fence_lock_missing")
    assert cov.dirty_scope_ids == (ScopeKey("obs:00"),)
    assert not lock_path.exists()
    assert not missing_root.exists()

    # Reject local-domain lock key
    local_key = LockKey("local", 40, tmp_path / "rt" / "locks" / "local_admission.lock")
    with pytest.raises(ValidationError):
        facade.shared_lock_readonly(local_key)


def test_query_facade_coverage_helpers_and_collaborators(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    sh = tmp_path / ".qexp"
    seen: list[tuple[Path, RuntimeId]] = []

    def _fake_factory(root: Path, rid: RuntimeId) -> str:
        seen.append((root, rid))
        return f"port:{rid.value}"

    facade = QueryFacade(rt, shared_root=sh, oneshot_port_factory=_fake_factory)
    assert facade.runtime_root == rt
    assert facade.shared_root == sh
    assert facade.process_wide_guard is True

    assert facade.verified_coverage().state is CoverageState.VERIFIED
    inc = facade.incomplete_coverage(state=CoverageState.PARTIAL, omitted_count=3)
    assert inc.state is CoverageState.PARTIAL
    assert inc.omitted_count == 3
    with pytest.raises(ValidationError):
        facade.incomplete_coverage(state=CoverageState.VERIFIED)

    layout = facade.project_layout()
    assert layout.shared_root == sh
    assert facade.project_reader() is not None
    assert facade.observation_query_store() is not None
    assert facade.queue_engine() is not None

    occ, lease_obs = facade.capacity_observe_readonly(allow_volatile_for_test=True)
    assert occ.total_record_count == 0
    assert lease_obs.present is False

    rid = RuntimeId("a" * 64)
    assert facade.oneshot_port(runtime_id=rid) == f"port:{rid.value}"
    assert seen == [(rt, rid)]

    assert not rt.exists()
    assert not sh.exists()


def test_page_views_construct_cleanly_without_zero_arg_super() -> None:
    import ast
    import inspect
    import textwrap

    from qqtools.plugins.qexp.app.queries.models import _PageView

    cov = _verified_cov()
    meta = ObservationMeta(observed_at="2026-12-22T00:00:00Z", project_id="proj1", coverage=cov)

    hp = HistoryPageView(
        items=({"task_id": "t0"},),
        coverage=cov,
        meta=meta,
        next_cursor="c1",
        has_more=True,
        total_matched=5,
        scanned_count=2,
        stop_reason="page_full",
        phase_filter="succeeded",
        group_filter="exp-a",
        page_size=20,
    )
    assert hp.stop_reason == "page_full"
    assert hp.items[0]["task_id"] == "t0"

    tp = TaskPageView(
        items=({"task_id": "t1"},),
        coverage=cov,
        meta=meta,
        stop_reason="exhausted",
    )
    assert tp.stop_reason == "exhausted"
    assert tp.items[0]["task_id"] == "t1"

    with pytest.raises(ValidationError) as exc_info:
        HistoryPageView(items=(), coverage=cov, stop_reason="bogus")
    assert exc_info.value.code == "invalid_stop_reason"

    tree = ast.parse(textwrap.dedent(inspect.getsource(_PageView.__post_init__)))
    super_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "super"
    ]
    assert super_calls == []
