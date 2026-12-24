"""Regression tests for Round-2 CLI/Control-Plane Audit Wave 3 (queries & views)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.app.cli.output import RenderContext, views_admin, views_queue, views_task
from qqtools.plugins.qexp.app.cli.output.components import strip_ansi
from qqtools.plugins.qexp.app.queries import CoverageState, QueryFacade
from qqtools.plugins.qexp.app.queries.groups import list_groups_page, show_group
from qqtools.plugins.qexp.app.queries.summary import _enrich_ps_rows
from qqtools.plugins.qexp.app.queries.tasks import (
    enrich_task_list_records,
    inspect_task,
    list_task_attempts,
    list_tasks_page,
)
from qqtools.plugins.qexp.kernel.models import TaskPlacement
from qqtools.plugins.qexp.project.task_cell import (
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
    TxDecisionRecord,
    TxDecisionTable,
)
from qqtools.plugins.qexp.projections.coverage import MonotonicDelta
from qqtools.plugins.qexp.projections.observation import ObservationIndex, ObservationRow

_CTX = RenderContext(color=False, unicode=False, terminal_width=140, details=True)
_PID = kernel.ProjectId("proj-r2-audit")
_UTC_DT = datetime(2026, 12, 24, 5, 0, 0, tzinfo=timezone.utc)
_UTC = "2026-12-24T05:00:00Z"
_DIG = kernel.Digest(storage.canonical_json_digest({"spec": "test"}))


def _actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.CLI,
        machine_name=kernel.MachineName("m1"),
    )


def _init_project(
    tmp_path: Path,
) -> tuple[project.ProjectStore, project.ProjectLayout, QueryFacade, storage.DurableStore]:
    root = tmp_path / "shared" / ".qexp"
    rt = tmp_path / "rt"
    rt.mkdir(parents=True, exist_ok=True)
    store = storage.DurableStore()
    proj = project.ProjectStore(root, storage=store, require_class_a_for_multiwriter=False)
    proj.initialize_project(actor=_actor(), project_id=_PID, updated_at=_UTC_DT)
    facade = QueryFacade(rt, shared_root=root, process_wide_guard=False, store=store)
    return proj, proj.layout, facade, store


def _write_task(proj: project.ProjectStore, store: storage.DurableStore, task: TaskAggregate) -> None:
    cells = TaskCellStore(proj.layout, storage=store, locks=proj.locks)
    project_tx = proj._services().project_tx
    init_tx = kernel.TxId(f"tx-init-{task.task_id.value}")
    res = cells.publish_task_via_tx(
        project_tx,
        task.task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=init_tx,
        build_update=lambda _cur: cells.prepare_overflows(task, tx_id=init_tx) + ((),),
        actor=_actor(),
    )
    assert res.outcome == "won"


def _write_group(
    proj: project.ProjectStore,
    store: storage.DurableStore,
    name: str,
    *,
    dispatch_state: str = "active",
    worker_set: dict[str, Any] | None = None,
) -> None:
    gname = kernel.GroupName(name)
    proj.create_group(gname, worker_set=worker_set, actor=_actor(), updated_at=_UTC_DT)
    if dispatch_state == "paused":
        proj.pause_group(gname, actor=_actor(), updated_at=_UTC_DT)


def _make_task(
    tid: str,
    *,
    phase: str = "queued",
    name: str = "t",
    group: str | None = None,
    phase_changed_at: str = _UTC,
    depends_on_task_ids: tuple[kernel.TaskId, ...] = (),
    depends_on_blob_ref: str | None = None,
    tx_decisions: TxDecisionTable | None = None,
) -> TaskAggregate:
    return TaskAggregate(
        task_id=kernel.TaskId(tid),
        name=name,
        phase=phase,
        group_name=kernel.GroupName(group) if group else None,
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/tmp",
            spec_digest=_DIG,
            inline_spec={"command": ["echo", "hi"]},
        ),
        scheduling=TaskSchedulingState(queue_rank=1),
        placement=TaskPlacement(mode=kernel.PlacementMode.GROUP),
        created_at=_UTC,
        updated_at=_UTC,
        phase_changed_at=phase_changed_at,
        depends_on_task_ids=depends_on_task_ids,
        depends_on_blob_ref=depends_on_blob_ref,
        tx_decisions=tx_decisions or TxDecisionTable(),
        rev=kernel.Revision(1),
    )


# #11: inspect_task does not expose historical attempt as current_attempt when queued for retry.
def test_r2_11_inspect_task_queued_retry_does_not_pin_historical_attempt(tmp_path: Path) -> None:
    proj, layout, facade, store = _init_project(tmp_path)
    tid = kernel.TaskId("000000000001")
    aid1 = kernel.AttemptId(tid, 1)
    att_rel = f"attempts/{tid.value}/1.final.json"
    att_path = layout.shared_root / att_rel
    att_path.parent.mkdir(parents=True, exist_ok=True)
    att_payload = {
        "schema_format": project.FORMAT_VERSION,
        "kind": "attempt_archive",
        "task_id": tid.value,
        "attempt_id": aid1.value,
        "attempt_number": 1,
        "phase": "failed",
        "final": True,
        "fencing_token": 1,
        "machine_name": "m1",
        "exit_code": 1,
    }
    att_path.write_text(json.dumps(att_payload), encoding="utf-8")
    tx_dec = TxDecisionTable(
        hot={
            "tx-1": TxDecisionRecord(
                tx_id=kernel.TxId("tx-1"),
                subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                op_kind="finalize",
                rev=1,
                outcome="committed",
                commit_nonce="n1",
                input_digest=_DIG,
                summary={
                    "final_archive_ref": att_rel,
                    "attempt_id": aid1.value,
                    "fencing_token": 1,
                    "terminal_phase": "failed",
                },
            )
        }
    )
    _write_task(proj, store, _make_task(tid.value, phase="queued", tx_decisions=tx_dec))

    view = inspect_task(facade, tid, enable_pull=False)
    assert view.phase == "queued"
    assert view.attempt_count == 1
    assert view.current_attempt is None

    tid2 = kernel.TaskId("000000000002")
    aid2 = kernel.AttemptId(tid2, 1)
    att2_rel = f"attempts/{tid2.value}/1.final.json"
    att2_path = layout.shared_root / att2_rel
    att2_path.parent.mkdir(parents=True, exist_ok=True)
    att2_path.write_text(
        json.dumps({**att_payload, "task_id": tid2.value, "attempt_id": aid2.value}),
        encoding="utf-8",
    )
    tx_dec2 = TxDecisionTable(
        hot={
            "tx-1": TxDecisionRecord(
                tx_id=kernel.TxId("tx-1"),
                subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                op_kind="finalize",
                rev=1,
                outcome="committed",
                commit_nonce="n2",
                input_digest=_DIG,
                summary={
                    "final_archive_ref": att2_rel,
                    "attempt_id": aid2.value,
                    "fencing_token": 1,
                    "terminal_phase": "failed",
                },
            )
        }
    )
    _write_task(proj, store, _make_task(tid2.value, phase="failed", tx_decisions=tx_dec2))
    term_view = inspect_task(facade, tid2, enable_pull=False)
    assert term_view.current_attempt is not None
    assert term_view.current_attempt.attempt_id == aid2.value


# #16: Spilled blob dependencies resolve in enrich_task_list_records and _enrich_ps_rows.
def test_r2_16_spilled_dependencies_resolve_in_task_list_and_ps(tmp_path: Path) -> None:
    proj, layout, facade, store = _init_project(tmp_path)
    dep_failed = _make_task("0000000000d1", phase="failed")
    dep_ok = _make_task("0000000000d2", phase="succeeded")
    _write_task(proj, store, dep_failed)
    _write_task(proj, store, dep_ok)

    tid = kernel.TaskId("0000000000t1")
    blob_payload = {
        "schema_format": project.FORMAT_VERSION,
        "kind": "task_depends_on",
        "task_id": tid.value,
        "depends_on_task_ids": [dep_failed.task_id.value, dep_ok.task_id.value],
    }
    blob_bytes = storage.canonical_json_bytes(blob_payload, max_bytes=65536, record_type="task_depends_on")
    blob_dig = storage.canonical_json_digest(blob_payload)
    blob_rel = f"blobs/{blob_dig}.json"
    blob_path = layout.shared_root / blob_rel
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    blob_path.write_bytes(blob_bytes)

    task = _make_task(tid.value, phase="queued", depends_on_task_ids=(), depends_on_blob_ref=blob_rel)
    _write_task(proj, store, task)

    enriched = enrich_task_list_records(facade, layout.shared_root, [{"task_id": tid.value, "phase": "queued"}])
    assert len(enriched) == 1
    assert enriched[0]["depends_on_task_ids"] == [dep_failed.task_id.value, dep_ok.task_id.value]
    assert enriched[0]["dependency_state"] == "blocked"
    assert enriched[0]["dependency_reasons"] == [{"task_id": dep_failed.task_id.value, "reason": "prerequisite_failed"}]

    reader = facade.project_reader(layout.shared_root)
    ps_rows = facade.run_read_only(
        lambda: _enrich_ps_rows(
            facade,
            layout,
            reader,
            [
                {
                    "task_id": tid.value,
                    "phase": "queued",
                    "source_task_rev": 1,
                    "current_attempt_id": None,
                }
            ],
            budget=[10],
        )
    )
    assert ps_rows[0]["blocking_dependencies"] == (dep_failed.task_id.value,)
    assert ps_rows[0]["reason"] == "dependencies_blocked"


# #19: Dry-run preview masks generated task IDs and displays manifest keys & depends_on_keys.
def test_r2_19_dry_run_preview_masks_generated_ids_and_shows_keys() -> None:
    payload: dict[str, Any] = {
        "outcome": "preview",
        "mode": "file",
        "preview": {
            "item_count": 2,
            "target_group": "g1",
            "tasks": [
                {
                    "task_id": "secret-internal-id-1",
                    "key": "prep",
                    "name": "prepare-data",
                    "requested_gpus": 1,
                    "placement": {"mode": "any", "machines": []},
                    "command": ["python", "prep.py"],
                    "depends_on_task_ids": [],
                    "depends_on_keys": [],
                    "sources": {"task_id": "generated"},
                },
                {
                    "task_id": None,
                    "key": "train",
                    "name": "train-model",
                    "requested_gpus": 2,
                    "placement": {"mode": "any", "machines": []},
                    "command": ["python", "train.py"],
                    "depends_on_task_ids": ["000000000099"],
                    "depends_on_keys": ["prep"],
                    "sources": {"task_id": "generated"},
                },
            ],
        },
    }
    rendered = strip_ansi(views_task.render_submission(payload, _CTX))
    assert "secret-internal-id-1" not in rendered
    assert "id=<generated>" in rendered
    assert "key=prep" in rendered
    assert "key=train" in rendered
    assert "keys: prep" in rendered
    assert "tasks: 000000000099" in rendered


# #25 & #26: group list bounded pagination, unreadable entry tolerance, filter-bound cursor, and wake visibility.
def test_r2_25_and_26_group_list_pagination_and_wake_visibility(tmp_path: Path) -> None:
    proj, layout, facade, store = _init_project(tmp_path)
    _write_group(proj, store, "g-alpha", dispatch_state="active")
    _write_group(proj, store, "g-bad", dispatch_state="active")
    bad_dir = layout.group_dir(kernel.GroupName("g-bad"))
    for p in bad_dir.iterdir():
        if p.is_file():
            p.write_text("{corrupt json", encoding="utf-8")
    _write_group(proj, store, "g-zeta", dispatch_state="paused", worker_set={})

    # Paging with --all: page 1 has g-alpha, skips g-bad without stopping prematurely, has_more=True.
    p1 = list_groups_page(facade, page_size=1, all_groups=True)
    assert [g["group_name"] for g in p1["items"]] == ["g-alpha"]
    assert "groups" not in p1
    assert p1["total_count"] is None
    assert p1["has_more"] is True
    assert p1["stop_reason"] == "page_full"
    assert p1["next_cursor"] is not None
    assert p1["consistency"] in {"partial", "verified"}

    p2 = list_groups_page(facade, page_size=1, cursor=p1["next_cursor"], all_groups=True)
    assert [g["group_name"] for g in p2["items"]] == ["g-zeta"]
    assert p2["has_more"] is False
    assert p2["stop_reason"] == "exhausted"

    # Strict candidate_limit is respected independently of page_size.
    capped = list_groups_page(facade, page_size=10, candidate_limit=1, all_groups=True)
    assert capped["scanned_count"] == 1
    assert capped["stop_reason"] == "budget_exhausted"
    assert capped["has_more"] is True
    assert capped["next_cursor"] is not None

    # Filter-bound cursor rejects reuse under different filters.
    with pytest.raises(kernel.ValidationError):
        list_groups_page(facade, page_size=1, cursor=p1["next_cursor"], all_groups=False)

    # Human rendering preserves original flags in continuation command.
    rendered = strip_ansi(views_queue.render_group_list(p1, _CTX))
    assert "--cursor" in rendered
    assert "qexp group list --all --page-size 1 --cursor" in rendered

    # #26: wake_group bumps hints/activity.json without creating a hints/group-wake sidecar;
    # paused/workerless groups stay visible by default (no 7-day read-time TTL).
    from qqtools.plugins.qexp.app.commands.group_ops import wake_group

    wake_res = wake_group(layout.shared_root, "g-zeta", allow_volatile_for_test=True, activate_cb=lambda _p: None)
    assert wake_res.group_name == "g-zeta"
    assert not (layout.shared_root / "hints" / "group-wake" / "g-zeta.json").exists()
    assert (layout.shared_root / "hints" / "activity.json").exists()

    default_all = list_groups_page(facade, page_size=10)
    assert [g["group_name"] for g in default_all["items"]] == ["g-alpha", "g-zeta"]


# #27: Unreadable group show distinguishes from group_not_found and retains partial member summary.
def test_r2_27_unreadable_group_show_error_propagation(tmp_path: Path) -> None:
    proj, layout, facade, store = _init_project(tmp_path)
    missing = show_group(facade, "missing-grp")
    assert missing.reason is not None
    assert missing.reason.code == "group_not_found"

    _write_group(proj, store, "corrupt-grp", dispatch_state="active")
    bad_dir = layout.group_dir(kernel.GroupName("corrupt-grp"))
    for p in bad_dir.iterdir():
        if p.is_file():
            p.write_text("{not valid json", encoding="utf-8")
    corrupt = show_group(facade, "corrupt-grp")
    assert corrupt.coverage.state is CoverageState.UNVERIFIED
    assert corrupt.reason is not None
    assert corrupt.reason.code != "group_not_found"
    assert "group_unreadable" in corrupt.warnings
    assert corrupt.phase_counts == {}


def test_r2_28_latest_budget_exhaustion_and_mixed_timestamps(tmp_path: Path) -> None:
    proj, layout, facade, store = _init_project(tmp_path)
    idx = ObservationIndex(layout, project_id=_PID, storage=store, locks=proj.locks, project_store=proj)
    for idx_i in range(project.OBSERVATION_SHARD_COUNT):
        sk = kernel.ScopeKey(f"obs:{idx_i:02x}")
        tx_init = kernel.TxId(f"obs-init-m-{idx_i:02x}")
        touch = project.ScopeTouch(
            sk, "task", f"init-m-{idx_i:02x}", 1, "upsert", kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION
        )
        proj.bump_scope_fences(project.BumpScopeFencesRequest((touch,), tx_init, _UTC_DT), actor=_actor())
        idx.apply_task_deltas(sk, tx_init, (), actor=_actor())
    # Mixed ISO representations: Z vs +00:00 vs fractional seconds.
    # Lexicographically "02:00:00Z" > "02:00:00.500Z" is FALSE ('Z' > '.'), so raw string sort gets it wrong.
    mixed = [
        ("0000000000a1", "2026-12-24T02:00:00Z"),
        ("0000000000a2", "2026-12-24T02:00:00.500Z"),
        ("0000000000a3", "2026-12-24T02:00:00.250+00:00"),
    ]
    for tid_s, ts in mixed:
        row = ObservationRow(
            task_id=tid_s,
            tombstone_bit=0,
            submission_op_id=None,
            name="m",
            phase="queued",
            group_name=None,
            paused=False,
            lane="gpu",
            requested_gpus=1,
            requested_cpus=None,
            queue_rank=1,
            created_at=ts,
            phase_changed_at=ts,
            claim_machine=None,
            current_attempt_id=None,
            source_task_rev=1,
        )
        sk = project.observation_shard_scope_key(kernel.TaskId(tid_s))
        tx = kernel.TxId(f"obs-m-{tid_s}")
        touch = project.ScopeTouch(sk, "task", tid_s, 1, "upsert", kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION)
        proj.bump_scope_fences(project.BumpScopeFencesRequest((touch,), tx, _UTC_DT), actor=_actor())
        idx.apply_task_deltas(sk, tx, (MonotonicDelta(tx, tid_s, (1, 0), "upsert", 0, row.to_dict()),), actor=_actor())

    full = list_tasks_page(facade, order="latest", page_size=3)
    assert [r["task_id"] for r in full.items] == ["0000000000a2", "0000000000a3", "0000000000a1"]

    # Item budget exhaustion: never emit a global-order continuation cursor from an incomplete scan.
    import time

    item_budget = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=1,
            operations_limit=10_000,
            bytes_limit=10_000_000,
            soft_deadline_ms=30_000,
            minimum_batch_size=1,
            initial_batch_size=1,
        ),
        clock_ns=time.monotonic_ns,
    )
    capped = list_tasks_page(facade, order="latest", page_size=3, budget=item_budget)
    assert len(capped.items) == 1
    assert capped.stop_reason == "budget_exhausted"
    assert capped.next_cursor is None
    assert capped.has_more is False


# #28: task list --order latest sorts globally across all items and binds order to cursor.
def test_r2_28_task_list_order_latest_global_sort_and_cursor_binding(tmp_path: Path) -> None:
    proj, layout, facade, store = _init_project(tmp_path)
    idx = ObservationIndex(layout, project_id=_PID, storage=store, locks=proj.locks, project_store=proj)
    for idx_i in range(project.OBSERVATION_SHARD_COUNT):
        sk = kernel.ScopeKey(f"obs:{idx_i:02x}")
        tx_init = kernel.TxId(f"obs-init-{idx_i:02x}")
        touch = project.ScopeTouch(
            sk, "task", f"init-{idx_i:02x}", 1, "upsert", kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION
        )
        proj.bump_scope_fences(project.BumpScopeFencesRequest((touch,), tx_init, _UTC_DT), actor=_actor())
        idx.apply_task_deltas(sk, tx_init, (), actor=_actor())
    rows = [
        ObservationRow(
            task_id="000000000001",
            tombstone_bit=0,
            submission_op_id=None,
            name="old",
            phase="queued",
            group_name=None,
            paused=False,
            lane="gpu",
            requested_gpus=1,
            requested_cpus=None,
            queue_rank=1,
            created_at="2026-12-24T01:00:00Z",
            phase_changed_at="2026-12-24T01:00:00Z",
            claim_machine=None,
            current_attempt_id=None,
            source_task_rev=1,
        ),
        ObservationRow(
            task_id="000000000002",
            tombstone_bit=0,
            submission_op_id=None,
            name="newest",
            phase="queued",
            group_name=None,
            paused=False,
            lane="gpu",
            requested_gpus=1,
            requested_cpus=None,
            queue_rank=1,
            created_at="2026-12-24T03:00:00Z",
            phase_changed_at="2026-12-24T03:00:00Z",
            claim_machine=None,
            current_attempt_id=None,
            source_task_rev=1,
        ),
        ObservationRow(
            task_id="000000000003",
            tombstone_bit=0,
            submission_op_id=None,
            name="middle",
            phase="queued",
            group_name=None,
            paused=False,
            lane="gpu",
            requested_gpus=1,
            requested_cpus=None,
            queue_rank=1,
            created_at="2026-12-24T02:00:00Z",
            phase_changed_at="2026-12-24T02:00:00Z",
            claim_machine=None,
            current_attempt_id=None,
            source_task_rev=1,
        ),
    ]
    for row in rows:
        sk = project.observation_shard_scope_key(kernel.TaskId(row.task_id))
        tx = kernel.TxId(f"obs-row-{row.task_id}")
        touch = project.ScopeTouch(sk, "task", row.task_id, 1, "upsert", kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION)
        proj.bump_scope_fences(project.BumpScopeFencesRequest((touch,), tx, _UTC_DT), actor=_actor())
        delta = MonotonicDelta(tx, row.task_id, (1, 0), "upsert", 0, row.to_dict())
        idx.apply_task_deltas(sk, tx, (delta,), actor=_actor())

    p1 = list_tasks_page(facade, order="latest", page_size=1)
    assert [r["task_id"] for r in p1.items] == ["000000000002"]
    assert p1.has_more is True
    assert p1.next_cursor is not None

    p2 = list_tasks_page(facade, order="latest", page_size=1, cursor=p1.next_cursor)
    assert [r["task_id"] for r in p2.items] == ["000000000003"]

    # Cursor created under order="latest" is rejected when reused under order="task-id".
    bad = list_tasks_page(facade, order="task-id", page_size=1, cursor=p1.next_cursor)
    assert bad.items == ()
    assert bad.coverage.state is not CoverageState.VERIFIED


# #29: aligned presets, queue-rank field, and strict separation of location vs claimed-machine.
def test_r2_29_task_view_progress_preset_and_queue_rank() -> None:
    items = [
        {
            "task_id": "000000000001",
            "phase": "running",
            "name": "train",
            "group_name": "g1",
            "queue_rank": 7,
            "claim_machine": "claim-node-1",
            "location": "attempt-node-9",
            "progress": {
                "status": "available",
                "overall": {"label": "Run", "current": 2, "total": 4, "unit": "stage"},
                "activity": {"label": "Train", "current": 5, "total": 10, "unit": "epoch"},
                "reported_at": "2026-12-24T04:59:50Z",
                "eta_seconds": 30.0,
                "metrics": {"loss": 0.25},
            },
        }
    ]
    assert views_task._TASK_LIST_VIEW_PRESETS["progress"] == (
        "task",
        "state",
        "overall-progress",
        "activity",
        "report-age",
        "location",
    )
    assert views_task._TASK_LIST_VIEW_PRESETS["placement"] == (
        "task",
        "state",
        "requested-gpus",
        "placement",
        "queue-rank",
        "paused",
        "location",
    )
    assert views_task._TASK_LIST_VIEW_PRESETS["overall"] == (
        "task",
        "state",
        "overall-progress",
        "location",
    )
    prog_out = strip_ansi(views_task._task_table(items, views_task._style(_CTX), empty_message="none", view="progress"))
    assert "Activity" in prog_out
    assert "Age" in prog_out
    assert "Train" in prog_out
    assert "attempt-node-9" in prog_out
    assert "claim-node-1" not in prog_out

    claim_only = [{"task_id": "000000000002", "phase": "running", "claim_machine": "claim-node-1"}]
    loc_out = strip_ansi(
        views_task._task_table(claim_only, views_task._style(_CTX), empty_message="none", fields=("task", "location"))
    )
    assert "claim-node-1" not in loc_out
    cm_out = strip_ansi(
        views_task._task_table(
            claim_only, views_task._style(_CTX), empty_message="none", fields=("task", "claimed-machine")
        )
    )
    assert "claim-node-1" in cm_out

    rank_out = strip_ansi(
        views_task._task_table(items, views_task._style(_CTX), empty_message="none", fields=("task", "queue-rank"))
    )
    assert "Rank" in rank_out
    assert "7" in rank_out


# #32: bounded admin attempts avoids hydrating unrelated corrupt archives.
def test_r2_32_bounded_list_task_attempts_skips_unrelated_archives(tmp_path: Path) -> None:
    proj, layout, facade, store = _init_project(tmp_path)
    tid = kernel.TaskId("000000000032")
    aid1 = kernel.AttemptId(tid, 1)
    aid2 = kernel.AttemptId(tid, 2)
    att1_rel = f"attempts/{tid.value}/1.json"
    att1_path = layout.shared_root / att1_rel
    att1_path.parent.mkdir(parents=True, exist_ok=True)
    att1_payload = {
        "schema_format": project.FORMAT_VERSION,
        "kind": "attempt_archive",
        "task_id": tid.value,
        "attempt_id": aid1.value,
        "attempt_number": 1,
        "phase": "failed",
        "machine_name": "m1",
        "exit_code": 1,
    }
    att1_path.write_text(json.dumps(att1_payload), encoding="utf-8")

    # Attempt 2 archive is corrupt JSON; --limit 1 and --attempt-number 1 must NOT read it!
    att2_rel = f"attempts/{tid.value}/2.json"
    (layout.shared_root / att2_rel).write_text("{corrupt", encoding="utf-8")

    tx_dec = TxDecisionTable(
        hot={
            "tx-1": TxDecisionRecord(
                tx_id=kernel.TxId("tx-1"),
                subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                op_kind="archive",
                rev=1,
                outcome="committed",
                commit_nonce="n1",
                input_digest=_DIG,
                summary={"archive_attempt_ref": att1_rel, "attempt_id": aid1.value},
            ),
            "tx-2": TxDecisionRecord(
                tx_id=kernel.TxId("tx-2"),
                subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                op_kind="archive",
                rev=1,
                outcome="committed",
                commit_nonce="n2",
                input_digest=_DIG,
                summary={"archive_attempt_ref": att2_rel, "attempt_id": aid2.value},
            ),
        }
    )
    _write_task(proj, store, _make_task(tid.value, phase="failed", tx_decisions=tx_dec))

    lim_view = list_task_attempts(facade, tid, limit=1)
    assert len(lim_view.attempts) == 1
    assert lim_view.attempts[0].attempt_number == 1
    assert lim_view.has_more is True
    assert lim_view.next_cursor == "1"
    assert lim_view.total_count is None
    assert lim_view.coverage.state is CoverageState.VERIFIED
    rendered_lim = strip_ansi(views_admin.render_task_attempts(lim_view, _CTX))
    assert "None total" not in rendered_lim
    assert "1 shown" in rendered_lim
    assert "--cursor 1" in rendered_lim

    exact_view = list_task_attempts(facade, tid, attempt_number=1)
    assert len(exact_view.attempts) == 1
    assert exact_view.attempts[0].attempt_number == 1
    assert exact_view.coverage.state is CoverageState.VERIFIED


def test_r2_32_attempt_precedence_hashed_filename_and_live_offset(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.project.task_cell import TaskCurrentAttempt

    proj, layout, facade, store = _init_project(tmp_path)
    tid = kernel.TaskId("000000000033")
    aid1 = kernel.AttemptId(tid, 1)
    ord_rel = f"attempts/{tid.value}/1.abcdef012345.json"
    fin_rel = f"attempts/{tid.value}/1.final.json"
    att_dir = layout.shared_root / "attempts" / tid.value
    att_dir.mkdir(parents=True, exist_ok=True)
    ord_payload = {
        "schema_format": project.FORMAT_VERSION,
        "kind": "attempt_archive",
        "task_id": tid.value,
        "attempt_id": aid1.value,
        "attempt_number": 1,
        "phase": "running",
        "machine_name": "m1",
    }
    fin_payload = {
        **ord_payload,
        "phase": "failed",
        "final": True,
        "fencing_token": 1,
        "exit_code": 2,
    }
    (layout.shared_root / ord_rel).write_text(json.dumps(ord_payload), encoding="utf-8")
    (layout.shared_root / fin_rel).write_text(json.dumps(fin_payload), encoding="utf-8")

    # Corrupt attempt 2 hashed archive must NOT be read when requesting attempt 1.
    bad_rel = f"attempts/{tid.value}/2.deadbeef0000.json"
    (layout.shared_root / bad_rel).write_text("{corrupt", encoding="utf-8")
    tx_dec = TxDecisionTable(
        hot={
            "tx-1": TxDecisionRecord(
                tx_id=kernel.TxId("tx-1"),
                subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                op_kind="archive",
                rev=1,
                outcome="committed",
                commit_nonce="n1",
                input_digest=_DIG,
                summary={
                    "archive_attempt_ref": ord_rel,
                    "final_archive_ref": fin_rel,
                    "attempt_id": aid1.value,
                    "fencing_token": 1,
                    "terminal_phase": "failed",
                },
            ),
            "tx-2": TxDecisionRecord(
                tx_id=kernel.TxId("tx-2"),
                subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                op_kind="archive",
                rev=1,
                outcome="committed",
                commit_nonce="n2",
                input_digest=_DIG,
                summary={"archive_attempt_ref": bad_rel},
            ),
        }
    )
    _write_task(proj, store, _make_task(tid.value, phase="failed", tx_decisions=tx_dec))

    exact = list_task_attempts(facade, tid, attempt_number=1)
    assert len(exact.attempts) == 1
    assert exact.attempts[0].phase == "failed"  # verified final beats ordinary archive
    assert exact.coverage.state is CoverageState.VERIFIED

    # Live-only task: cursor="1" offset must NOT return the live attempt again.
    import dataclasses

    tid_live = kernel.TaskId("000000000034")
    live_task = dataclasses.replace(
        _make_task(tid_live.value, phase="running"),
        current_attempt=TaskCurrentAttempt(
            attempt_id=kernel.AttemptId(tid_live, 1),
            attempt_number=1,
            phase="running",
            timestamps={"started_at": _UTC},
        ),
    )
    _write_task(proj, store, live_task)
    live_p0 = list_task_attempts(facade, tid_live, limit=1)
    assert len(live_p0.attempts) == 1
    live_p1 = list_task_attempts(facade, tid_live, cursor="1", limit=1)
    assert live_p1.attempts == ()


# #39: Multi-target placement dry-run does not count dry_run as applied or skipped/failed as previewed.
def test_r2_39_multi_target_placement_dry_run_zero_applied() -> None:
    payload = {
        "operation": "placement",
        "items": [
            {
                "items": [
                    {"task_id": "000000000001", "status": "dry_run", "message": "would update"},
                    {"task_id": "000000000002", "status": "dry_run", "message": "would update"},
                ]
            }
        ],
    }
    rendered = strip_ansi(views_task.render_task_queue_control(payload, _CTX))
    assert "dry run" in rendered
    assert "2 previewed" in rendered
    assert "0 applied" in rendered
    assert "2 applied" not in rendered

    skipped_only = {
        "operation": "placement",
        "dry_run": True,
        "items": [
            {"task_id": "000000000001", "status": "skipped", "message": "already set"},
            {"task_id": "000000000002", "status": "failed", "message": "not found"},
        ],
    }
    rendered_skip = strip_ansi(views_task.render_task_queue_control(skipped_only, _CTX))
    assert "dry run" in rendered_skip
    assert "0 previewed" in rendered_skip
    assert "0 applied" in rendered_skip
    assert "1 skipped" in rendered_skip
    assert "1 failed" in rendered_skip


# #25 R3: continuation command preserves --expect-machine and explicit -p fallback when filters lacks project.
def test_r3_25_group_list_continuation_preserves_expect_machine_and_project_fallback() -> None:
    payload: dict[str, Any] = {
        "items": [],
        "has_more": True,
        "next_cursor": "cur123",
        "filters": {"all_groups": True, "expect_machine": "node-a", "page_size": 5},
    }
    ctx = RenderContext(
        color=False,
        unicode=False,
        terminal_width=140,
        details=True,
        project_path="/data/proj/.qexp",
        project_source="flag",
    )
    rendered = strip_ansi(views_queue.render_group_list(payload, ctx))
    assert "--expect-machine node-a" in rendered
    assert "-p /data/proj/.qexp" in rendered
    assert "--all" in rendered
    assert "--page-size 5" in rendered
    assert "--cursor cur123" in rendered


# #28 R3: interrupted unordered scan returns budget_exhausted without a continuation cursor.
def test_r3_28_latest_interrupted_unordered_scan(tmp_path: Path) -> None:
    proj, layout, facade, store = _init_project(tmp_path)
    idx = ObservationIndex(layout, project_id=_PID, storage=store, locks=proj.locks, project_store=proj)
    for idx_i in range(project.OBSERVATION_SHARD_COUNT):
        sk = kernel.ScopeKey(f"obs:{idx_i:02x}")
        tx_init = kernel.TxId(f"obs-init-r3-{idx_i:02x}")
        touch = project.ScopeTouch(
            sk, "task", f"init-r3-{idx_i:02x}", 1, "upsert", kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION
        )
        proj.bump_scope_fences(project.BumpScopeFencesRequest((touch,), tx_init, _UTC_DT), actor=_actor())
        idx.apply_task_deltas(sk, tx_init, (), actor=_actor())
    for i in range(6):
        tid_s = f"00000000010{i}"
        ts = f"2026-12-24T0{i}:00:00Z"
        row = ObservationRow(
            task_id=tid_s,
            tombstone_bit=0,
            submission_op_id=None,
            name="r3",
            phase="queued",
            group_name="g-r3",
            paused=False,
            lane="gpu",
            requested_gpus=1,
            requested_cpus=None,
            queue_rank=1,
            created_at=ts,
            phase_changed_at=ts,
            claim_machine=None,
            current_attempt_id=None,
            source_task_rev=1,
        )
        sk = project.observation_shard_scope_key(kernel.TaskId(tid_s))
        tx = kernel.TxId(f"obs-r3-{tid_s}")
        touch = project.ScopeTouch(sk, "task", tid_s, 1, "upsert", kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION)
        proj.bump_scope_fences(project.BumpScopeFencesRequest((touch,), tx, _UTC_DT), actor=_actor())
        idx.apply_task_deltas(sk, tx, (MonotonicDelta(tx, tid_s, (1, 0), "upsert", 0, row.to_dict()),), actor=_actor())

    # Full group latest query picks the newest row.
    full = list_tasks_page(facade, group="g-r3", order="latest", page_size=1)
    assert [r["task_id"] for r in full.items] == ["000000000105"]
    assert full.has_more is True

    # Exhaust operations_limit mid-stream during the unordered scan via _IoBudgetStopped.
    from qqtools.plugins.qexp.projections.observation import query_store as _qs

    orig_next = _qs._LazyKWayMerge.next_item
    seen_calls = 0

    def _interrupt_after_two(self: Any) -> Any:
        nonlocal seen_calls
        if seen_calls >= 2:
            raise _qs._IoBudgetStopped()
        seen_calls += 1
        return orig_next(self)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_qs._LazyKWayMerge, "next_item", _interrupt_after_two)
        interrupted = list_tasks_page(facade, group="g-r3", order="latest", page_size=2)
    assert interrupted.scanned_count == 2
    assert interrupted.stop_reason == "budget_exhausted"
    assert interrupted.next_cursor is None
    assert interrupted.has_more is False
    assert interrupted.coverage.state is not CoverageState.VERIFIED


# #29 R3: query enrichment supplies identity-checked location and omits terminal placement.
def test_r3_29_query_enrichment_location_evidence_and_terminal_placement(tmp_path: Path) -> None:
    import dataclasses

    from qqtools.plugins.qexp.project.task_cell import TaskActiveClaim, TaskCurrentAttempt

    proj, layout, facade, store = _init_project(tmp_path)
    tid_live = kernel.TaskId("000000000201")
    aid_live = kernel.AttemptId(tid_live, 1)
    claim = TaskActiveClaim(
        attempt_id=aid_live,
        attempt_number=1,
        fencing_token=kernel.FencingToken(1),
        machine_name=kernel.MachineName("node-verified"),
        runtime_id=kernel.RuntimeId("a" * 64),
        registration_generation=kernel.Incarnation("1"),
        acquisition_id=kernel.AcquisitionId("b" * 32),
        assigned_gpus=(0,),
        assigned_cpus=4,
        authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
    )
    lc = kernel.LaunchClaimant(
        runtime_id=claim.runtime_id,
        project_id=_PID,
        binding_gen=kernel.Incarnation("1"),
        acquisition_id=claim.acquisition_id,
        attempt_id=aid_live,
        fencing_token=kernel.FencingToken(1),
        launch_id=kernel.LaunchId("c" * 32),
        runner_nonce=kernel.Nonce("d" * 32),
        host_id=kernel.HostId("e" * 32),
        boot_id=kernel.BootId("12345678-1234-4234-8234-123456789abc"),
        pid_ns=1,
        wrapper_pid=100,
        wrapper_start_ticks=1000,
    )
    live_task = dataclasses.replace(
        _make_task(tid_live.value, phase="running"),
        active_claim=claim,
        current_attempt=TaskCurrentAttempt(
            attempt_id=aid_live,
            attempt_number=1,
            phase="running",
            launch_claimant=lc,
            timestamps={"started_at": _UTC},
        ),
    )
    _write_task(proj, store, live_task)

    # Unverified claim-only task must NOT expose location even if claim_machine is present.
    tid_unver = kernel.TaskId("000000000202")
    aid_unver = kernel.AttemptId(tid_unver, 1)
    claim_unver = dataclasses.replace(claim, attempt_id=aid_unver)
    unver_task = dataclasses.replace(
        _make_task(tid_unver.value, phase="running"),
        active_claim=claim_unver,
        current_attempt=TaskCurrentAttempt(
            attempt_id=aid_unver,
            attempt_number=1,
            phase="running",
            launch_claimant=None,
            timestamps={"started_at": _UTC},
        ),
    )
    _write_task(proj, store, unver_task)

    # Terminal task omits placement and gets location from verified final archive.
    tid_term = kernel.TaskId("000000000203")
    aid_term = kernel.AttemptId(tid_term, 1)
    fin_rel = f"attempts/{tid_term.value}/1.final.json"
    fin_path = layout.shared_root / fin_rel
    fin_path.parent.mkdir(parents=True, exist_ok=True)
    fin_path.write_text(
        json.dumps(
            {
                "schema_format": project.FORMAT_VERSION,
                "kind": "attempt_archive",
                "task_id": tid_term.value,
                "attempt_id": aid_term.value,
                "attempt_number": 1,
                "phase": "failed",
                "final": True,
                "fencing_token": 1,
                "machine_name": "node-archived",
            }
        ),
        encoding="utf-8",
    )
    tx_dec = TxDecisionTable(
        hot={
            "tx-1": TxDecisionRecord(
                tx_id=kernel.TxId("tx-1"),
                subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                op_kind="finalize",
                rev=1,
                outcome="committed",
                commit_nonce="n1",
                input_digest=_DIG,
                summary={
                    "final_archive_ref": fin_rel,
                    "attempt_id": aid_term.value,
                    "fencing_token": 1,
                    "terminal_phase": "failed",
                },
            )
        }
    )
    _write_task(proj, store, _make_task(tid_term.value, phase="failed", tx_decisions=tx_dec))

    enriched = enrich_task_list_records(
        facade,
        layout.shared_root,
        [
            {"task_id": tid_live.value, "phase": "running", "claim_machine": "claim-only-node"},
            {"task_id": tid_unver.value, "phase": "running", "claim_machine": "claim-only-node"},
            {"task_id": tid_term.value, "phase": "failed", "claim_machine": "claim-only-node"},
        ],
    )
    assert enriched[0]["location"] == "node-verified"
    assert enriched[0]["placement"] == {"mode": "group", "machines": []}
    assert "location" not in enriched[1]
    assert enriched[2]["location"] == "node-archived"
    assert "placement" not in enriched[2]

    reader = facade.project_reader(layout.shared_root)
    ps_rows = facade.run_read_only(
        lambda: _enrich_ps_rows(
            facade,
            layout,
            reader,
            [
                {
                    "task_id": tid_live.value,
                    "phase": "running",
                    "source_task_rev": 1,
                    "current_attempt_id": aid_live.value,
                },
                {
                    "task_id": tid_term.value,
                    "phase": "failed",
                    "source_task_rev": 1,
                    "current_attempt_id": None,
                },
            ],
            budget=[10],
        )
    )
    assert ps_rows[0]["location"] == "node-verified"
    assert ps_rows[0]["placement_mode"] == "group"
    assert ps_rows[1]["location"] == "node-archived"
    assert "placement_mode" not in ps_rows[1]
    assert "placement_machines" not in ps_rows[1]


# #32 R3: unparseable archive filename does NOT trigger full archive hydration on numbered/bounded lookups.
def test_r3_32_unknown_archive_name_does_not_hydrate_all_archives(tmp_path: Path) -> None:
    proj, layout, facade, store = _init_project(tmp_path)
    tid = kernel.TaskId("000000000035")
    aid1 = kernel.AttemptId(tid, 1)
    att1_rel = f"attempts/{tid.value}/1.json"
    att1_path = layout.shared_root / att1_rel
    att1_path.parent.mkdir(parents=True, exist_ok=True)
    att1_path.write_text(
        json.dumps(
            {
                "schema_format": project.FORMAT_VERSION,
                "kind": "attempt_archive",
                "task_id": tid.value,
                "attempt_id": aid1.value,
                "attempt_number": 1,
                "phase": "failed",
                "machine_name": "m1",
            }
        ),
        encoding="utf-8",
    )
    unknown_rel = f"attempts/{tid.value}/mystery-corrupt.json"
    (layout.shared_root / unknown_rel).write_text("{corrupt", encoding="utf-8")

    tx_dec = TxDecisionTable(
        hot={
            "tx-1": TxDecisionRecord(
                tx_id=kernel.TxId("tx-1"),
                subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                op_kind="archive",
                rev=1,
                outcome="committed",
                commit_nonce="n1",
                input_digest=_DIG,
                summary={"archive_attempt_ref": att1_rel, "attempt_id": aid1.value},
            ),
            "tx-2": TxDecisionRecord(
                tx_id=kernel.TxId("tx-2"),
                subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                op_kind="archive",
                rev=1,
                outcome="committed",
                commit_nonce="n2",
                input_digest=_DIG,
                summary={"archive_attempt_ref": unknown_rel},
            ),
        }
    )
    _write_task(proj, store, _make_task(tid.value, phase="failed", tx_decisions=tx_dec))

    exact = list_task_attempts(facade, tid, attempt_number=1)
    assert len(exact.attempts) == 1
    assert exact.attempts[0].attempt_number == 1
    assert "archive_corrupt" not in " ".join(exact.warnings)
    assert "archive_number_unknown" in exact.warnings

    bounded = list_task_attempts(facade, tid, limit=1)
    assert len(bounded.attempts) == 1
    assert bounded.attempts[0].attempt_number == 1
    assert "archive_corrupt" not in " ".join(bounded.warnings)
    assert "archive_number_unknown" in bounded.warnings


# #25 R4: list_groups(limit=1, predicate=...) caps returned groups at limit while counting total_count.
def test_r4_25_list_groups_limit_with_predicate_caps_items(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.app.queries.groups import list_groups

    proj, _layout, facade, store = _init_project(tmp_path)
    _write_group(proj, store, "g-one", dispatch_state="active")
    _write_group(proj, store, "g-two", dispatch_state="active")
    _write_group(proj, store, "g-three", dispatch_state="active")

    res = list_groups(facade, limit=1, predicate=lambda _: True)
    assert len(res.groups) == 1
    assert res.total_count == 3


# #29 R4: verified_attempt_location rejects stale detached final archive and digest-mismatched last_archive_ref.
def test_r4_29_verified_attempt_location_rejects_stale_final_and_bad_digest(tmp_path: Path) -> None:
    import dataclasses

    from qqtools.plugins.qexp.app.queries._task_io import verified_attempt_location
    from qqtools.plugins.qexp.project.task_cell import TaskArchiveRef

    proj, layout, facade, store = _init_project(tmp_path)
    tid = kernel.TaskId("000000000290")
    aid1 = kernel.AttemptId(tid, 1)
    fin_rel = f"attempts/{tid.value}/1.final.json"
    fin_path = layout.shared_root / fin_rel
    fin_path.parent.mkdir(parents=True, exist_ok=True)
    # Historical detached final archive shares phase="failed" but has a stale archived_at.
    fin_path.write_text(
        json.dumps(
            {
                "schema_format": project.FORMAT_VERSION,
                "kind": "attempt_archive",
                "task_id": tid.value,
                "attempt_id": aid1.value,
                "attempt_number": 1,
                "phase": "failed",
                "final": True,
                "fencing_token": 1,
                "machine_name": "stale-node",
                "archived_at": "2026-12-24T01:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    tx_dec = TxDecisionTable(
        hot={
            "tx-1": TxDecisionRecord(
                tx_id=kernel.TxId("tx-1"),
                subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                op_kind="finalize",
                rev=1,
                outcome="committed",
                commit_nonce="n1",
                input_digest=_DIG,
                summary={
                    "final_archive_ref": fin_rel,
                    "attempt_id": aid1.value,
                    "fencing_token": 1,
                    "terminal_phase": "failed",
                },
            )
        }
    )
    stale_task = _make_task(tid.value, phase="failed", phase_changed_at="2026-12-24T05:00:00Z", tx_decisions=tx_dec)
    _write_task(proj, store, stale_task)
    assert facade.run_read_only(lambda: verified_attempt_location(facade, layout, stale_task)) is None

    # last_archive_ref with a wrong digest must be rejected.
    tid2 = kernel.TaskId("000000000291")
    aid2 = kernel.AttemptId(tid2, 1)
    att2_rel = f"attempts/{tid2.value}/1.json"
    claim2_rel = f"claims/archive/{tid2.value}/1.json"
    att2_path = layout.shared_root / att2_rel
    claim2_path = layout.shared_root / claim2_rel
    att2_path.parent.mkdir(parents=True, exist_ok=True)
    claim2_path.parent.mkdir(parents=True, exist_ok=True)
    att2_path.write_text(
        json.dumps(
            {
                "schema_format": project.FORMAT_VERSION,
                "kind": "attempt_archive",
                "task_id": tid2.value,
                "attempt_id": aid2.value,
                "attempt_number": 1,
                "phase": "failed",
                "machine_name": "tampered-node",
                "archived_at": _UTC,
            }
        ),
        encoding="utf-8",
    )
    claim2_path.write_text(
        json.dumps(
            {
                "schema_format": project.FORMAT_VERSION,
                "kind": "claim_archive",
                "task_id": tid2.value,
                "attempt_id": aid2.value,
            }
        ),
        encoding="utf-8",
    )
    bad_digest_task = dataclasses.replace(
        _make_task(tid2.value, phase="failed", phase_changed_at=_UTC),
        last_archive_ref=TaskArchiveRef(attempt_ref=att2_rel, claim_ref=claim2_rel, digest=_DIG),
    )
    _write_task(proj, store, bad_digest_task)
    assert facade.run_read_only(lambda: verified_attempt_location(facade, layout, bad_digest_task)) is None

    # Missing fencing_token on both decision and final archive must NOT compare equal as None == None.
    tid3 = kernel.TaskId("000000000292")
    aid3 = kernel.AttemptId(tid3, 1)
    fin3_rel = f"attempts/{tid3.value}/1.final.json"
    fin3_path = layout.shared_root / fin3_rel
    fin3_path.parent.mkdir(parents=True, exist_ok=True)
    fin3_path.write_text(
        json.dumps(
            {
                "schema_format": project.FORMAT_VERSION,
                "kind": "attempt_archive",
                "task_id": tid3.value,
                "attempt_id": aid3.value,
                "attempt_number": 1,
                "phase": "failed",
                "final": True,
                "machine_name": "no-ftok-node",
                "archived_at": _UTC,
            }
        ),
        encoding="utf-8",
    )
    tx_dec3 = TxDecisionTable(
        hot={
            "tx-1": TxDecisionRecord(
                tx_id=kernel.TxId("tx-1"),
                subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                op_kind="finalize",
                rev=1,
                outcome="committed",
                commit_nonce="n3",
                input_digest=_DIG,
                summary={
                    "final_archive_ref": fin3_rel,
                    "attempt_id": aid3.value,
                    "terminal_phase": "failed",
                },
            )
        }
    )
    no_ftok_task = _make_task(tid3.value, phase="failed", phase_changed_at=_UTC, tx_decisions=tx_dec3)
    _write_task(proj, store, no_ftok_task)
    assert facade.run_read_only(lambda: verified_attempt_location(facade, layout, no_ftok_task)) is None


# #32 R4: bounded list_task_attempts preserves detached-over-ordinary precedence on cold pages,
# while still skipping cold detached pages when hot detached entries cover the requested window.
def test_r4_32_bounded_attempts_skips_cold_detached_pages(tmp_path: Path) -> None:
    import dataclasses

    from qqtools.plugins.qexp.project.task_cell import (
        DetachedAttemptEntry,
        DetachedAttemptsPage,
        DetachedAttemptsState,
        PageChainRoot,
    )

    proj, layout, facade, store = _init_project(tmp_path)
    tid = kernel.TaskId("000000000320")
    aid1 = kernel.AttemptId(tid, 1)
    att1_rel = f"attempts/{tid.value}/1.json"
    att1_path = layout.shared_root / att1_rel
    att1_path.parent.mkdir(parents=True, exist_ok=True)
    att1_path.write_text(
        json.dumps(
            {
                "schema_format": project.FORMAT_VERSION,
                "kind": "attempt_archive",
                "task_id": tid.value,
                "attempt_id": aid1.value,
                "attempt_number": 1,
                "phase": "failed",
                "machine_name": "m1",
            }
        ),
        encoding="utf-8",
    )
    tx_dec = TxDecisionTable(
        hot={
            "tx-1": TxDecisionRecord(
                tx_id=kernel.TxId("tx-1"),
                subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                op_kind="archive",
                rev=1,
                outcome="committed",
                commit_nonce="n1",
                input_digest=_DIG,
                summary={"archive_attempt_ref": att1_rel, "attempt_id": aid1.value},
            ),
        }
    )
    cold_entry = DetachedAttemptEntry(
        attempt_id=aid1,
        attempt_number=1,
        fencing_token=kernel.FencingToken(1),
        machine_name=kernel.MachineName("m-cold"),
        acquisition_id=kernel.AcquisitionId("b" * 32),
        launch_id=None,
        superseded_tx_id=kernel.TxId("tx-sup-1"),
        superseded_at=_UTC,
    )
    cold_root = PageChainRoot(
        page_ref="detached/p000128.0123456789abcdef.01234567.json",
        page_index=128,
        digest=_DIG,
        total_live=1,
    )
    # Case 1: ordinary archive for attempt 1 MUST NOT skip cold detached page (detached > ordinary).
    task_cold = dataclasses.replace(
        _make_task(tid.value, phase="failed", tx_decisions=tx_dec),
        detached_live_attempts=DetachedAttemptsState(hot=(), detached_attempts_root=cold_root),
    )
    _write_task(proj, store, task_cold)

    cold_page = DetachedAttemptsPage(
        task_id=tid,
        page_ref=cold_root.page_ref,
        page_index=128,
        prev_page=None,
        items=(cold_entry,),
        digest=_DIG,
    )
    read_calls = 0

    def _stub_read(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal read_calls
        read_calls += 1
        return cold_page

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(project.ProjectTruthReader, "read_detached_attempts_page", _stub_read)
        view_cold = list_task_attempts(facade, tid, limit=1)

    assert read_calls == 1
    assert len(view_cold.attempts) == 1
    assert view_cold.attempts[0].attempt_number == 1
    assert view_cold.attempts[0].phase == "detached"
    assert view_cold.attempts[0].machine_name == "m-cold"

    # Case 2: hot detached entries covering attempts 1..limit+1 (query_limit=2) safely skip cold detached pages.
    tid2 = kernel.TaskId("000000000321")
    aid2_1 = kernel.AttemptId(tid2, 1)
    aid2_2 = kernel.AttemptId(tid2, 2)
    hot_entry_1 = DetachedAttemptEntry(
        attempt_id=aid2_1,
        attempt_number=1,
        fencing_token=kernel.FencingToken(1),
        machine_name=kernel.MachineName("m-hot"),
        acquisition_id=kernel.AcquisitionId("c" * 32),
        launch_id=None,
        superseded_tx_id=kernel.TxId("tx-sup-2"),
        superseded_at=_UTC,
    )
    hot_entry_2 = DetachedAttemptEntry(
        attempt_id=aid2_2,
        attempt_number=2,
        fencing_token=kernel.FencingToken(2),
        machine_name=kernel.MachineName("m-hot"),
        acquisition_id=kernel.AcquisitionId("d" * 32),
        launch_id=None,
        superseded_tx_id=kernel.TxId("tx-sup-3"),
        superseded_at=_UTC,
    )
    task_hot = dataclasses.replace(
        _make_task(tid2.value, phase="queued"),
        detached_live_attempts=DetachedAttemptsState(hot=(hot_entry_1, hot_entry_2), detached_attempts_root=cold_root),
    )
    _write_task(proj, store, task_hot)

    read_calls = 0
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(project.ProjectTruthReader, "read_detached_attempts_page", _stub_read)
        view_hot = list_task_attempts(facade, tid2, limit=1)

    assert read_calls == 0
    assert len(view_hot.attempts) == 1
    assert view_hot.has_more is True
    assert view_hot.attempts[0].attempt_number == 1
    assert view_hot.attempts[0].phase == "detached"
    assert view_hot.attempts[0].machine_name == "m-hot"
