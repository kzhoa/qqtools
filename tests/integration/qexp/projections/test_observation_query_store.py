"""Integration tests for ``ObservationQueryStore`` and ``ObservationCursor`` (G2-PR06)."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.group_cell import (
    CancellationBarrier,
    GroupAggregate,
    GroupCellStore,
    compute_group_epoch_digest,
)
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections.coverage import (
    CoverageState,
    CoverageVerifier,
    MonotonicDelta,
    ProjectionReasonCode,
)
from qqtools.plugins.qexp.projections.observation import (
    OBSERVATION_CURSOR_FORMAT,
    OBSERVATION_CURSOR_SCHEMA_VERSION,
    DashboardSummaryResult,
    HistoryPageResult,
    ObservationCursor,
    ObservationIndex,
    ObservationQueryStore,
    ObservationRow,
    PrefixLookupResult,
    TaskPageResult,
    TaskReadinessExplanation,
    observation_shard_hex,
    observation_shard_scope_key,
)

_UTC = datetime(2026, 12, 21, 19, 0, 0, tzinfo=timezone.utc)
_PROJECT_ID = kernel.ProjectId("proj-obs-query")
_MACHINE_A = kernel.MachineName("gpu-01")
_GROUP_A = kernel.GroupName("train-a")
_GROUP_B = kernel.GroupName("eval-b")
_RUNTIME_ID = kernel.RuntimeId("c" * 64)


def _actor(principal: kernel.PrincipalKind = kernel.PrincipalKind.LIVE_AGENT) -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(principal)
    needs_claim = kernel.PrincipalCapabilities.CLAIM_AND_RENEW in caps
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=_MACHINE_A,
        capabilities=caps,
        runtime_id=_RUNTIME_ID if needs_claim else None,
        executor_epoch=kernel.Epoch(1) if needs_claim else None,
        registration_generation=kernel.Incarnation("reg-gen-1") if needs_claim else None,
    )


def _task_id(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _local_mount_classifier(locality: str = "local_persistent"):
    def _classify(_path: Path) -> storage.MountClassification:
        return storage.MountClassification(
            fstype="ext4" if locality == "local_persistent" else "nfs4",
            mount_point="/",
            locality=locality,  # type: ignore[arg-type]
            is_overlay=False,
        )

    return _classify


def _setup_env(tmp_path: Path):
    store = storage.DurableStore()
    root = tmp_path / "shared" / ".qexp"
    proj_store = project.ProjectStore(root, storage=store, require_class_a_for_multiwriter=False)
    proj_store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)
    layout = proj_store.layout
    locks = proj_store.locks
    fences = project.ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=store, locks=locks)
    task_store = TaskCellStore(layout, storage=store, locks=locks)
    group_store = GroupCellStore(layout, storage=store, locks=locks)
    ptx = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=False,
    )
    obs_index = ObservationIndex(layout, project_id=_PROJECT_ID, storage=store, locks=locks, project_store=proj_store)
    for idx in range(project.OBSERVATION_SHARD_COUNT):
        obs_index.rebuild_shard(f"{idx:02x}", actor=_actor(), updated_at=_UTC)
    verifier = CoverageVerifier(
        layout, project_id=_PROJECT_ID, reader=proj_store.reader, storage=store, locks=locks.hierarchy
    )
    query_store = ObservationQueryStore(
        obs_index,
        verifier=verifier,
        reader=proj_store.reader,
        storage=store,
        locks=locks,
    )
    return layout, store, proj_store, task_store, group_store, ptx, obs_index, verifier, query_store


def _make_row(
    task_id: kernel.TaskId,
    *,
    rev: int = 1,
    phase: str = "queued",
    paused: bool = False,
    group_name: str | None = None,
    name: str | None = None,
    lane: str = "gpu",
    queue_rank: int | None = 10,
    phase_changed_at: str = "2026-12-21T19:00:00Z",
    created_at: str = "2026-12-21T18:00:00Z",
) -> ObservationRow:
    return ObservationRow(
        task_id=task_id.value,
        source_task_rev=rev,
        tombstone_bit=0,
        submission_op_id=None,
        name=name if name is not None else f"task-{task_id.value}",
        group_name=group_name,
        phase=phase,
        paused=paused,
        phase_changed_at=phase_changed_at,
        lane="cpu" if lane == "cpu" else "gpu",
        requested_gpus=0 if lane == "cpu" else 1,
        requested_cpus=4 if lane == "cpu" else None,
        queue_rank=queue_rank,
        claim_machine=_MACHINE_A.value if phase == "running" else None,
        current_attempt_id=None,
        created_at=created_at,
    )


def _publish_rows(
    proj_store: project.ProjectStore,
    obs_index: ObservationIndex,
    rows: list[ObservationRow],
    *,
    tx_prefix: str = "tx-pub",
) -> None:
    actor = _actor()
    by_shard: dict[str, list[ObservationRow]] = {}
    for row in rows:
        by_shard.setdefault(observation_shard_hex(row.task_id), []).append(row)
    for hx, shard_rows in sorted(by_shard.items()):
        scope = kernel.ScopeKey(f"obs:{hx}")
        tx_id = kernel.TxId(f"{tx_prefix}-{hx}")
        touch = project.ScopeTouch(
            scope_key=scope,
            entity_kind="task",
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            subject_id=shard_rows[0].task_id,
            min_source_rev=shard_rows[0].source_task_rev,
            op_kind="upsert",
        )
        proj_store.bump_scope_fences(
            project.BumpScopeFencesRequest(touches=(touch,), tx_id=tx_id, updated_at=_UTC),
            actor=actor,
        )
        deltas = tuple(
            MonotonicDelta(tx_id, r.task_id, (r.source_task_rev,), "upsert", 0, r.to_dict()) for r in shard_rows
        )
        assert obs_index.apply_task_deltas(scope, tx_id, deltas, actor=actor) == "published"


def _put_task(
    task_store: TaskCellStore,
    ptx: ProjectTx,
    task_id: kernel.TaskId,
    *,
    phase: str = "queued",
    paused: bool = False,
    group_name: kernel.GroupName | None = None,
    group_seq: int | None = None,
    depends_on: tuple[kernel.TaskId, ...] = (),
    lane: kernel.Lane = kernel.Lane.GPU,
    name: str | None = None,
) -> TaskAggregate:
    placement = (
        kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP)
        if group_name is not None
        else kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE_A,))
    )
    agg = TaskAggregate(
        task_id=task_id,
        name=name if name is not None else f"t-{task_id.value}",
        group_name=group_name,
        group_seq=group_seq,
        phase=phase,  # type: ignore[arg-type]
        placement=placement,
        depends_on_task_ids=tuple(sorted(depends_on)),
        spec_ref=TaskSpecRef(
            lane=lane,
            requested_gpus=0 if lane is kernel.Lane.CPU else 1,
            requested_cpus=2 if lane is kernel.Lane.CPU else None,
            working_directory="/tmp/work",
            spec_digest=_digest(task_id.value),
            inline_spec={"cmd": ["echo", task_id.value]},
        ),
        actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_MACHINE_A),
        scheduling=TaskSchedulingState(
            ready_generation=1,
            queue_rank=10,
            paused=paused,
            paused_at="2026-12-21T19:00:00Z" if paused else None,
        ),
        phase_changed_at="2026-12-21T19:00:00Z",
        created_at="2026-12-21T18:00:00Z",
        updated_at="2026-12-21T19:00:00Z",
    )
    res = task_store.publish_task_via_tx(
        ptx,
        task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId(f"seed-{task_id.value}"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_actor(kernel.PrincipalKind.CLI),
        updated_at="2026-12-21T19:00:00Z",
    )
    assert res.outcome == "won" and res.task is not None
    return res.task


def _put_group(
    proj_store: project.ProjectStore,
    group_store: GroupCellStore,
    group_name: kernel.GroupName,
    *,
    dispatch_state: str = "active",
    barriers: tuple[CancellationBarrier, ...] = (),
) -> GroupAggregate:
    digest = compute_group_epoch_digest(
        group_name=group_name,
        dispatch_state=dispatch_state,  # type: ignore[arg-type]
        dispatch_epoch=1,
        worker_set_epoch=1,
        worker_set={},
        cancellation_barriers=barriers,
    )
    agg = GroupAggregate(
        rev=kernel.Revision(1),
        cell_incarnation=kernel.Incarnation("grp-inc-1"),
        name=group_name,
        dispatch_state=dispatch_state,  # type: ignore[arg-type]
        dispatch_epoch=1,
        worker_set_epoch=1,
        group_epoch_digest=digest,
        next_seq=10,
        pending_submission=None,
        member_intervals_hot=(),
        intervals_root=None,
        worker_set={},
        cancellation_barriers=barriers,
        completed_high_watermark=0,
        observation_policy=project.GroupObservationPolicy(),
        updated_at="2026-12-21T19:00:00Z",
        actor=None,
    )
    locks = proj_store.locks
    with locks.shared(locks.schema_key(), create=False):
        with locks.exclusive(locks.group_key(group_name), create=True):
            res = group_store.cell(group_name).cas_publish(
                0,
                agg.to_payload(),
                tx_id=f"seed-grp-{group_name.value}",
                commit_nonce=f"nonce-grp-{group_name.value}",
                causal_chain_verifier=lambda *_args: True,
            )
    assert isinstance(res, storage.Won)
    return agg


def _chmod_tree(root: Path, dir_mode: int, file_mode: int) -> None:
    for current, dirs, files in os.walk(root, topdown=False):
        cur = Path(current)
        for fname in files:
            (cur / fname).chmod(file_mode)
        for dname in dirs:
            (cur / dname).chmod(dir_mode)
    root.chmod(dir_mode)


def _snapshot_tree(root: Path) -> set[str]:
    return sorted_set if (sorted_set := {str(p.relative_to(root)) for p in root.rglob("*")}) else set()


def test_cursor_round_trip_and_malformed_rejection() -> None:
    tid = _task_id(42)
    inc_dig = _digest("inc")
    flt_dig = _digest("flt")
    cursor = ObservationCursor(kind="tasks", incarnation_digest=inc_dig, filter_digest=flt_dig, sort_key=(tid.value,))
    assert cursor.schema_version == OBSERVATION_CURSOR_SCHEMA_VERSION
    assert cursor.format == OBSERVATION_CURSOR_FORMAT
    encoded = cursor.encode()
    assert "=" not in encoded
    decoded = ObservationCursor.decode(encoded)
    assert decoded == cursor

    hist_cursor = ObservationCursor(
        kind="history",
        incarnation_digest=inc_dig,
        filter_digest=flt_dig,
        sort_key=("2026-12-21T19:00:00Z", tid.value),
    )
    assert ObservationCursor.decode(hist_cursor.encode()) == hist_cursor

    for bad in ("", "not-base64!!!", "e30", "e30=", encoded + " ", "a" * 5000):
        with pytest.raises(kernel.ValidationError):
            ObservationCursor.decode(bad)


def test_pagination_filters_and_incarnation_expiry(tmp_path: Path) -> None:
    _layout, _store, proj_store, _ts, _gs, _ptx, obs_index, _verifier, qstore = _setup_env(tmp_path)
    tids = sorted(_task_id(i) for i in range(1, 13))
    rows: list[ObservationRow] = []
    for idx, tid in enumerate(tids):
        phase = ("queued", "running", "succeeded", "failed")[idx % 4]
        paused = phase == "queued" and idx % 8 == 0
        group = _GROUP_A.value if idx < 6 else _GROUP_B.value
        lane = "cpu" if idx % 3 == 0 else "gpu"
        name = "exact-target" if idx == 5 else f"job-{idx:02d}"
        ts = f"2026-12-21T19:{idx:02d}:00Z"
        rows.append(
            _make_row(
                tid, rev=1, phase=phase, paused=paused, group_name=group, lane=lane, name=name, phase_changed_at=ts
            )
        )
    _publish_rows(proj_store, obs_index, rows)

    # Multi-page deterministic task iteration with zero duplicates and zero gaps.
    seen: list[str] = []
    cursor: str | None = None
    pages = 0
    while True:
        page = qstore.list_tasks(page_size=5, cursor=cursor)
        assert isinstance(page, TaskPageResult)
        assert page.coverage.state is CoverageState.VERIFIED
        assert page.total_matched == 12
        seen.extend(item.task_id for item in page.items)
        pages += 1
        if not page.has_more:
            assert page.next_cursor is None
            break
        assert page.next_cursor is not None
        cursor = page.next_cursor
    assert pages == 3
    assert seen == [t.value for t in tids]

    # Exact filters: phase, group_name, name, paused, lane.
    assert qstore.list_tasks(name="exact-target").items[0].task_id == tids[5].value
    assert qstore.list_tasks(name="exact-tar").items == ()
    assert len(qstore.list_tasks(phase="queued").items) == 3
    assert len(qstore.list_tasks(group=_GROUP_A.value).items) == 6
    assert len(qstore.list_history(group=_GROUP_A.value).items) == 2
    assert qstore.lookup_prefix("job-", group=_GROUP_A.value).status == "ambiguous"
    assert len(qstore.list_tasks(phase="queued", paused=True).items) == 2
    assert len(qstore.list_tasks(lane="cpu").items) == 4

    # History pagination (terminal tasks ordered phase_changed_at DESC, task_id ASC).
    hist_seen: list[str] = []
    h_cursor: str | None = None
    while True:
        h_page = qstore.list_history(page_size=2, cursor=h_cursor)
        assert isinstance(h_page, HistoryPageResult)
        assert h_page.coverage.state is CoverageState.VERIFIED
        hist_seen.extend(item.task_id for item in h_page.items)
        if not h_page.has_more:
            assert h_page.next_cursor is None
            break
        h_cursor = h_page.next_cursor
    expected_hist = sorted(
        (r for r in rows if r.phase in ("succeeded", "failed", "cancelled")), key=lambda r: r.task_id
    )
    expected_hist.sort(key=lambda r: r.phase_changed_at, reverse=True)
    assert hist_seen == [r.task_id for r in expected_hist]

    # Candidate limit truncation marks coverage PARTIAL honestly.
    partial = qstore.list_tasks(page_size=2, candidate_limit=3)
    assert partial.coverage.state is CoverageState.PARTIAL
    assert partial.coverage.omitted_count == 9
    assert partial.total_matched is None

    # Corrupt/malformed cursor returns UNVERIFIED without crashing.
    bad_page = qstore.list_tasks(cursor="!!!bad-cursor!!!")
    assert bad_page.coverage.state is CoverageState.UNVERIFIED
    assert bad_page.coverage.verdict is kernel.ProofVerdict.CORRUPT
    assert bad_page.items == ()

    # Changing shard incarnation expires existing cursor with CURSOR_EXPIRED.
    first_page = qstore.list_tasks(page_size=4)
    assert first_page.next_cursor is not None
    filter_mismatch = qstore.list_tasks(phase="queued", page_size=4, cursor=first_page.next_cursor)
    assert filter_mismatch.coverage.state is CoverageState.UNVERIFIED
    assert filter_mismatch.coverage.reason == ProjectionReasonCode.CURSOR_EXPIRED.to_ref()

    target_shard = observation_shard_hex(tids[0])
    obs_index.rebuild_shard(target_shard, actor=_actor(), updated_at=_UTC)
    expired = qstore.list_tasks(page_size=4, cursor=first_page.next_cursor)
    assert expired.coverage.state is CoverageState.UNVERIFIED
    assert expired.coverage.verdict is kernel.ProofVerdict.STALE
    assert expired.coverage.reason == ProjectionReasonCode.CURSOR_EXPIRED.to_ref()
    assert expired.items == ()


def test_prefix_lookup_dashboard_and_paused_queued(tmp_path: Path) -> None:
    _layout, _store, proj_store, _ts, _gs, _ptx, obs_index, _verifier, qstore = _setup_env(tmp_path)
    tids = [_task_id(i) for i in range(1, 11)]
    rows = [
        _make_row(tids[0], phase="queued", paused=True, group_name=_GROUP_A.value, name="alpha-one", queue_rank=1),
        _make_row(tids[1], phase="queued", paused=False, group_name=_GROUP_A.value, name="alpha-two", queue_rank=2),
        _make_row(tids[2], phase="queued", paused=True, group_name=_GROUP_B.value, name="beta-one", queue_rank=3),
        _make_row(tids[3], phase="running", group_name=_GROUP_A.value, name="gamma-run"),
        _make_row(tids[4], phase="running", group_name=_GROUP_B.value, name="delta-run"),
        _make_row(tids[5], phase="blocked", group_name=_GROUP_A.value, name="eps-blk"),
        _make_row(
            tids[6], phase="failed", group_name=_GROUP_A.value, name="fail-old", phase_changed_at="2026-12-21T18:01:00Z"
        ),
        _make_row(
            tids[7], phase="failed", group_name=_GROUP_B.value, name="fail-new", phase_changed_at="2026-12-21T19:05:00Z"
        ),
        _make_row(
            tids[8], phase="succeeded", group_name=_GROUP_A.value, name="ok-1", phase_changed_at="2026-12-21T19:10:00Z"
        ),
        _make_row(
            tids[9],
            phase="cancelled",
            group_name=_GROUP_B.value,
            name="cancel-1",
            phase_changed_at="2026-12-21T19:20:00Z",
        ),
    ]
    _publish_rows(proj_store, obs_index, rows)

    # Prefix lookup: unique (by task_id and name), ambiguous, truncated, not_found.
    u_name = qstore.lookup_prefix("beta-one")
    assert isinstance(u_name, PrefixLookupResult)
    assert u_name.coverage.state is CoverageState.VERIFIED
    assert u_name.status == "unique"
    assert u_name.match is not None and u_name.match.task_id == tids[2].value

    u_tid = qstore.lookup_prefix(tids[3].value)
    assert u_tid.status == "unique"
    assert u_tid.match is not None and u_tid.match.task_id == tids[3].value

    amb = qstore.lookup_prefix("alpha-", limit=1)
    assert amb.status == "ambiguous"
    assert amb.match is None
    assert len(amb.matches) == 1
    assert amb.truncated is True

    miss = qstore.lookup_prefix("does-not-exist")
    assert miss.status == "not_found"
    assert miss.matches == ()
    assert miss.match is None

    # Dashboard summary: exact shard-level counts + bounded fair sampling.
    dash = qstore.dashboard_summary(
        total_limit=6,
        active_limit=4,
        recent_failed_limit=1,
        recent_terminal_limit=1,
    )
    assert isinstance(dash, DashboardSummaryResult)
    assert dash.coverage.state is CoverageState.VERIFIED
    assert dict(dash.phase_counts) == {
        "blocked": 1,
        "cancelled": 1,
        "failed": 2,
        "queued": 3,
        "running": 2,
        "succeeded": 1,
    }
    assert dash.paused_queued_count == 2
    assert dash.total_tasks == 10
    assert len(dash.active_sample) == 4
    assert len({r.phase for r in dash.active_sample}) == 3  # fair across blocked, queued, running
    assert [r.task_id for r in dash.recent_failed_sample] == [tids[7].value]
    assert [r.task_id for r in dash.recent_terminal_sample] == [tids[9].value]
    assert len(dash.sampled_tasks) == 6
    assert len({r.phase for r in dash.sampled_tasks}) == 6  # one per phase in round 1

    # Filtered dashboard summary & recent_failed_since.
    dash_a = qstore.dashboard_summary(group=_GROUP_A.value, recent_failed_since="2026-12-21T19:00:00Z")
    assert dash_a.total_tasks == 6
    assert dash_a.paused_queued_count == 1
    assert dash_a.recent_failed_sample == ()

    # query_paused_queued.
    paused_ids, env = qstore.query_paused_queued()
    assert env.state is CoverageState.VERIFIED
    assert paused_ids == tuple(sorted((tids[0].value, tids[2].value)))

    paused_a, env_a = qstore.query_paused_queued(group=_GROUP_A.value)
    assert env_a.state is CoverageState.VERIFIED
    assert paused_a == (tids[0].value,)

    paused_trunc, env_trunc = qstore.query_paused_queued(limit=1)
    assert env_trunc.state is CoverageState.PARTIAL
    assert env_trunc.omitted_count == 1
    assert len(paused_trunc) == 1


def test_explain_task_readiness_all_states(tmp_path: Path) -> None:
    _layout, _store, proj_store, task_store, group_store, ptx, _obs_index, _verifier, qstore = _setup_env(tmp_path)
    t_ready = _put_task(task_store, ptx, _task_id(101), phase="queued", paused=False)
    t_paused = _put_task(task_store, ptx, _task_id(102), phase="queued", paused=True)
    t_prereq_wait = _put_task(task_store, ptx, _task_id(103), phase="queued")
    t_prereq_ok = _put_task(task_store, ptx, _task_id(104), phase="succeeded")
    t_dep_blocked = _put_task(
        task_store,
        ptx,
        _task_id(105),
        phase="queued",
        depends_on=(t_prereq_wait.task_id, t_prereq_ok.task_id),
    )
    t_running = _put_task(task_store, ptx, _task_id(106), phase="running")
    t_done = _put_task(task_store, ptx, _task_id(107), phase="succeeded")

    _put_group(proj_store, group_store, _GROUP_A, dispatch_state="paused")
    t_grp_paused = _put_task(task_store, ptx, _task_id(108), phase="queued", group_name=_GROUP_A, group_seq=1)

    barrier = CancellationBarrier(
        obligation_id=kernel.OperationId("op-cancel-1"),
        high_watermark=5,
        terminate_running=False,
        state="active",
    )
    _put_group(proj_store, group_store, _GROUP_B, dispatch_state="active", barriers=(barrier,))
    t_grp_cancelled = _put_task(task_store, ptx, _task_id(109), phase="queued", group_name=_GROUP_B, group_seq=3)

    with storage.read_only_guard("explain_ro"):
        e_ready = qstore.explain_task_readiness(t_ready.task_id)
        assert isinstance(e_ready, TaskReadinessExplanation)
        assert e_ready.found is True and e_ready.ready is True
        assert e_ready.reasons == ("ready_to_schedule",)
        assert e_ready.coverage.state is CoverageState.VERIFIED

        e_paused = qstore.explain_task_readiness(t_paused.task_id)
        assert e_paused.ready is False and "task_paused" in e_paused.reasons

        e_dep = qstore.explain_task_readiness(t_dep_blocked.task_id)
        assert e_dep.ready is False
        assert "dependencies_waiting" in e_dep.reasons
        assert e_dep.blocking_dependencies == (t_prereq_wait.task_id.value,)
        assert e_dep.satisfied_dependencies == (t_prereq_ok.task_id.value,)

        e_run = qstore.explain_task_readiness(t_running.task_id)
        assert e_run.ready is False and "phase_running" in e_run.reasons

        e_done = qstore.explain_task_readiness(t_done.task_id)
        assert e_done.ready is False and "phase_terminal:succeeded" in e_done.reasons

        e_grp = qstore.explain_task_readiness(t_grp_paused.task_id)
        assert e_grp.ready is False and e_grp.group_dispatch_state == "paused"
        assert "group_paused" in e_grp.reasons

        e_bar = qstore.explain_task_readiness(t_grp_cancelled.task_id)
        assert e_bar.ready is False and "group_cancellation_barrier" in e_bar.reasons

        e_miss = qstore.explain_task_readiness(_task_id(999))
        assert e_miss.found is False and e_miss.ready is False and "task_not_found" in e_miss.reasons

        e_bad = qstore.explain_task_readiness("not-a-task-id")
        assert e_bad.found is False and e_bad.ready is False and e_bad.coverage.state is CoverageState.UNVERIFIED


def test_readonly_guard_chmod_0555_and_missing_locks(tmp_path: Path) -> None:
    layout, _store, proj_store, task_store, _gs, ptx, obs_index, _verifier, qstore = _setup_env(tmp_path)
    tid = _task_id(201)
    _put_task(task_store, ptx, tid, phase="queued", paused=True, name="ro-task")
    _publish_rows(proj_store, obs_index, [_make_row(tid, phase="queued", paused=True, name="ro-task")])

    root = layout.shared_root
    before_entries = _snapshot_tree(root)
    _chmod_tree(root, 0o555, 0o444)
    try:
        with storage.read_only_guard("full_ro_0555"):
            assert qstore.list_tasks().coverage.state is CoverageState.VERIFIED
            assert qstore.list_history().coverage.state is CoverageState.VERIFIED
            assert qstore.lookup_prefix("ro-").status == "unique"
            assert qstore.dashboard_summary().paused_queued_count == 1
            paused_ids, p_env = qstore.query_paused_queued()
            assert p_env.state is CoverageState.VERIFIED and paused_ids == (tid.value,)
            exp = qstore.explain_task_readiness(tid)
            assert exp.coverage.state is CoverageState.VERIFIED and exp.paused is True
        assert _snapshot_tree(root) == before_entries
    finally:
        _chmod_tree(root, 0o755, 0o644)

    # Missing lock file under read_only_guard must NOT recreate locks and must report UNVERIFIED.
    lock_file = layout.scope_locks_dir / "observation" / f"{observation_shard_hex(tid)}.lock"
    lock_file.unlink()
    assert not lock_file.exists()
    with storage.read_only_guard("missing_lock_ro"):
        assert qstore.list_tasks().coverage.state is CoverageState.UNVERIFIED
        assert qstore.list_tasks().coverage.reason == ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref()
        assert qstore.list_history().coverage.state is CoverageState.UNVERIFIED
        assert qstore.lookup_prefix("ro-").status == "unverified"
        assert qstore.dashboard_summary().coverage.state is CoverageState.UNVERIFIED
        paused_ids, p_env = qstore.query_paused_queued()
        assert paused_ids == () and p_env.state is CoverageState.UNVERIFIED
        exp = qstore.explain_task_readiness(tid)
        assert exp.coverage.state is CoverageState.UNVERIFIED
    assert not lock_file.exists()


def test_dirty_and_corrupt_shard_degrade_honestly(tmp_path: Path) -> None:
    _layout, _store, proj_store, _ts, _gs, _ptx, obs_index, _verifier, qstore = _setup_env(tmp_path)
    tid = _task_id(301)
    hx = observation_shard_hex(tid)
    scope = observation_shard_scope_key(tid)
    _publish_rows(proj_store, obs_index, [_make_row(tid, phase="queued", paused=True, name="dirty-test")])

    # Dirty shard (pending tx not yet cleared) -> INCOMPLETE, never silently full-scanned.
    pending_tx = kernel.TxId("tx-dirty-pending")
    proj_store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            touches=(
                project.ScopeTouch(
                    scope_key=scope,
                    entity_kind="task",
                    subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                    subject_id=tid.value,
                    min_source_rev=2,
                    op_kind="upsert",
                ),
            ),
            tx_id=pending_tx,
            updated_at=_UTC,
        ),
        actor=_actor(),
    )
    res_dirty = qstore.list_tasks()
    assert res_dirty.coverage.state is CoverageState.INCOMPLETE
    assert res_dirty.coverage.verdict is kernel.ProofVerdict.INCOMPLETE
    assert scope in res_dirty.coverage.dirty_scope_ids
    assert res_dirty.items == ()
    assert qstore.lookup_prefix("dirty-").status == "unverified"
    assert qstore.query_paused_queued()[0] == ()

    # Clean up pending tx by applying rev=2 with pending_tx, then corrupt the shard page on disk.
    assert (
        obs_index.apply_task_deltas(
            scope,
            pending_tx,
            (
                MonotonicDelta(
                    pending_tx,
                    tid.value,
                    (2,),
                    "upsert",
                    0,
                    _make_row(tid, rev=2, phase="queued", paused=True, name="dirty-test").to_dict(),
                ),
            ),
            actor=_actor(),
        )
        == "published"
    )
    manifest = obs_index.read_shard_manifest(hx)
    assert manifest is not None
    page_ref = obs_index.iter_manifest_page_refs(hx, manifest)[0]
    page_path = obs_index.cow_store_for_shard(hx)._base_dir / page_ref.page_path
    raw = page_path.read_bytes()
    page_path.write_bytes(raw.replace(b"dirty-test", b"tampr-test", 1))

    res_corrupt = qstore.list_tasks()
    assert res_corrupt.coverage.state is CoverageState.UNVERIFIED
    assert res_corrupt.coverage.verdict is kernel.ProofVerdict.CORRUPT
    assert scope in res_corrupt.coverage.dirty_scope_ids
    assert res_corrupt.items == ()
    assert qstore.dashboard_summary().coverage.state is CoverageState.UNVERIFIED
    assert qstore.lookup_prefix("dirty-").status == "unverified"
    id_corrupt = qstore.lookup_id_prefix("dirty-")
    assert id_corrupt.status == "unverified"
    assert id_corrupt.coverage.verdict is kernel.ProofVerdict.CORRUPT


def test_uninitialized_shards_degrade_honestly(tmp_path: Path) -> None:
    store = storage.DurableStore()
    root = tmp_path / "fresh" / ".qexp"
    proj_store = project.ProjectStore(root, storage=store, require_class_a_for_multiwriter=False)
    proj_store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)
    obs_index = ObservationIndex(
        proj_store.layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=proj_store.locks,
        project_store=proj_store,
    )
    qstore = ObservationQueryStore(obs_index, reader=proj_store.reader, storage=store, locks=proj_store.locks)
    with storage.read_only_guard("uninit_ro"):
        page = qstore.list_tasks()
        assert page.coverage.state is CoverageState.UNVERIFIED
        assert page.items == ()
        assert qstore.lookup_prefix("abc").status == "unverified"
        assert qstore.lookup_id_prefix("abc").status == "unverified"
        assert qstore.lookup_exact_name("abc").status == "unverified"
        assert qstore.dashboard_summary().coverage.state is CoverageState.UNVERIFIED
        paused_ids, p_env = qstore.query_paused_queued()
        assert paused_ids == () and p_env.state is CoverageState.UNVERIFIED


def test_separated_id_prefix_and_exact_name_lookups_d08(tmp_path: Path) -> None:
    _layout, _store, proj_store, _ts, _gs, _ptx, obs_index, _verifier, qstore = _setup_env(tmp_path)
    tid_id = kernel.TaskId("abcd00000001")
    tid_id_2 = kernel.TaskId("abcd00000002")
    tid_name = kernel.TaskId("zzzz00000003")
    tid_name_prefix = kernel.TaskId("zzzz00000004")

    _publish_rows(
        proj_store,
        obs_index,
        [
            _make_row(tid_id, phase="queued", group_name=_GROUP_A.value, name="other-a"),
            _make_row(tid_name, phase="queued", group_name=_GROUP_A.value, name="abcd"),
            _make_row(tid_name_prefix, phase="queued", group_name=_GROUP_A.value, name="abcd-longer"),
        ],
    )

    # Combined lookup_prefix remains backward-compatible and sees both ID and name matches.
    assert qstore.lookup_prefix("abcd").status == "ambiguous"

    # Separated ID-prefix lookup proves unique ID match without name interference.
    id_res = qstore.lookup_id_prefix("abcd")
    assert id_res.coverage.state is CoverageState.VERIFIED
    assert id_res.status == "unique"
    assert id_res.match is not None and id_res.match.task_id == tid_id.value

    # Separated exact-name lookup matches only exact name (not "abcd-longer" and not ID).
    name_res = qstore.lookup_exact_name("abcd")
    assert name_res.coverage.state is CoverageState.VERIFIED
    assert name_res.status == "unique"
    assert name_res.match is not None and name_res.match.task_id == tid_name.value

    # Non-existent exact name returns verified not_found even when a longer name starts with it.
    assert qstore.lookup_exact_name("abc").status == "not_found"

    # Add a second task sharing the ID prefix: lookup_id_prefix becomes ambiguous with only ID matches.
    _publish_rows(
        proj_store,
        obs_index,
        [_make_row(tid_id_2, phase="queued", group_name=_GROUP_A.value, name="other-b")],
    )
    amb_id = qstore.lookup_id_prefix("abcd")
    assert amb_id.coverage.state is CoverageState.VERIFIED
    assert amb_id.status == "ambiguous"
    assert {r.task_id for r in amb_id.matches} == {tid_id.value, tid_id_2.value}

    # Duplicate exact names: 2 matches at limit=2 -> truncated=False; 3rd -> truncated=True.
    tid_dup_1 = kernel.TaskId("zzzz00000011")
    tid_dup_2 = kernel.TaskId("zzzz00000012")
    tid_dup_3 = kernel.TaskId("zzzz00000013")
    _publish_rows(
        proj_store,
        obs_index,
        [
            _make_row(tid_dup_1, phase="queued", group_name=_GROUP_A.value, name="dup-exact"),
            _make_row(tid_dup_2, phase="queued", group_name=_GROUP_A.value, name="dup-exact"),
        ],
    )
    dup2 = qstore.lookup_exact_name("dup-exact", limit=2)
    assert dup2.coverage.state is CoverageState.VERIFIED
    assert dup2.status == "ambiguous"
    assert len(dup2.matches) == 2
    assert dup2.truncated is False

    _publish_rows(
        proj_store,
        obs_index,
        [_make_row(tid_dup_3, phase="queued", group_name=_GROUP_A.value, name="dup-exact")],
    )
    dup3 = qstore.lookup_exact_name("dup-exact", limit=2)
    assert dup3.coverage.state is CoverageState.VERIFIED
    assert dup3.status == "ambiguous"
    assert len(dup3.matches) == 2
    assert dup3.truncated is True

    # Tombstone/deletion removes task from both lookup_id_prefix and lookup_exact_name.
    del_scope = observation_shard_scope_key(tid_dup_3)
    del_tx = kernel.TxId("tx-d08-del-01")
    proj_store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            touches=(
                project.ScopeTouch(
                    scope_key=del_scope,
                    entity_kind="task",
                    subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                    subject_id=tid_dup_3.value,
                    min_source_rev=2,
                    op_kind="delete",
                ),
            ),
            tx_id=del_tx,
            updated_at=_UTC,
        ),
        actor=_actor(),
    )
    assert (
        obs_index.apply_task_deltas(
            del_scope,
            del_tx,
            (MonotonicDelta(del_tx, tid_dup_3.value, (2,), "delete", 1, None),),
            actor=_actor(),
        )
        == "published"
    )
    after_del_name = qstore.lookup_exact_name("dup-exact", limit=2)
    assert after_del_name.status == "ambiguous"
    assert {r.task_id for r in after_del_name.matches} == {tid_dup_1.value, tid_dup_2.value}
    assert after_del_name.truncated is False
    assert qstore.lookup_id_prefix(tid_dup_3.value).status == "not_found"

    # Tight WorkBudget exhaustion returns unverified + truncated with BUDGET_EXHAUSTED.
    tight_policy = kernel.WorkBudgetPolicy(
        items_limit=1, operations_limit=1, bytes_limit=64, soft_deadline_ms=1000, initial_batch_size=1
    )
    tight_budget = kernel.WorkBudget(tight_policy, clock_ns=lambda: 0)
    id_exhausted = qstore.lookup_id_prefix("abcd", budget=tight_budget)
    assert id_exhausted.status == "unverified"
    assert id_exhausted.truncated is True
    assert id_exhausted.coverage.reason == ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
    tight_budget_2 = kernel.WorkBudget(tight_policy, clock_ns=lambda: 0)
    name_exhausted = qstore.lookup_exact_name("dup-exact", budget=tight_budget_2)
    assert name_exhausted.status == "unverified"
    assert name_exhausted.truncated is True
    assert name_exhausted.coverage.reason == ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()

    # Non-Base32 selector also enforces budget exhaustion during its bounded View '0' read_page probe.
    # Measure exact ops consumed by a full healthy non-Base32 lookup, then subtract 1 so
    # session open + manifests succeed and read_page hits BUDGET_EXHAUSTED.
    measure_policy = kernel.WorkBudgetPolicy(
        items_limit=64, operations_limit=1000, bytes_limit=16 * 1024 * 1024, soft_deadline_ms=5000, initial_batch_size=1
    )
    measure_budget = kernel.WorkBudget(measure_policy, clock_ns=lambda: 0)
    assert qstore.lookup_id_prefix("dirty-", budget=measure_budget).status == "not_found"
    probe_ops_limit = measure_budget.snapshot().operations_consumed - 1
    assert probe_ops_limit >= 1
    tight_budget_3 = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=64,
            operations_limit=probe_ops_limit,
            bytes_limit=16 * 1024 * 1024,
            soft_deadline_ms=5000,
            initial_batch_size=1,
        ),
        clock_ns=lambda: 0,
    )
    non_b32_exhausted = qstore.lookup_id_prefix("dirty-", budget=tight_budget_3)
    assert non_b32_exhausted.status == "unverified"
    assert non_b32_exhausted.truncated is True
    assert non_b32_exhausted.coverage.reason == ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
