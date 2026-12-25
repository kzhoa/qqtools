"""Integration tests for D10/P61 dashboard sampling, recency cutoff, and idle merging."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.app.queries import CoverageState, QueryFacade
from qqtools.plugins.qexp.app.queries.summary import build_ps_summary
from qqtools.plugins.qexp.projections.coverage import MonotonicDelta, ProjectionReasonCode
from qqtools.plugins.qexp.projections.observation import ObservationIndex, ObservationRow, observation_shard_hex

_NOW = datetime(2026, 12, 24, 15, 0, 0, tzinfo=timezone.utc)
_PROJECT_ID = kernel.ProjectId("proj-d10-test")
_MACHINE = kernel.MachineName("gpu-01")
_GROUP_A = kernel.GroupName("train-a")
_GROUP_B = kernel.GroupName("eval-b")
_RUNTIME_ID = kernel.RuntimeId("c" * 64)


def _actor() -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(kernel.PrincipalKind.LIVE_AGENT)
    return kernel.VerifiedActor(
        principal=kernel.PrincipalKind.LIVE_AGENT,
        machine_name=_MACHINE,
        capabilities=caps,
        runtime_id=_RUNTIME_ID,
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("reg-gen-1"),
    )


def _tid(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _ts(dt: datetime) -> str:
    return kernel.format_utc_seconds(dt)


def _row(
    task_id: kernel.TaskId,
    *,
    phase: str,
    group_name: str | None = None,
    name: str | None = None,
    phase_changed_at: datetime,
) -> ObservationRow:
    return ObservationRow(
        task_id=task_id.value,
        source_task_rev=1,
        tombstone_bit=0,
        submission_op_id=None,
        name=name if name is not None else f"task-{task_id.value}",
        group_name=group_name,
        phase=phase,
        paused=False,
        phase_changed_at=_ts(phase_changed_at),
        lane="gpu",
        requested_gpus=1,
        requested_cpus=None,
        queue_rank=10 if phase == "queued" else None,
        claim_machine=_MACHINE.value if phase == "running" else None,
        current_attempt_id=None,
        created_at=_ts(_NOW - timedelta(days=5)),
    )


def _setup_project(tmp_path: Path, rows: list[ObservationRow]) -> QueryFacade:
    dstore = storage.DurableStore()
    root = tmp_path / "shared" / ".qexp"
    proj_store = project.ProjectStore(root, storage=dstore, require_class_a_for_multiwriter=False)
    actor = _actor()
    proj_store.initialize_project(actor=actor, project_id=_PROJECT_ID, updated_at=_NOW)
    obs_index = ObservationIndex(
        proj_store.layout,
        project_id=_PROJECT_ID,
        storage=dstore,
        locks=proj_store.locks,
        project_store=proj_store,
    )
    for idx in range(project.OBSERVATION_SHARD_COUNT):
        obs_index.rebuild_shard(f"{idx:02x}", actor=actor, updated_at=_NOW)

    by_shard: dict[str, list[ObservationRow]] = {}
    for row in rows:
        by_shard.setdefault(observation_shard_hex(row.task_id), []).append(row)
    for hx, shard_rows in sorted(by_shard.items()):
        scope = kernel.ScopeKey(f"obs:{hx}")
        tx_id = kernel.TxId(f"tx-d10-{hx}")
        touch = project.ScopeTouch(
            scope_key=scope,
            entity_kind="task",
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            subject_id=shard_rows[0].task_id,
            min_source_rev=shard_rows[0].source_task_rev,
            op_kind="upsert",
        )
        proj_store.bump_scope_fences(
            project.BumpScopeFencesRequest(touches=(touch,), tx_id=tx_id, updated_at=_NOW),
            actor=actor,
        )
        deltas = tuple(
            MonotonicDelta(tx_id, r.task_id, (r.source_task_rev,), "upsert", 0, r.to_dict()) for r in shard_rows
        )
        assert obs_index.apply_task_deltas(scope, tx_id, deltas, actor=actor) == "published"

    return QueryFacade(shared_root=root, process_wide_guard=True)


def test_active_dashboard_caps_recent_failures_and_preserves_history_count(tmp_path: Path) -> None:
    """Active dashboard caps recent failures to 5 newest within 24h (global and group)."""
    active_a = _tid(1)
    active_b = _tid(2)
    # 7 recent failures in group A (hours ago: 1, 2, 3, 4, 5, 6, 7) + 2 old failures (>24h ago: 30, 48).
    recent_a = [_tid(10 + i) for i in range(7)]
    old_a = [_tid(30 + i) for i in range(2)]
    # 1 recent failure and 1 old failure in group B.
    recent_b = _tid(50)
    old_b = _tid(51)

    rows = [
        _row(active_a, phase="running", group_name=_GROUP_A.value, name="run-a", phase_changed_at=_NOW),
        _row(active_b, phase="queued", group_name=_GROUP_B.value, name="q-b", phase_changed_at=_NOW),
        *[
            _row(
                tid,
                phase="failed",
                group_name=_GROUP_A.value,
                name=f"fail-a-{i}",
                phase_changed_at=_NOW - timedelta(hours=i + 1),
            )
            for i, tid in enumerate(recent_a)
        ],
        *[
            _row(
                tid,
                phase="failed",
                group_name=_GROUP_A.value,
                name=f"old-a-{i}",
                phase_changed_at=_NOW - timedelta(hours=30 + i * 18),
            )
            for i, tid in enumerate(old_a)
        ],
        _row(
            recent_b,
            phase="failed",
            group_name=_GROUP_B.value,
            name="fail-b",
            phase_changed_at=_NOW - timedelta(minutes=30),
        ),
        _row(
            old_b, phase="failed", group_name=_GROUP_B.value, name="old-b", phase_changed_at=_NOW - timedelta(hours=36)
        ),
    ]
    facade = _setup_project(tmp_path, rows)

    # Global (ungrouped): 11 total failed; default recent_failed_limit=5 newest within 24h.
    ps_global = build_ps_summary(facade, now_utc=_NOW)
    assert ps_global.coverage.state is CoverageState.VERIFIED
    assert ps_global.phase_counts["failed"] == 11
    expected_global_ids = [recent_b.value, *[t.value for t in recent_a[:4]]]
    assert [r["task_id"] for r in ps_global.recent_failed_sample] == expected_global_ids
    assert any(h.label == "Inspect recent failure" and recent_b.value in h.command for h in ps_global.hints)

    # Group A filtered: 9 total failed; 5 newest within 24h.
    ps_group = build_ps_summary(facade, group=_GROUP_A.value, now_utc=_NOW)
    assert ps_group.coverage.state is CoverageState.VERIFIED
    assert ps_group.phase_counts["failed"] == 9
    assert [r["task_id"] for r in ps_group.recent_failed_sample] == [t.value for t in recent_a[:5]]
    assert any(h.label == "Inspect recent failure" and recent_a[0].value in h.command for h in ps_group.hints)

    # Advance now_utc past 24h boundary: all previously recent failures age out; counts preserved, hints suppressed.
    later = _NOW + timedelta(hours=26)
    for grp, expected_failed in ((None, 11), (_GROUP_A.value, 9)):
        ps_later = build_ps_summary(facade, group=grp, now_utc=later)
        assert ps_later.coverage.state is CoverageState.VERIFIED
        assert ps_later.phase_counts["failed"] == expected_failed
        assert ps_later.recent_failed_sample == ()
        assert not any("failure" in h.label.lower() for h in ps_later.hints)


def test_idle_dashboard_merges_terminal_phases_and_suppresses_failure_hints(tmp_path: Path) -> None:
    """Idle dashboard merges succeeded/failed/cancelled newest-first (cap 5) with no stale failure hints."""
    # Group A: 6 mixed terminal tasks (no active tasks).
    t_a_ok_old = _tid(101)
    t_a_fail_mid = _tid(102)
    t_a_cancel_new = _tid(103)
    t_a_ok_new = _tid(104)
    t_a_fail_old = _tid(105)
    t_a_cancel_old = _tid(106)
    # Group B: 1 very newest failed task + 1 active task? No, keep global idle too.
    t_b_fail_newest = _tid(201)

    rows = [
        _row(t_a_cancel_old, phase="cancelled", group_name=_GROUP_A.value, phase_changed_at=_NOW - timedelta(hours=60)),
        _row(t_a_fail_old, phase="failed", group_name=_GROUP_A.value, phase_changed_at=_NOW - timedelta(hours=50)),
        _row(t_a_ok_old, phase="succeeded", group_name=_GROUP_A.value, phase_changed_at=_NOW - timedelta(hours=40)),
        _row(t_a_fail_mid, phase="failed", group_name=_GROUP_A.value, phase_changed_at=_NOW - timedelta(hours=30)),
        _row(t_a_cancel_new, phase="cancelled", group_name=_GROUP_A.value, phase_changed_at=_NOW - timedelta(hours=20)),
        _row(t_a_ok_new, phase="succeeded", group_name=_GROUP_A.value, phase_changed_at=_NOW - timedelta(hours=10)),
        _row(t_b_fail_newest, phase="failed", group_name=_GROUP_B.value, phase_changed_at=_NOW - timedelta(hours=1)),
    ]
    facade = _setup_project(tmp_path, rows)

    # Global idle: top 5 merged across all 3 terminal phases; recent_failed_sample is empty; no failure hints.
    ps_global = build_ps_summary(facade, now_utc=_NOW)
    assert ps_global.coverage.state is CoverageState.VERIFIED
    assert ps_global.active_sample == ()
    assert ps_global.recent_failed_sample == ()
    assert dict(ps_global.phase_counts) == {"cancelled": 2, "failed": 3, "succeeded": 2}
    assert [r["task_id"] for r in ps_global.recent_terminal_sample] == [
        t_b_fail_newest.value,
        t_a_ok_new.value,
        t_a_cancel_new.value,
        t_a_fail_mid.value,
        t_a_ok_old.value,
    ]
    assert not any("failure" in h.label.lower() for h in ps_global.hints)

    # Group A idle: top 5 merged across all 3 terminal phases; exact group counts preserved.
    ps_group = build_ps_summary(facade, group=_GROUP_A.value, now_utc=_NOW)
    assert ps_group.coverage.state is CoverageState.VERIFIED
    assert ps_group.active_sample == ()
    assert ps_group.recent_failed_sample == ()
    assert dict(ps_group.phase_counts) == {"cancelled": 2, "failed": 2, "succeeded": 2}
    assert [r["task_id"] for r in ps_group.recent_terminal_sample] == [
        t_a_ok_new.value,
        t_a_cancel_new.value,
        t_a_fail_mid.value,
        t_a_ok_old.value,
        t_a_fail_old.value,
    ]
    assert not any("failure" in h.label.lower() for h in ps_group.hints)


@pytest.mark.parametrize("group", [None, _GROUP_A.value])
def test_exact_24h_boundary_and_cutoff_validation(tmp_path: Path, group: str | None) -> None:
    """Exactly 24h old failure is included; 24h + 1s is excluded; explicit None is unfiltered."""
    t_active = _tid(301)
    t_exact = _tid(302)
    t_just_over = _tid(303)
    rows = [
        _row(t_active, phase="running", group_name=_GROUP_A.value, phase_changed_at=_NOW),
        _row(t_exact, phase="failed", group_name=_GROUP_A.value, phase_changed_at=_NOW - timedelta(hours=24)),
        _row(
            t_just_over,
            phase="failed",
            group_name=_GROUP_A.value,
            phase_changed_at=_NOW - timedelta(hours=24, seconds=1),
        ),
    ]
    facade = _setup_project(tmp_path, rows)

    # Default 24h cutoff: room under cap (limit=5), only exact 24h task included.
    ps = build_ps_summary(facade, group=group, now_utc=_NOW)
    assert ps.coverage.state is CoverageState.VERIFIED
    assert ps.phase_counts["failed"] == 2
    assert [r["task_id"] for r in ps.recent_failed_sample] == [t_exact.value]
    assert any(h.label == "Inspect recent failure" and t_exact.value in h.command for h in ps.hints)

    # Aware non-UTC now_utc representing the exact same instant yields the same result.
    now_plus_2 = _NOW.astimezone(timezone(timedelta(hours=2)))
    ps_tz = build_ps_summary(facade, group=group, now_utc=now_plus_2)
    assert [r["task_id"] for r in ps_tz.recent_failed_sample] == [t_exact.value]

    # Advance 1 second: t_exact ages out too.
    ps_after = build_ps_summary(facade, group=group, now_utc=_NOW + timedelta(seconds=1))
    assert ps_after.phase_counts["failed"] == 2
    assert ps_after.recent_failed_sample == ()
    assert not any("failure" in h.label.lower() for h in ps_after.hints)

    # Explicit recent_failed_since=None returns all historical failures unfiltered,
    # while still suppressing failure hints for >24h failures.
    ps_unfiltered = build_ps_summary(facade, group=group, recent_failed_since=None, now_utc=_NOW + timedelta(hours=2))
    assert [r["task_id"] for r in ps_unfiltered.recent_failed_sample] == [t_exact.value, t_just_over.value]
    assert not any("failure" in h.label.lower() for h in ps_unfiltered.hints)

    # Explicit UTC cutoff override.
    explicit = _ts(_NOW - timedelta(hours=24, seconds=1))
    ps_explicit = build_ps_summary(facade, group=group, recent_failed_since=explicit, now_utc=_NOW)
    assert [r["task_id"] for r in ps_explicit.recent_failed_sample] == [t_exact.value, t_just_over.value]

    # Invalid empty cutoff and naive now_utc both fail closed with ValidationError.
    with pytest.raises(kernel.ValidationError):
        build_ps_summary(facade, group=group, recent_failed_since="")
    with pytest.raises(kernel.ValidationError, match="now_utc"):
        build_ps_summary(facade, group=group, now_utc=datetime(2026, 12, 24, 15, 0, 0))


def test_idle_group_in_active_project_and_active_limit_zero(tmp_path: Path) -> None:
    """Idle group merges terminals even when another group is active; active_limit=0 stays active."""
    t_b_run = _tid(401)
    t_b_fail = _tid(402)
    t_a_ok = _tid(403)
    t_a_fail = _tid(404)
    t_a_cancel = _tid(405)
    rows = [
        _row(t_b_run, phase="running", group_name=_GROUP_B.value, phase_changed_at=_NOW),
        _row(t_b_fail, phase="failed", group_name=_GROUP_B.value, phase_changed_at=_NOW - timedelta(minutes=10)),
        _row(t_a_ok, phase="succeeded", group_name=_GROUP_A.value, phase_changed_at=_NOW - timedelta(minutes=30)),
        _row(t_a_fail, phase="failed", group_name=_GROUP_A.value, phase_changed_at=_NOW - timedelta(minutes=20)),
        _row(t_a_cancel, phase="cancelled", group_name=_GROUP_A.value, phase_changed_at=_NOW - timedelta(minutes=5)),
    ]
    facade = _setup_project(tmp_path, rows)

    # Group A is idle inside a globally active project.
    ps_idle_a = build_ps_summary(facade, group=_GROUP_A.value, now_utc=_NOW)
    assert ps_idle_a.coverage.state is CoverageState.VERIFIED
    assert ps_idle_a.active_sample == ()
    assert ps_idle_a.recent_failed_sample == ()
    assert [r["task_id"] for r in ps_idle_a.recent_terminal_sample] == [
        t_a_cancel.value,
        t_a_fail.value,
        t_a_ok.value,
    ]
    assert not any("failure" in h.label.lower() for h in ps_idle_a.hints)

    # active_limit=0 with positive active count MUST still behave as active (not idle).
    ps_global_lim0 = build_ps_summary(facade, active_limit=0, now_utc=_NOW)
    assert ps_global_lim0.coverage.state is CoverageState.VERIFIED
    assert ps_global_lim0.active_sample == ()
    assert ps_global_lim0.phase_counts["running"] == 1
    assert [r["task_id"] for r in ps_global_lim0.recent_failed_sample] == [t_b_fail.value, t_a_fail.value]
    assert [r["task_id"] for r in ps_global_lim0.recent_terminal_sample] == [t_a_cancel.value, t_a_ok.value]
    assert any(h.label == "Inspect recent failure" and t_b_fail.value in h.command for h in ps_global_lim0.hints)


@pytest.mark.parametrize("group", [None, _GROUP_A.value])
def test_budget_exhaustion_returns_empty_samples_without_failure_hints(tmp_path: Path, group: str | None) -> None:
    """Budget exhaustion yields degraded coverage, empty samples, and zero failure hints."""
    t_run = _tid(501)
    t_fail = _tid(502)
    rows = [
        _row(t_run, phase="running", group_name=_GROUP_A.value, phase_changed_at=_NOW),
        _row(t_fail, phase="failed", group_name=_GROUP_A.value, phase_changed_at=_NOW - timedelta(minutes=5)),
    ]
    facade = _setup_project(tmp_path, rows)

    tiny_budget = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=1,
            operations_limit=1,
            bytes_limit=16,
            soft_deadline_ms=1_000,
            initial_batch_size=1,
        ),
        clock_ns=lambda: 0,
    )
    ps = build_ps_summary(facade, group=group, now_utc=_NOW, budget=tiny_budget)
    assert ps.coverage.state is CoverageState.INCOMPLETE
    assert ps.coverage.reason == ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
    assert ps.active_sample == ()
    assert ps.recent_failed_sample == ()
    assert ps.recent_terminal_sample == ()
    assert not any("failure" in h.label.lower() for h in ps.hints)
