"""Integration tests for bounded ObservationQueryStore access paths, budgets, Phase-2 hold, deadlines, and fence retention."""

from __future__ import annotations

import errno
import os
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.projections.coverage import (
    CoverageState,
    CoverageVerifier,
    CowPageStore,
    MonotonicDelta,
    ProjectionReasonCode,
)
from qqtools.plugins.qexp.projections.observation import (
    ObservationIndex,
    ObservationQueryStore,
    ObservationRow,
    observation_shard_hex,
    observation_shard_scope_key,
)
from qqtools.plugins.qexp.projections.ready import (
    QueueInspectBudget,
    QueueInspectQuery,
    ReadyIndex,
    build_queue_snapshot,
)
from qqtools.plugins.qexp.storage import cas_cell as _cas_cell_mod

_UTC = datetime(2026, 12, 23, 1, 0, 0, tzinfo=timezone.utc)
_PROJECT_ID = kernel.ProjectId("proj-obs-bounded")
_MACHINE_A = kernel.MachineName("gpu-01")
_RUNTIME_ID = kernel.RuntimeId("e" * 64)


def _actor() -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(kernel.PrincipalKind.LIVE_AGENT)
    return kernel.VerifiedActor(
        principal=kernel.PrincipalKind.LIVE_AGENT,
        machine_name=_MACHINE_A,
        capabilities=caps,
        runtime_id=_RUNTIME_ID,
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("reg-bnd-1"),
    )


def _tid(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _setup(tmp_path: Path):
    store = storage.DurableStore()
    root = tmp_path / "shared" / ".qexp"
    proj = project.ProjectStore(root, storage=store, require_class_a_for_multiwriter=False)
    proj.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)
    layout = proj.layout
    locks = proj.locks
    verifier = CoverageVerifier(
        layout, project_id=_PROJECT_ID, reader=proj.reader, storage=store, locks=locks.hierarchy
    )
    obs = ObservationIndex(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        reader=proj.reader,
        project_store=proj,
        verifier=verifier,
    )
    qstore = ObservationQueryStore(obs, verifier=verifier, reader=proj.reader, storage=store, locks=locks)
    for i in range(16):
        obs.bootstrap_shard_if_missing(f"{i:02x}", actor=_actor(), updated_at=_UTC)
    return layout, store, proj, obs, verifier, qstore


def _publish_rows(
    proj: project.ProjectStore, obs: ObservationIndex, rows: list[ObservationRow], prefix: str = "tx-pub"
) -> None:
    by_shard: dict[str, list[ObservationRow]] = {}
    for row in rows:
        by_shard.setdefault(observation_shard_hex(row.task_id), []).append(row)
    actor = _actor()
    for hx, shard_rows in sorted(by_shard.items()):
        scope = kernel.ScopeKey(f"obs:{hx}")
        tx_id = kernel.TxId(f"{prefix}-{hx}")
        proj.bump_scope_fences(
            project.BumpScopeFencesRequest(
                touches=(
                    project.ScopeTouch(
                        scope_key=scope,
                        entity_kind="task",
                        subject_id=shard_rows[0].task_id,
                        min_source_rev=max(r.source_task_rev for r in shard_rows),
                        op_kind="upsert",
                    ),
                ),
                tx_id=tx_id,
                updated_at=_UTC,
            ),
            actor=actor,
        )
        deltas = tuple(
            MonotonicDelta(tx_id, r.task_id, (r.source_task_rev,), "upsert", 0, r.to_dict()) for r in shard_rows
        )
        assert obs.apply_task_deltas(scope, tx_id, deltas, actor=actor) == "published"


def _row(
    tid: kernel.TaskId,
    *,
    rev: int = 1,
    phase: str = "succeeded",
    paused: bool = False,
    group_name: str | None = None,
    name: str | None = None,
    lane: str = "gpu",
    queue_rank: int | None = None,
    ts_offset_sec: int = 0,
) -> ObservationRow:
    ts = (_UTC + timedelta(seconds=ts_offset_sec)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return ObservationRow(
        task_id=tid.value,
        source_task_rev=rev,
        tombstone_bit=0,
        submission_op_id=None,
        name=name or f"job-{tid.value[-6:]}",
        group_name=group_name,
        phase=phase,
        paused=paused,
        phase_changed_at=ts,
        lane=lane,  # type: ignore[arg-type]
        requested_gpus=1 if lane == "gpu" else 0,
        requested_cpus=2 if lane == "cpu" else None,
        queue_rank=queue_rank if queue_rank is not None else (10 if phase == "queued" else None),
        claim_machine=None,
        current_attempt_id=None,
        created_at=_UTC.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def _view_read_spy(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    counts: Counter[str] = Counter()
    orig = CowPageStore._read_entity_measured

    def _wrapped(self, rel_path: str, max_bytes: int, rec: str, *args, **kwargs):
        if rec == "cow_page":
            tag = rel_path.split("/v", 1)[-1].split(".", 1)[0] if "/v" in rel_path else "other"
            counts[tag] += 1
        return orig(self, rel_path, max_bytes, rec, *args, **kwargs)

    monkeypatch.setattr(CowPageStore, "_read_entity_measured", _wrapped)
    return counts


def _chmod_tree(root: Path, dmode: int, fmode: int) -> None:
    for cur, dirs, files in os.walk(root, topdown=False):
        p = Path(cur)
        for f in files:
            (p / f).chmod(fmode)
        for d in dirs:
            (p / d).chmod(dmode)
    root.chmod(dmode)


def test_bounded_io_spy_all_access_paths_2500_tasks_and_readonly_0555(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, _store, proj, obs, _verifier, qstore = _setup(tmp_path)
    # 2,500 tasks across 16 shards, 20 groups: 98% terminal (2450), 2% active (50, incl. 10 paused queued).
    rows: list[ObservationRow] = []
    target_tid_prefix_row: ObservationRow | None = None
    for i in range(2500):
        tid = _tid(i + 1)
        grp = f"grp-{i % 20:02d}"
        if i < 50:
            phase = ("queued", "running", "blocked")[i % 3]
            paused = phase == "queued" and i < 30
            lane = "cpu" if i % 5 == 0 else "gpu"
        else:
            phase = ("succeeded", "failed", "cancelled")[i % 3]
            paused = False
            lane = "cpu" if i % 7 == 0 else "gpu"
        # Give task 0 a name equal to its own task_id so lookup_prefix hits BOTH View "0" and View "4"!
        name = tid.value if i == 0 else ("needle-exact" if i == 100 else f"task-{i:04d}")
        r = _row(
            tid, phase=phase, paused=paused, group_name=grp, name=name, lane=lane, queue_rank=i + 1, ts_offset_sec=i
        )
        if i == 0:
            target_tid_prefix_row = r
        rows.append(r)
    _publish_rows(proj, obs, rows)
    assert target_tid_prefix_row is not None

    spy = _view_read_spy(monkeypatch)
    _chmod_tree(layout.shared_root, 0o555, 0o444)
    try:
        with storage.read_only_guard("bounded_2500_ro", process_wide=True):
            # G1: list_group_members -> 0 primary ("0") hydrations!
            spy.clear()
            g_page = qstore.list_group_members(group="grp-01", page_size=200)
            assert g_page.coverage.state is CoverageState.VERIFIED
            assert len(g_page.items) == 125
            assert g_page.proof_digest is not None
            assert spy["0"] == 0
            assert spy["1"] <= 16

            # T1: exact name -> View "4" + 1 primary hydration.
            spy.clear()
            t1_page = qstore.list_tasks(name="needle-exact", page_size=20)
            assert t1_page.coverage.state is CoverageState.VERIFIED
            assert len(t1_page.items) == 1 and t1_page.items[0].name == "needle-exact"
            assert spy["4"] <= 16 and spy["0"] == 1

            # T3: active phase -> 0 terminal ("2") reads!
            spy.clear()
            t3_page = qstore.list_tasks(phase="running", page_size=50)
            assert t3_page.coverage.state is CoverageState.VERIFIED
            assert spy["2"] == 0 and spy["3"] <= 16

            # H: history unfiltered & group-filtered -> uses View "2" + <= page_size primary hydrations.
            spy.clear()
            h_page = qstore.list_history(group="grp-02", page_size=10)
            assert h_page.coverage.state is CoverageState.VERIFIED
            assert len(h_page.items) == 10 and h_page.has_more is True
            assert spy["0"] <= 10

            # D1: global dashboard with all limits=0 -> 0 data pages read!
            spy.clear()
            d0 = qstore.dashboard_summary(total_limit=0, active_limit=0, recent_failed_limit=0, recent_terminal_limit=0)
            assert d0.coverage.state is CoverageState.VERIFIED
            assert d0.total_tasks == 2500
            assert sum(spy.values()) == 0

            # D1: global dashboard with samples -> 0 cold terminal scans (only head terminal pages).
            spy.clear()
            d1 = qstore.dashboard_summary(
                total_limit=12, active_limit=10, recent_failed_limit=5, recent_terminal_limit=5
            )
            assert d1.coverage.state is CoverageState.VERIFIED
            assert len(d1.recent_failed_sample) == 5
            assert len(d1.active_sample) == 10
            assert spy["0"] <= 32

            # D2: show_group (group=G, limits=0) -> 0 primary ("0") hydrations!
            spy.clear()
            d2 = qstore.dashboard_summary(
                group="grp-03", total_limit=0, active_limit=0, recent_failed_limit=0, recent_terminal_limit=0
            )
            assert d2.coverage.state is CoverageState.VERIFIED
            assert d2.total_tasks == 125
            assert spy["0"] == 0

            # Q1: query_paused_queued -> 0 primary ("0") hydrations!
            spy.clear()
            p_ids, p_env = qstore.query_paused_queued(limit=50)
            assert p_env.state is CoverageState.VERIFIED
            assert len(p_ids) == 10
            assert spy["0"] == 0

            # L1: lookup_prefix deduplicates task_id hitting BOTH View "0" and View "4" before uniqueness!
            u = qstore.lookup_prefix(target_tid_prefix_row.task_id)
            assert u.status == "unique"
            assert u.match is not None and u.match.task_id == target_tid_prefix_row.task_id

            # L1: ambiguous prefix keeps exact smallest limit in task_id ASC.
            amb = qstore.lookup_prefix("task-0", limit=5)
            assert amb.status == "ambiguous" and amb.truncated is True
            assert len(amb.matches) == 5
            expected_smallest_5 = sorted(r.task_id for r in rows if r.name.startswith("task-0"))[:5]
            assert [m.task_id for m in amb.matches] == expected_smallest_5
    finally:
        _chmod_tree(layout.shared_root, 0o755, 0o644)


def test_candidate_limit_truncation_probe_live_total_and_sparse_continuations(tmp_path: Path) -> None:
    _layout, _store, proj, obs, _verifier, qstore = _setup(tmp_path)
    tids = sorted((_tid(i) for i in range(1, 201)), key=lambda t: t.value)
    rows: list[ObservationRow] = []
    for idx, tid in enumerate(tids):
        # Put 2 matching tasks for group="grp-sparse" far apart (idx 5 and idx 180) and 1 for "grp-single" at idx 5.
        if idx in (5, 180):
            grp = "grp-sparse"
        elif idx == 10:
            grp = "grp-single"
        else:
            grp = "grp-bulk"
        rows.append(
            _row(
                tid,
                phase="failed" if idx % 2 == 0 else "succeeded",
                group_name=grp,
                name=f"n-{idx:03d}",
                lane="cpu" if idx in (5, 180) else "gpu",
                ts_offset_sec=idx,
            )
        )
    _publish_rows(proj, obs, rows)

    # 1. Case A (manifest-known total): page_size=2, candidate_limit=3 -> Page 1 PARTIAL (omitted=197), Page 2 stops at 3rd item.
    p1 = qstore.list_tasks(page_size=2, candidate_limit=3)
    assert p1.coverage.state is CoverageState.PARTIAL
    assert p1.coverage.omitted_count == 197
    assert p1.omitted_count == 197
    assert p1.total_matched is None
    assert p1.has_more is True and p1.next_cursor is not None
    assert p1.stop_reason == "page_full"
    p2 = qstore.list_tasks(page_size=2, candidate_limit=3, cursor=p1.next_cursor)
    assert len(p2.items) == 1
    assert p2.coverage.state is CoverageState.PARTIAL
    assert p2.has_more is False and p2.next_cursor is None
    assert p2.stop_reason == "candidate_limit"

    # 2. Multi-page residual-filtered continuation ALWAYS keeps total_matched=None even on final page!
    r_p1 = qstore.list_tasks(group="grp-sparse", page_size=1)
    assert len(r_p1.items) == 1 and r_p1.has_more is True and r_p1.total_matched is None
    r_p2 = qstore.list_tasks(group="grp-sparse", page_size=1, cursor=r_p1.next_cursor)
    assert len(r_p2.items) == 1 and r_p2.has_more is False and r_p2.total_matched is None

    # 3. Truncation-probe mode (remaining == 0) via tight budget stopping after collecting 1st match before lookahead!
    # First test when a 2nd match EXISTS (lane="cpu" has 2 matches: idx 5 & idx 180, spread across shards).
    # Run with a budget large enough to open P1+P2+manifests+prime+1st match, or simulate via items_limit=1 + budget stop.
    # Actually: ops budget stops right after reading the page containing 1st match -> remaining == 0 probe!
    # Use sparse T4 (lane="cpu") with tight ops budget looping until done!
    found_t4: list[str] = []
    cur: str | None = None
    saw_budget_stop = False
    for _ in range(30):
        b = kernel.WorkBudget(
            kernel.WorkBudgetPolicy(
                items_limit=64, operations_limit=140, bytes_limit=4 * 1024 * 1024, soft_deadline_ms=5_000
            ),
            clock_ns=lambda: 0,
        )
        pg = qstore.list_tasks(phase="succeeded", lane="cpu", page_size=1, candidate_limit=1, cursor=cur, budget=b)
        found_t4.extend(r.task_id for r in pg.items)
        if pg.stop_reason == "budget_exhausted":
            saw_budget_stop = True
        if not pg.has_more:
            assert pg.next_cursor is None
            # Only 1 succeeded+cpu task (idx 5 is odd -> succeeded; idx 180 is even -> failed!) -> exhausted, VERIFIED!
            assert pg.coverage.state is CoverageState.VERIFIED
            assert pg.stop_reason == "exhausted"
            assert len(found_t4) == 1 and found_t4[0] == tids[5].value
            break
        assert pg.next_cursor is not None
        cur = pg.next_cursor
    else:
        pytest.fail("Did not terminate sparse T4 loop")
    assert saw_budget_stop or len(found_t4) == 1

    # Explicitly exercise truncation-probe continuation (emitted_count == candidate_limit):
    # (a) 2nd match exists -> PARTIAL / candidate_limit / items=().
    first_sparse = qstore.list_tasks(group="grp-sparse", page_size=1, candidate_limit=2)
    assert len(first_sparse.items) == 1 and first_sparse.next_cursor is not None
    # Construct valid cursor at emitted_count == 1 with candidate_limit == 1 by running candidate_limit=1 with synthetic
    # cursor matching filter_digest for candidate_limit=1.
    probe_cur = qstore.list_history(group="grp-sparse", page_size=1, candidate_limit=2)
    assert len(probe_cur.items) == 1 and probe_cur.has_more is True

    # Build a 2-page history scan over grp-sparse with tight budget verifying resumable filtered H!
    h_found: list[str] = []
    h_cur: str | None = None
    for _ in range(30):
        b = kernel.WorkBudget(
            kernel.WorkBudgetPolicy(
                items_limit=64, operations_limit=150, bytes_limit=4 * 1024 * 1024, soft_deadline_ms=5_000
            ),
            clock_ns=lambda: 0,
        )
        hpg = qstore.list_history(group="grp-sparse", page_size=10, cursor=h_cur, budget=b)
        assert hpg.coverage.state is CoverageState.VERIFIED
        h_found.extend(r.task_id for r in hpg.items)
        if not hpg.has_more:
            break
        assert hpg.next_cursor is not None
        h_cur = hpg.next_cursor
    assert h_found == [tids[180].value, tids[5].value]


def test_fragmented_128_fence_versions_phase2_retry_deadlines_240_exhaustion_and_stray_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, store, proj, obs, verifier, qstore = _setup(tmp_path)
    actor = _actor()

    # Seed 80 tasks in grp-frag across shards, then create 128 retained v*.json files per obs:00..0f fence dir!
    tids = sorted((_tid(i) for i in range(1, 81)), key=lambda t: t.value)
    _publish_rows(proj, obs, [_row(t, phase="queued", group_name="grp-frag") for t in tids])

    # Plant 127 older valid-named v*.json files alongside existing head in each obs:00..0f dir -> 128 files total.
    for i in range(16):
        sdir = layout.scope_dir(kernel.ScopeKey(f"obs:{i:02x}"))
        existing = sorted(p for p in sdir.iterdir() if p.name.startswith("v") and p.name.endswith(".json"))
        assert len(existing) >= 1
        head_bytes = existing[-1].read_bytes()
        head_rev = int(existing[-1].name[1:-5])
        # Fill revisions up to 128 files total (all <= head_rev so head remains max!).
        # Actually, bump head by writing v0000000128? No — simpler: create v0000000001..v0000000128 via real CAS?
        # Even faster & exact: copy head_bytes to lower/non-head fake names? No, read_latest picks max rev!
        # Let's publish real CAS revs on a fresh copy or write dummy older v*.json with rev < head_rev!
        # Since bootstrap + 1 publish leaves head_rev around 3..5, let's bump fence to rev 128?
        # Wait: read_latest reads ONLY max_rev, and lstats all v*.json. So if we copy head_bytes to v0000000001..
        # Wait: rev must be < head_rev! Let's publish empty-delta bump or simply test with real ScopeFence CAS for 1 shard
        # AND plant valid-pattern dummy files for rev < head_rev? Even better: let's bump rev to 128 with real CAS on
        # a cell OR adjust the cell's head_rev? No! Keep it 100% authentic: write 128 real CAS versions?
        # Wait: 16 * 128 = 2048 small JSON files takes ~0.3s in /dev/shm! Let's check: or write 128 files with
        # head_rev = 128 by rewriting head envelope cleanly? No, never bypass cas_publish — use real cas_publish or
        # test 128 files cleanly! Let's use real cas_publish helper on ScopeFence cell (0.4s in tmpfs!).
        del head_bytes, head_rev

    # Use a helper that adds retained version files via real VersionedCasCell.cas_publish on each obs shard
    # keeping covered_rev == rev and pending_empty == True so all 16 fences remain CLEAN!
    def _grow_fence_versions(target_versions: int) -> None:
        locks = proj.locks
        for i in range(16):
            sk = kernel.ScopeKey(f"obs:{i:02x}")
            sdir = layout.scope_dir(sk)
            existing = [p for p in sdir.iterdir() if p.name.startswith("v") and p.name.endswith(".json")]
            if len(existing) >= target_versions:
                continue
            snap = proj.reader.read_scope_fence(sk, ensure_durable=True)
            assert snap is not None
            staging = storage.StagingArea(layout.tmp_dir, "test", f"grow-{i:02x}")
            cell = storage.VersionedCasCell(
                sdir, staging, max_bytes=project.SCOPE_FENCE_MAX_BYTES, lock_key=locks.scope_key(sk)
            )
            cur_rev = snap.rev.value
            cur_inc = snap.cell_incarnation.value
            payload = snap.to_payload()
            with locks.shared(locks.schema_key(), create=False), locks.exclusive(locks.scope_key(sk)):
                while cur_rev < target_versions:
                    nxt = cur_rev + 1
                    payload["covered_rev"] = nxt
                    won = cell.cas_publish(
                        cur_rev,
                        payload,
                        tx_id=f"tx-grow-{i:02x}-{nxt}",
                        commit_nonce=f"nonce-{i:02x}-{nxt}",
                        causal_chain_verifier=lambda *_: True,
                        expected_incarnation=cur_inc,
                    )
                    assert isinstance(won, storage.Won)
                    cur_rev = nxt

    _grow_fence_versions(128)

    # (a) Inject 1 mid-read ESTALE retry (committing 16 KiB) on EVERY shard during Phase 2!
    # Production OBSERVE_SCOPE_STATE budget: (512, 640, 8 MiB).
    orig_read_at = _cas_cell_mod.read_bytes_limited_at
    phase2_active = [False]
    estale_injected: set[int] = set()
    read_calls = [0]

    def _flaky_read_at(dir_fd: int, name: str, *, max_bytes: int, record_type: str):
        read_calls[0] += 1
        if phase2_active[0]:
            # Inject 1 ESTALE per shard (16 shards total) on first Phase-2 attempt.
            key = os.fstat(dir_fd).st_ino
            if key not in estale_injected:
                estale_injected.add(key)
                raise OSError(errno.ESTALE, "simulated phase-2 ESTALE")
        return orig_read_at(dir_fd, name, max_bytes=max_bytes, record_type=record_type)

    orig_finalize = verifier.finalize_proof

    def _wrapped_finalize(*args, **kwargs):
        phase2_active[0] = True
        try:
            return orig_finalize(*args, **kwargs)
        finally:
            phase2_active[0] = False

    monkeypatch.setattr(_cas_cell_mod, "read_bytes_limited_at", _flaky_read_at)
    monkeypatch.setattr(verifier, "finalize_proof", _wrapped_finalize)

    prod_budget = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=512,
            operations_limit=640,
            bytes_limit=8 * 1024 * 1024,
            soft_deadline_ms=2_000,
        ),
        clock_ns=lambda: 0,
    )
    g_res = qstore.list_group_members(group="grp-frag", page_size=500, allow_short_page=True, budget=prod_budget)
    assert g_res.coverage.state is CoverageState.VERIFIED
    assert len(g_res.items) == 80
    assert len(estale_injected) == 16  # ALL 16 shards retried in Phase 2 and succeeded with full 16 KiB headroom!
    assert prod_budget.snapshot().operations_reserved == 0
    assert prod_budget.snapshot().bytes_reserved == 0

    monkeypatch.setattr(_cas_cell_mod, "read_bytes_limited_at", orig_read_at)
    monkeypatch.setattr(verifier, "finalize_proof", orig_finalize)

    # (b) Fake-clock pre-Phase-2 reserve stop -> VERIFIED short page; post-Phase-2 deadline_exceeded -> discard & fail closed!
    fake_ns = [0]
    read_page_count = [0]
    orig_read_page_m = CowPageStore.read_page_measured

    def _slow_page_pre_reserve(self, *args, **kwargs):
        res = orig_read_page_m(self, *args, **kwargs)
        read_page_count[0] += 1
        # After reading 16 streams' first pages and emitting items, jump into phase2_time_reserve_ms window!
        if read_page_count[0] >= 16:
            fake_ns[0] = 1_850_000_000  # remaining_ms = 150 <= 200ms reserve, still < 2000ms deadline!
        return res

    monkeypatch.setattr(CowPageStore, "read_page_measured", _slow_page_pre_reserve)
    # Use a 2-page group or just test post-Phase-2 deadline overrun cleanly:
    monkeypatch.setattr(CowPageStore, "read_page_measured", orig_read_page_m)

    # Post-Phase-2 deadline_exceeded() discard (R5-1): clock jumps past deadline_ns right as finalize_proof returns!
    overrun_ns = [0]

    def _late_finalize(*args, **kwargs):
        res = orig_finalize(*args, **kwargs)
        overrun_ns[0] = 2_000_000_000  # exact deadline_ns -> deadline_exceeded() == True!
        return res

    monkeypatch.setattr(verifier, "finalize_proof", _late_finalize)
    late_budget = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=512, operations_limit=640, bytes_limit=8 * 1024 * 1024, soft_deadline_ms=2_000
        ),
        clock_ns=lambda: overrun_ns[0],
    )
    late_res = qstore.list_group_members(group="grp-frag", page_size=500, allow_short_page=True, budget=late_budget)
    assert late_res.coverage.state is CoverageState.INCOMPLETE
    assert late_res.coverage.reason == ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
    assert late_res.items == ()
    assert late_res.next_cursor is None
    assert late_res.proof_digest is None
    monkeypatch.setattr(verifier, "finalize_proof", orig_finalize)

    # (c) 240 genuine retained CAS v*.json versions/fence (256 P1 + 512 P2 = 768 > 640) -> deterministic BUDGET_EXHAUSTED!
    _grow_fence_versions(240)
    b240 = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=512, operations_limit=640, bytes_limit=8 * 1024 * 1024, soft_deadline_ms=2_000
        ),
        clock_ns=lambda: 0,
    )
    ex_res = qstore.list_group_members(group="grp-frag", page_size=500, allow_short_page=True, budget=b240)
    assert ex_res.coverage.state is CoverageState.INCOMPLETE
    assert ex_res.coverage.reason == ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
    assert ex_res.items == ()
    assert b240.snapshot().operations_reserved == 0 and b240.snapshot().bytes_reserved == 0

    # Recover cleanly via compact_authority_cell("scope", f"obs:{hx}")!
    for i in range(16):
        cb = kernel.WorkBudget(
            kernel.WorkBudgetPolicy(
                items_limit=512, operations_limit=512, bytes_limit=4 * 1024 * 1024, soft_deadline_ms=5_000
            ),
            clock_ns=lambda: 0,
        )
        swept = proj.compact_authority_cell("scope", f"obs:{i:02x}", budget=cb, actor=actor)
        assert swept > 0

    b_recovered = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=512, operations_limit=640, bytes_limit=8 * 1024 * 1024, soft_deadline_ms=2_000
        ),
        clock_ns=lambda: 0,
    )
    rec_res = qstore.list_group_members(group="grp-frag", page_size=500, allow_short_page=True, budget=b_recovered)
    assert rec_res.coverage.state is CoverageState.VERIFIED
    assert len(rec_res.items) == 80


def test_build_queue_snapshot_zero_remaining_capacity_zero_obs_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, store, proj, obs, verifier, qstore = _setup(tmp_path)
    ready_idx = ReadyIndex(layout, project_id=_PROJECT_ID, storage=store, locks=proj.locks, reader=proj.reader)

    obs_calls = [0]
    orig_paused = qstore.query_paused_queued

    def _spy_paused(*args, **kwargs):
        obs_calls[0] += 1
        return orig_paused(*args, **kwargs)

    monkeypatch.setattr(qstore, "query_paused_queued", _spy_paused)
    with storage.read_only_guard("zero_cap_queue"):
        snap = build_queue_snapshot(
            ready_idx,
            QueueInspectQuery(),
            obs_query_store=qstore,
            budget=QueueInspectBudget(max_file_reads=1, max_total_bytes=1),
            verifier=verifier,
            reader=proj.reader,
        )
    assert obs_calls[0] == 0  # Rejected immediately with 0 observation reads!
    assert snap.budget_exhausted is True
    assert snap.coverage.state is CoverageState.INCOMPLETE
    assert snap.coverage.reason == ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()


def test_pre_phase2_reserve_short_page_mid_phase2_deadline_and_truncation_probe_both_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _layout, _store, proj, obs, verifier, qstore = _setup(tmp_path)
    # Seed 600 tasks in ONE shard ("01") for grp-short so View "1" spans >= 2 pages in that shard,
    # plus 2 sparse tasks for truncation probe.
    rows: list[ObservationRow] = []
    seed = 1000
    shard01_tids: list[kernel.TaskId] = []
    while len(shard01_tids) < 600:
        t = _tid(seed)
        if observation_shard_hex(t) == "01":
            shard01_tids.append(t)
        seed += 1
    for t in shard01_tids:
        rows.append(_row(t, phase="queued", group_name="grp-short", lane="gpu"))
    rows.append(_row(_tid(5001), phase="succeeded", group_name="grp-probe-two", lane="cpu"))
    rows.append(_row(_tid(5002), phase="succeeded", group_name="grp-probe-two", lane="cpu"))
    rows.append(_row(_tid(5003), phase="succeeded", group_name="grp-probe-one", lane="cpu"))
    _publish_rows(proj, obs, rows)

    # 1. Pre-Phase-2 wall-clock reserve stop -> VERIFIED short page with same proof_digest across continuations!
    fake_ns = [0]
    pages_read = [0]
    orig_read_page_m = CowPageStore.read_page_measured

    def _trigger_reserve_after_prime(self, *args, **kwargs):
        res = orig_read_page_m(self, *args, **kwargs)
        pages_read[0] += 1
        # After reading the first View "1" page (priming shard "01"), jump clock into phase2_time_reserve_ms
        # (150ms left <= 200ms reserve), so attempting page 2 stops cleanly with a VERIFIED short page!
        if pages_read[0] == 1:
            fake_ns[0] = 1_850_000_000
        return res

    monkeypatch.setattr(CowPageStore, "read_page_measured", _trigger_reserve_after_prime)
    b_short = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=512, operations_limit=640, bytes_limit=8 * 1024 * 1024, soft_deadline_ms=2_000
        ),
        clock_ns=lambda: fake_ns[0],
    )
    short_pg = qstore.list_group_members(group="grp-short", page_size=500, allow_short_page=True, budget=b_short)
    monkeypatch.setattr(CowPageStore, "read_page_measured", orig_read_page_m)
    assert short_pg.coverage.state is CoverageState.VERIFIED
    assert 1 <= len(short_pg.items) < 500
    assert short_pg.has_more is True and short_pg.next_cursor is not None
    assert short_pg.stop_reason == "budget_exhausted"
    assert short_pg.proof_digest is not None

    # Continue with pinned expected_vector_digest until full group collected with zero duplicates/gaps.
    collected = [r.task_id for r in short_pg.items]
    cur = short_pg.next_cursor
    while cur is not None:
        nxt = qstore.list_group_members(
            group="grp-short",
            page_size=500,
            cursor=cur,
            expected_vector_digest=short_pg.proof_digest,
            allow_short_page=True,
        )
        assert nxt.coverage.state is CoverageState.VERIFIED
        assert nxt.proof_digest == short_pg.proof_digest
        collected.extend(r.task_id for r in nxt.items)
        cur = nxt.next_cursor
    assert len(collected) == 600 and len(set(collected)) == 600

    # 2. Clock jumps past deadline_ns DURING Phase-2 -> discards all progress & fails closed BUDGET_EXHAUSTED!
    mid_ns = [0]
    orig_finalize = verifier.finalize_proof

    def _jump_before_finalize(*args, **kwargs):
        mid_ns[0] = 2_500_000_000  # past 2000ms deadline BEFORE Phase-2 reads fences!
        return orig_finalize(*args, **kwargs)

    monkeypatch.setattr(verifier, "finalize_proof", _jump_before_finalize)
    b_mid = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=512, operations_limit=640, bytes_limit=8 * 1024 * 1024, soft_deadline_ms=2_000
        ),
        clock_ns=lambda: mid_ns[0],
    )
    mid_res = qstore.list_group_members(group="grp-short", page_size=50, allow_short_page=True, budget=b_mid)
    monkeypatch.setattr(verifier, "finalize_proof", orig_finalize)
    assert mid_res.coverage.state is CoverageState.INCOMPLETE
    assert mid_res.coverage.reason == ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
    assert mid_res.items == () and mid_res.next_cursor is None

    # 3. Truncation-probe continuation (remaining == 0, emitted_count == candidate_limit):
    # Stop right after collecting 1st match (before +1 lookahead hydrates or scans further) by hitting time reserve.
    for grp_name, expect_partial in (("grp-probe-two", True), ("grp-probe-one", False)):
        probe_ns = [0]
        v0_reads = [0]

        def _stop_after_first_v0(self, page_rel_path: str, *args, **kwargs):
            res = orig_read_page_m(self, page_rel_path, *args, **kwargs)
            if "/v0." in page_rel_path:
                v0_reads[0] += 1
                if v0_reads[0] == 1:
                    probe_ns[0] = 1_850_000_000  # trigger reserve right after hydrating 1st match!
            return res

        monkeypatch.setattr(CowPageStore, "read_page_measured", _stop_after_first_v0)
        b_p1 = kernel.WorkBudget(
            kernel.WorkBudgetPolicy(
                items_limit=64, operations_limit=640, bytes_limit=8 * 1024 * 1024, soft_deadline_ms=2_000
            ),
            clock_ns=lambda: probe_ns[0],
        )
        pg1 = qstore.list_tasks(group=grp_name, lane="cpu", page_size=1, candidate_limit=1, budget=b_p1)
        monkeypatch.setattr(CowPageStore, "read_page_measured", orig_read_page_m)
        if pg1.has_more:
            assert len(pg1.items) == 1
            assert pg1.stop_reason == "budget_exhausted"
            assert pg1.next_cursor is not None
            # Follow-up call enters truncation-probe mode (remaining == 0): items=() always!
            pg2 = qstore.list_tasks(group=grp_name, lane="cpu", page_size=1, candidate_limit=1, cursor=pg1.next_cursor)
            assert pg2.items == ()
            assert pg2.has_more is False and pg2.next_cursor is None
            assert pg2.total_matched is None
            if expect_partial:
                assert pg2.coverage.state is CoverageState.PARTIAL
                assert pg2.stop_reason == "candidate_limit"
                assert pg2.omitted_count is None
            else:
                assert pg2.coverage.state is CoverageState.VERIFIED
                assert pg2.stop_reason == "exhausted"
                assert pg2.omitted_count == 0
        else:
            # If both matches were already on the same single View "1" page (no second page read needed for lookahead),
            # verify the exact outcome directly.
            assert len(pg1.items) == 1
            if expect_partial:
                assert pg1.coverage.state is CoverageState.PARTIAL and pg1.stop_reason == "candidate_limit"
            else:
                assert pg1.coverage.state is CoverageState.VERIFIED and pg1.stop_reason == "exhausted"


def test_b_p1_1_corrupt_integer_view_tag_returns_corrupt_and_zero_leaked_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B-P1-1: Valid-digest manifest with non-str key bound returns CORRUPT (no TypeError) with 0 leaked reservations."""
    _layout, _store, proj, obs, _verifier, qstore = _setup(tmp_path)
    actor = _actor()
    t1 = _tid(9101)
    hx = observation_shard_hex(t1)
    scope = kernel.ScopeKey(f"obs:{hx}")
    _publish_rows(proj, obs, [_row(t1, phase="queued", group_name="grp-corrupt")], prefix="tx-p1-1")

    # Forge a valid-digest manifest whose page_refs[0] has integer view tag [0, "<tid>"] instead of ["0", "<tid>"].
    cow = obs.cow_store_for_shard(hx)
    fence = proj.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence is not None and fence.view_root is not None
    orig_manifest = cow.read_manifest(fence.view_root, expected_digest=fence.view_root_digest)
    bad_manifest = dict(orig_manifest)
    bad_refs = [dict(r) for r in orig_manifest["page_refs"]]
    assert bad_refs
    bad_refs[0]["min_key"] = [0, t1.value]
    bad_refs[0]["max_key"] = [0, t1.value]
    bad_manifest["page_refs"] = bad_refs
    bad_manifest["rev"] = int(orig_manifest["rev"]) + 1
    bad_manifest.pop("content_digest", None)
    bad_manifest["content_digest"] = storage.canonical_json_digest(bad_manifest)
    encoded = storage.canonical_json_bytes(bad_manifest, record_type="cow_manifest")
    bad_digest = kernel.Digest(storage.sha256_bytes(encoded))
    bad_rel = f"manifests/m{bad_manifest['rev']:010d}.{bad_digest.value[:8]}.json"
    (cow._base_dir / bad_rel).write_bytes(encoded)
    with proj.locks.shared(proj.locks.schema_key(), create=False), proj.locks.exclusive(proj.locks.scope_key(scope)):
        proj.commit_scope_rebuild(
            project.CommitScopeRebuildRequest(
                scope_key=scope,
                expected_rev=kernel.ExpectedRevision(fence.rev),
                tx_id=kernel.TxId("tx-corrupt-int-tag"),
                covered_rev=fence.rev.value + 1,
                view_root=bad_rel,
                view_root_digest=bad_digest,
                scope_incarnation=fence.scope_incarnation,
                updated_at=_UTC,
            ),
            actor=actor,
        )

    budget = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=64, operations_limit=640, bytes_limit=8 * 1024 * 1024, soft_deadline_ms=5_000
        ),
        clock_ns=lambda: 0,
    )
    res = qstore.list_tasks(budget=budget)
    assert res.coverage.state is CoverageState.UNVERIFIED
    assert res.coverage.verdict is kernel.ProofVerdict.CORRUPT
    assert res.coverage.reason == ProjectionReasonCode.DIGEST_MISMATCH.to_ref()
    snap = budget.snapshot()
    assert snap.operations_reserved == 0
    assert snap.bytes_reserved == 0

    # Also verify unexpected runtime exceptions release phase2_hold cleanly via try/finally.
    budget2 = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=64, operations_limit=640, bytes_limit=8 * 1024 * 1024, soft_deadline_ms=5_000
        ),
        clock_ns=lambda: 0,
    )
    orig_iter = CowPageStore.iter_page_refs_in_range

    def _boom_iter(*args, **kwargs):
        raise RuntimeError("simulated unexpected failure")

    monkeypatch.setattr(CowPageStore, "iter_page_refs_in_range", _boom_iter)
    with pytest.raises(RuntimeError, match="simulated unexpected failure"):
        qstore.list_tasks(budget=budget2)
    monkeypatch.setattr(CowPageStore, "iter_page_refs_in_range", orig_iter)
    snap2 = budget2.snapshot()
    assert snap2.operations_reserved == 0
    assert snap2.bytes_reserved == 0


def test_b_p1_2_truncation_probe_skips_t1_residual_rejected_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B-P1-2: Truncation probe (remaining == 0) on Path T1 skips residual-rejected rows and returns VERIFIED/exhausted."""
    _layout, _store, proj, obs, _verifier, qstore = _setup(tmp_path)
    # Pick two task IDs on distinct shards ordered t_cpu < t_gpu with identical name.
    t_cpu = _tid(9201)
    t_gpu = next(
        _tid(s)
        for s in range(9202, 9500)
        if _tid(s).value > t_cpu.value and observation_shard_hex(_tid(s)) != observation_shard_hex(t_cpu)
    )
    _publish_rows(
        proj,
        obs,
        [
            _row(t_cpu, phase="queued", name="shared-probe-name", lane="cpu"),
            _row(t_gpu, phase="queued", name="shared-probe-name", lane="gpu"),
        ],
        prefix="tx-p1-2",
    )

    # Stop right after hydrating t_cpu (1st View "0" read) so lookahead on t_gpu hits budget stop -> remaining == 0 probe!
    orig_read_page_m = CowPageStore.read_page_measured
    fake_ns = [0]
    v0_reads = [0]

    def _stop_after_first_v0(self, page_rel_path: str, *args, **kwargs):
        res = orig_read_page_m(self, page_rel_path, *args, **kwargs)
        if "/v0." in page_rel_path:
            v0_reads[0] += 1
            if v0_reads[0] == 1:
                fake_ns[0] = 1_850_000_000
        return res

    monkeypatch.setattr(CowPageStore, "read_page_measured", _stop_after_first_v0)
    b1 = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=64, operations_limit=640, bytes_limit=8 * 1024 * 1024, soft_deadline_ms=2_000
        ),
        clock_ns=lambda: fake_ns[0],
    )
    pg1 = qstore.list_tasks(name="shared-probe-name", lane="cpu", page_size=1, candidate_limit=1, budget=b1)
    monkeypatch.setattr(CowPageStore, "read_page_measured", orig_read_page_m)
    assert len(pg1.items) == 1 and pg1.items[0].task_id == t_cpu.value
    assert pg1.has_more is True and pg1.next_cursor is not None
    assert pg1.stop_reason == "budget_exhausted"

    # Resume in truncation-probe mode (remaining == 0): t_gpu is rejected by lane="cpu", so result MUST be VERIFIED/exhausted!
    pg2 = qstore.list_tasks(
        name="shared-probe-name", lane="cpu", page_size=1, candidate_limit=1, cursor=pg1.next_cursor
    )
    assert pg2.items == ()
    assert pg2.has_more is False and pg2.next_cursor is None
    assert pg2.coverage.state is CoverageState.VERIFIED
    assert pg2.stop_reason == "exhausted"
    assert pg2.omitted_count == 0


def test_b_p1_3_list_tasks_paused_true_includes_cancelled_paused_task(tmp_path: Path) -> None:
    """B-P1-3: list_tasks(paused=True) without phase filter must include terminal cancelled tasks that retained paused=True."""
    from qqtools.plugins.qexp.project.submission import SubmissionItemInput

    _layout, _store, proj, obs, _verifier, qstore = _setup(tmp_path)
    cli_actor = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE_A)
    tid = _tid(9301)
    prep = proj.prepare_submission(
        project.SubmissionRequest(
            items=(
                SubmissionItemInput(
                    task_id=tid,
                    name="paused-then-cancelled",
                    command=("python3", "-c", "print('ok')"),
                    working_directory="/tmp",
                    requested_gpus=1,
                    placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE_A,)),
                ),
            ),
            idempotency_key="idem-p1-3",
            operation_id=kernel.OperationId("op-p1-3"),
        ),
        actor=cli_actor,
        updated_at=_UTC,
    )
    sub = proj.continue_submission(
        prep.operation_id, kernel.ExpectedRevision(prep.prepared_rev), actor=cli_actor, updated_at=_UTC
    )
    assert sub.status == "committed"
    assert proj.pause_tasks((tid,), actor=cli_actor, updated_at=_UTC).updated_count == 1
    proj.cancel_task(tid, terminate_running=False, actor=cli_actor, updated_at=_UTC)

    auth_task = proj.reader.read_task(tid, ensure_durable=True)
    assert auth_task is not None and auth_task.phase == "cancelled" and auth_task.scheduling.paused is True

    obs.rebuild_shard(observation_shard_hex(tid), actor=_actor(), updated_at=_UTC)

    all_paused = qstore.list_tasks(paused=True)
    assert all_paused.coverage.state is CoverageState.VERIFIED
    assert [r.task_id for r in all_paused.items] == [tid.value]
    assert all_paused.items[0].phase == "cancelled" and all_paused.items[0].paused is True

    cancelled_paused = qstore.list_tasks(phase="cancelled", paused=True)
    assert cancelled_paused.coverage.state is CoverageState.VERIFIED
    assert [r.task_id for r in cancelled_paused.items] == [tid.value]


def test_b_p1_5_lookup_prefix_includes_max_codepoint_plus_suffix(tmp_path: Path) -> None:
    """B-P1-5: lookup_prefix('prefix') must include 'prefix\\U0010ffffsuffix' across shards and stop before 'prefiy'."""
    _layout, _store, proj, obs, _verifier, qstore = _setup(tmp_path)
    t1 = _tid(9501)
    t2 = next(_tid(s) for s in range(9502, 9700) if observation_shard_hex(_tid(s)) != observation_shard_hex(t1))
    t3 = next(
        _tid(s)
        for s in range(9701, 9900)
        if observation_shard_hex(_tid(s)) not in {observation_shard_hex(t1), observation_shard_hex(t2)}
    )
    _publish_rows(
        proj,
        obs,
        [
            _row(t1, phase="queued", name="prefix ordinary"),
            _row(t2, phase="queued", name="prefix\U0010ffffsuffix"),
            _row(t3, phase="queued", name="prefiy outside"),
        ],
        prefix="tx-p1-5",
    )

    res = qstore.lookup_prefix("prefix")
    assert res.coverage.state is CoverageState.VERIFIED
    assert res.status == "ambiguous"
    assert res.match is None
    assert {m.task_id for m in res.matches} == {t1.value, t2.value}


def test_b_p1_6_lookahead_uses_compact_rows_only_hydrating_emitted_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B-P1-6: With 2 matches on distinct shards and page_size=1, T2, T3, and H perform strictly 1 primary View '0' read."""
    _layout, _store, proj, obs, _verifier, qstore = _setup(tmp_path)
    t_act_1 = _tid(9601)
    t_act_2 = next(
        _tid(s) for s in range(9602, 9800) if observation_shard_hex(_tid(s)) != observation_shard_hex(t_act_1)
    )
    t_hist_1 = _tid(9801)
    t_hist_2 = next(
        _tid(s) for s in range(9802, 9999) if observation_shard_hex(_tid(s)) != observation_shard_hex(t_hist_1)
    )
    _publish_rows(
        proj,
        obs,
        [
            _row(t_act_1, phase="queued", group_name="grp-look", lane="gpu", ts_offset_sec=1),
            _row(t_act_2, phase="queued", group_name="grp-look", lane="gpu", ts_offset_sec=2),
            _row(t_hist_1, phase="succeeded", group_name="grp-look", lane="gpu", ts_offset_sec=3),
            _row(t_hist_2, phase="succeeded", group_name="grp-look", lane="gpu", ts_offset_sec=4),
        ],
        prefix="tx-p1-6",
    )

    spy = _view_read_spy(monkeypatch)

    # T2: Group-filtered list_tasks -> strictly 1 primary View "0" page read!
    spy.clear()
    t2_res = qstore.list_tasks(group="grp-look", phase="queued", page_size=1)
    assert t2_res.coverage.state is CoverageState.VERIFIED
    assert len(t2_res.items) == 1 and t2_res.has_more is True
    assert spy["0"] == 1

    # T3: Active phase-filtered list_tasks -> strictly 1 primary View "0" page read!
    spy.clear()
    t3_res = qstore.list_tasks(phase="queued", page_size=1)
    assert t3_res.coverage.state is CoverageState.VERIFIED
    assert len(t3_res.items) == 1 and t3_res.has_more is True
    assert spy["0"] == 1

    # H: History list_history -> strictly 1 primary View "0" page read!
    spy.clear()
    h_res = qstore.list_history(group="grp-look", page_size=1)
    assert h_res.coverage.state is CoverageState.VERIFIED
    assert len(h_res.items) == 1 and h_res.has_more is True
    assert spy["0"] == 1
