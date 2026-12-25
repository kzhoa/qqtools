"""Regression tests for ``projections.ready.selector`` continuation cursor progress."""

from __future__ import annotations

import secrets
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections.coverage import CoverageVerifier, MonotonicDelta
from qqtools.plugins.qexp.projections.observation import ObservationIndex, ObservationRow
from qqtools.plugins.qexp.projections.ready import QueueEngine, ReadyIndex
from qqtools.plugins.qexp.projections.ready import layout as ready_layout

_UTC = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-22T12:00:00Z"
_PID = kernel.ProjectId("proj-sel-cont")
_M1 = kernel.MachineName("gpu-01")
_G1 = kernel.GroupName("grp-one")
_G2 = kernel.GroupName("grp-two")
_G3 = kernel.GroupName("grp-empty")
_RT = kernel.RuntimeId("d" * 64)


def _actor(principal: kernel.PrincipalKind = kernel.PrincipalKind.LIVE_AGENT) -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(principal)
    needs_claim = kernel.PrincipalCapabilities.CLAIM_AND_RENEW in caps
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=_M1,
        capabilities=caps,
        runtime_id=_RT if needs_claim else None,
        executor_epoch=kernel.Epoch(1) if needs_claim else None,
        registration_generation=kernel.Incarnation("reg-gen-1") if needs_claim else None,
    )


def _tid(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _dig(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _mv(visible: tuple[int, ...] = (0, 1, 2, 3)) -> kernel.MachineView:
    return kernel.MachineView(
        machine_name=_M1,
        visible_gpus=visible,
        draining_gpus=(),
        reserved_gpus=(),
        external_busy_gpus=(),
        external_vram_policy=kernel.ExternalVramPolicy.SKIP_BUSY,
        unreserved_gpu_capacity=len(visible),
        unreserved_cpu_capacity=8,
        group_gpu_usage={},
    )


def _ctx(free_capacity: int = 1) -> kernel.SelectionContext:
    return kernel.SelectionContext(_M1, kernel.Lane.GPU, kernel.AdmissionRole.PRIMARY, None, free_capacity, {})


class _Env:
    def __init__(self, tmp_path: Path) -> None:
        self.store = storage.DurableStore()
        self.root = tmp_path / "shared" / ".qexp"
        self.proj = project.ProjectStore(self.root, storage=self.store, require_class_a_for_multiwriter=False)
        self.proj.initialize_project(actor=_actor(), project_id=_PID, updated_at=_UTC)
        self.layout = self.proj.layout
        self.locks = self.proj.locks
        self.fences = project.ScopeFenceStore(self.layout, project_id=_PID, storage=self.store, locks=self.locks)
        self.tasks = TaskCellStore(self.layout, storage=self.store, locks=self.locks)
        self.groups = project.GroupCellStore(self.layout, storage=self.store, locks=self.locks)
        self.ptx = ProjectTx(
            self.layout,
            project_id=_PID,
            storage=self.store,
            locks=self.locks,
            scope_fences=self.fences,
            require_class_a_for_multiwriter=False,
        )
        self.ready = ReadyIndex(
            self.layout, project_id=_PID, storage=self.store, locks=self.locks, project_store=self.proj
        )
        self.obs_idx = ObservationIndex(
            self.layout, project_id=_PID, storage=self.store, locks=self.locks, project_store=self.proj
        )
        self.verifier = CoverageVerifier(
            self.layout, project_id=_PID, reader=self.proj.reader, storage=self.store, locks=self.locks.hierarchy
        )
        self.engine = QueueEngine(
            self.ready,
            verifier=self.verifier,
            reader=self.proj.reader,
            storage=self.store,
            locks=self.locks,
        )
        self.init_clean_scope(kernel.ScopeKey("ready:catalog"), "cat-init")
        for idx in range(project.OBSERVATION_SHARD_COUNT):
            self.init_clean_scope(kernel.ScopeKey(f"obs:{idx:02x}"), f"obs-init-{idx:02x}")

    def init_clean_scope(self, scope: kernel.ScopeKey, tx: str) -> None:
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.scope_key(scope)):
                cur = self.proj.reader.read_scope_fence(scope, ensure_durable=True)
                exp = kernel.ExpectedRevision(kernel.Revision(0) if cur is None else cur.rev)
                next_rev = 1 if cur is None else cur.rev.value + 1
                inc = cur.scope_incarnation if cur is not None else kernel.Incarnation(f"inc-{tx}")
                self.proj.commit_scope_rebuild(
                    project.CommitScopeRebuildRequest(
                        scope_key=scope,
                        expected_rev=exp,
                        tx_id=kernel.TxId(tx),
                        covered_rev=next_rev,
                        scope_incarnation=inc,
                        updated_at=_UTC,
                    ),
                    actor=_actor(),
                )

    def clean_scope(self, scope: kernel.ScopeKey, tx: str) -> None:
        cur = self.proj.reader.read_scope_fence(scope, ensure_durable=True)
        if cur is None:
            self.init_clean_scope(scope, tx)
            return
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.scope_key(scope)):
                cur = self.proj.reader.read_scope_fence(scope, ensure_durable=True)
                assert cur is not None
                self.proj.commit_scope_rebuild(
                    project.CommitScopeRebuildRequest(
                        scope_key=scope,
                        expected_rev=kernel.ExpectedRevision(cur.rev),
                        tx_id=kernel.TxId(tx),
                        covered_rev=cur.rev.value + 1,
                        scope_incarnation=cur.scope_incarnation,
                        clear_tx_ids=tuple(it.tx_id for it in cur.pending.values()),
                        view_root=cur.view_root,
                        view_root_digest=cur.view_root_digest,
                        updated_at=_UTC,
                    ),
                    actor=_actor(),
                )

    def clean_all_obs_and_catalog(self, tag: str) -> None:
        self.clean_scope(kernel.ScopeKey("ready:catalog"), f"cat-{tag}")
        for idx in range(project.OBSERVATION_SHARD_COUNT):
            sk = kernel.ScopeKey(f"obs:{idx:02x}")
            cur = self.proj.reader.read_scope_fence(sk, ensure_durable=True)
            if cur is not None and not (cur.pending_empty and cur.covered_rev == cur.rev.value):
                self.clean_scope(sk, f"obs-{idx:02x}-{tag}")

    def put_group(self, name: kernel.GroupName) -> None:
        workers = {_M1.value: project.GroupWorkerEntry("active", "primary", None, 0)}
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.group_key(name)):
                cell = self.groups.cell(name)
                cur = cell.read_latest(ensure_durable=True)
                exp_rev = 0 if isinstance(cur, storage.CellReadEmpty) else cur.snapshot.rev
                target_rev = exp_rev + 1
                payload = self.groups.prepare_group_write(
                    group_name=name,
                    tx_id=kernel.TxId(f"grp-{name.value}-{target_rev}"),
                    dispatch_state="active",
                    worker_set=workers,
                    next_seq=2,
                    updated_at=_UTC,
                    actor=_actor(kernel.PrincipalKind.CLI),
                )
                cell.cas_publish(
                    exp_rev,
                    payload,
                    tx_id=f"grp-{name.value}-{target_rev}",
                    commit_nonce=secrets.token_hex(16),
                    causal_chain_verifier=lambda hr, _t, n: cell.verify_hash_chain_membership(hr, target_rev, n),
                )
        scope = kernel.ScopeKey(f"ready:group.{name.value}")
        if self.proj.reader.read_scope_fence(scope, ensure_durable=True) is None:
            self.init_clean_scope(scope, f"init-{name.value}")

    def put_task(
        self,
        tid: kernel.TaskId,
        *,
        group: kernel.GroupName,
        rank: int,
        gpus: int = 1,
        phase: str = "queued",
        paused: bool = False,
        deps: tuple[kernel.TaskId, ...] = (),
    ) -> TaskAggregate:
        agg = TaskAggregate(
            task_id=tid,
            name=f"task-{tid.value}",
            group_name=group,
            phase=phase,  # type: ignore[arg-type]
            placement=kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP),
            spec_ref=TaskSpecRef(
                lane=kernel.Lane.GPU,
                requested_gpus=gpus,
                requested_cpus=None,
                working_directory="/tmp/work",
                spec_digest=_dig(tid.value),
                inline_spec={"cmd": ["echo", tid.value]},
            ),
            actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_M1),
            scheduling=TaskSchedulingState(
                ready_generation=1,
                queue_rank=rank,
                paused=paused,
                paused_at=_UTC_STR if paused else None,
            ),
            depends_on_task_ids=tuple(sorted(deps)),
            phase_changed_at=_UTC_STR,
            created_at=_UTC_STR,
            updated_at=_UTC_STR,
        )
        cur = self.proj.reader.read_task(tid, ensure_durable=True)
        rev = kernel.Revision(0) if cur is None or cur.rev is None else cur.rev
        tx_id = kernel.TxId(f"put-{tid.value}-{rev.value + 1}")
        res = self.tasks.publish_task_via_tx(
            self.ptx,
            tid,
            expected_rev=kernel.ExpectedRevision(rev),
            tx_id=tx_id,
            build_update=lambda _c: (agg, lambda: None, ()),
            actor=_actor(kernel.PrincipalKind.CLI),
            updated_at=_UTC_STR,
        )
        assert res.task is not None
        return res.task

    def publish_obs(self, tasks: list[TaskAggregate], tag: str) -> None:
        for t in tasks:
            sk = project.observation_shard_scope_key(t.task_id)
            tx = kernel.TxId(f"obs-pub-{t.task_id.value}-{tag}")
            touch = project.ScopeTouch(
                sk, "task", t.task_id.value, t.rev.value, "upsert", kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION
            )  # type: ignore[union-attr]
            self.proj.bump_scope_fences(project.BumpScopeFencesRequest((touch,), tx, _UTC), actor=_actor())
            row = ObservationRow(
                task_id=t.task_id.value,
                source_task_rev=t.rev.value,  # type: ignore[union-attr]
                tombstone_bit=0,
                submission_op_id=None,
                name=t.name,
                group_name=None if t.group_name is None else t.group_name.value,
                phase=t.phase,
                paused=t.scheduling.paused,
                phase_changed_at=t.phase_changed_at,
                lane=t.spec_ref.lane.value,
                requested_gpus=t.spec_ref.requested_gpus,
                requested_cpus=t.spec_ref.requested_cpus,
                queue_rank=t.scheduling.queue_rank,
                claim_machine=None,
                current_attempt_id=None,
                created_at=t.created_at,
            )
            delta = MonotonicDelta(tx, t.task_id.value, (row.source_task_rev, 0), "upsert", 0, row.to_dict())
            assert self.obs_idx.apply_task_deltas(sk, tx, (delta,), actor=_actor()) == "published"

    def rebuild_owners(self, scopes: list[kernel.ScopeKey], tag: str) -> None:
        for sk in scopes:
            self.ready.rebuild_owner(sk, actor=_actor(), updated_at=_UTC)
            self.clean_scope(sk, f"cln-{sk.value.replace(':', '-')}-{tag}")


def test_continuation_with_hydration_budget_one_visits_every_ready_task_in_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _Env(tmp_path)
    env.put_group(_G1)
    env.put_group(_G2)
    env.put_group(_G3)
    t1 = env.put_task(_tid(1), group=_G1, rank=1, gpus=1)
    t2 = env.put_task(_tid(2), group=_G2, rank=2, gpus=4)
    t3 = env.put_task(_tid(3), group=_G1, rank=3, gpus=4)
    t4 = env.put_task(_tid(4), group=_G2, rank=4, gpus=1)
    scopes = [
        kernel.ScopeKey(f"ready:group.{_G1.value}"),
        kernel.ScopeKey(f"ready:group.{_G2.value}"),
        kernel.ScopeKey(f"ready:group.{_G3.value}"),
    ]
    env.publish_obs([t1, t2, t3, t4], "c1")
    env.rebuild_owners(scopes, "c1")
    env.clean_all_obs_and_catalog("c1")

    # Mark t1 paused in task cell only so _hydrate_live_task skips it while it stays in the ready index.
    env.put_task(_tid(1), group=_G1, rank=1, gpus=1, paused=True)

    visited: list[kernel.TaskId] = []
    orig_read_task = env.proj.reader.read_task

    def _spy_read_task(task_id: kernel.TaskId, **kwargs):
        visited.append(task_id)
        return orig_read_task(task_id, **kwargs)

    monkeypatch.setattr(env.proj.reader, "read_task", _spy_read_task)

    cont = None
    cursors: list[tuple[object, ...]] = []
    final_outcome = None
    for _ in range(10):
        res = env.engine.select_next(_ctx(1), _mv(), continuation=cont, max_task_hydrations=1)
        final_outcome = res.outcome
        if not isinstance(res.outcome, kernel.BudgetExhausted):
            break
        after_key = res.outcome.next_continuation["after_key"]
        assert isinstance(after_key, tuple)
        cursors.append(after_key)
        cont = res.outcome.next_continuation

    assert isinstance(final_outcome, kernel.Selected)
    assert final_outcome.candidate.task_id == t4.task_id
    assert visited == [t1.task_id, t2.task_id, t3.task_id, t4.task_id]
    assert cursors == [
        (0, 1, t1.task_id.value),
        (0, 2, t2.task_id.value),
        (0, 3, t3.task_id.value),
    ]


def test_fixed_max_page_reads_one_progresses_single_page_multipage_and_interleaved_owners(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Single-page 3-entry bucket completes in ONE call with max_page_reads=1 (no per-entry charging).
    env_single = _Env(tmp_path / "single")
    env_single.put_group(_G1)
    env_single.put_group(_G3)
    s1 = env_single.put_task(_tid(10), group=_G1, rank=1, gpus=4)
    s2 = env_single.put_task(_tid(11), group=_G1, rank=2, gpus=4)
    s3 = env_single.put_task(_tid(12), group=_G1, rank=3, gpus=4)
    scopes_single = [
        kernel.ScopeKey(f"ready:group.{_G1.value}"),
        kernel.ScopeKey(f"ready:group.{_G3.value}"),
    ]
    env_single.publish_obs([s1, s2, s3], "s1")
    env_single.rebuild_owners(scopes_single, "s1")
    env_single.clean_all_obs_and_catalog("s1")
    single_res = env_single.engine.select_next(_ctx(1), _mv(), max_page_reads=1)
    assert isinstance(single_res.outcome, kernel.Exhausted)

    # 2. Multi-page bucket (forced 1 entry/page via READY_PAGE_MAX_ENTRIES=1) converges with FIXED max_page_reads=1.
    monkeypatch.setattr(ready_layout, "READY_PAGE_MAX_ENTRIES", 1)
    env_multi = _Env(tmp_path / "multi")
    env_multi.put_group(_G1)
    env_multi.put_group(_G3)
    m1 = env_multi.put_task(_tid(20), group=_G1, rank=1, gpus=4)
    m2 = env_multi.put_task(_tid(21), group=_G1, rank=2, gpus=4)
    m3_wide = env_multi.put_task(_tid(22), group=_G1, rank=3, gpus=4)
    scopes_multi = [
        kernel.ScopeKey(f"ready:group.{_G1.value}"),
        kernel.ScopeKey(f"ready:group.{_G3.value}"),
    ]
    env_multi.publish_obs([m1, m2, m3_wide], "m1")
    env_multi.rebuild_owners(scopes_multi, "m1")
    env_multi.clean_all_obs_and_catalog("m1")
    m_manifest = env_multi.ready.read_owner_manifest(scopes_multi[0])
    assert m_manifest is not None
    assert len(m_manifest.buckets["any.gpu.w4"].page_refs) == 3

    visited_multi: list[kernel.TaskId] = []
    orig_m_read = env_multi.proj.reader.read_task

    def _spy_multi(task_id: kernel.TaskId, **kwargs):
        visited_multi.append(task_id)
        return orig_m_read(task_id, **kwargs)

    monkeypatch.setattr(env_multi.proj.reader, "read_task", _spy_multi)

    cont = None
    cursors: list[tuple[object, ...]] = []
    final_multi = None
    for _ in range(10):
        res = env_multi.engine.select_next(_ctx(1), _mv(), continuation=cont, max_page_reads=1)
        final_multi = res.outcome
        if not isinstance(res.outcome, kernel.BudgetExhausted):
            break
        cursors.append(res.outcome.next_continuation["after_key"])
        cont = res.outcome.next_continuation
    assert isinstance(final_multi, kernel.Exhausted)
    assert visited_multi == [m1.task_id, m2.task_id, m3_wide.task_id]
    assert cursors == [
        (0, 1, m1.task_id.value),
        (0, 2, m2.task_id.value),
    ]

    # 3. Interleaved owners with multi-entry pages converge strictly with FIXED max_page_reads=1.
    monkeypatch.setattr(ready_layout, "READY_PAGE_MAX_ENTRIES", 512)
    env_inter = _Env(tmp_path / "interleaved")
    env_inter.put_group(_G1)
    env_inter.put_group(_G2)
    env_inter.put_group(_G3)
    i1 = env_inter.put_task(_tid(30), group=_G1, rank=1, gpus=4)
    i2 = env_inter.put_task(_tid(31), group=_G2, rank=2, gpus=4)
    i3 = env_inter.put_task(_tid(32), group=_G1, rank=3, gpus=4)
    i4 = env_inter.put_task(_tid(33), group=_G2, rank=4, gpus=4)
    scopes_inter = [
        kernel.ScopeKey(f"ready:group.{_G1.value}"),
        kernel.ScopeKey(f"ready:group.{_G2.value}"),
        kernel.ScopeKey(f"ready:group.{_G3.value}"),
    ]
    env_inter.publish_obs([i1, i2, i3, i4], "i1")
    env_inter.rebuild_owners(scopes_inter, "i1")
    env_inter.clean_all_obs_and_catalog("i1")

    visited_inter: list[kernel.TaskId] = []
    orig_i_read = env_inter.proj.reader.read_task

    def _spy_inter(task_id: kernel.TaskId, **kwargs):
        visited_inter.append(task_id)
        return orig_i_read(task_id, **kwargs)

    monkeypatch.setattr(env_inter.proj.reader, "read_task", _spy_inter)

    cont = None
    inter_cursors: list[tuple[object, ...]] = []
    final_inter = None
    for _ in range(10):
        res = env_inter.engine.select_next(_ctx(1), _mv(), continuation=cont, max_page_reads=1)
        final_inter = res.outcome
        if not isinstance(res.outcome, kernel.BudgetExhausted):
            break
        inter_cursors.append(res.outcome.next_continuation["after_key"])
        cont = res.outcome.next_continuation
    assert isinstance(final_inter, kernel.Exhausted)
    assert visited_inter == [i1.task_id, i2.task_id, i3.task_id, i4.task_id]
    assert inter_cursors == [
        (0, 1, i1.task_id.value),
        (0, 2, i2.task_id.value),
        (0, 3, i3.task_id.value),
    ]


def test_first_entry_dependency_budget_one_resumes_without_dropping_cursor_or_livelocking(
    tmp_path: Path,
) -> None:
    env = _Env(tmp_path)
    env.put_group(_G1)
    p1 = env.put_task(_tid(40), group=_G1, rank=0, gpus=1, phase="succeeded")
    p2 = env.put_task(_tid(41), group=_G1, rank=0, gpus=1, phase="succeeded")
    t_dep = env.put_task(_tid(42), group=_G1, rank=1, gpus=1, deps=(p1.task_id, p2.task_id))
    t_later = env.put_task(_tid(43), group=_G1, rank=2, gpus=1)
    scopes = [kernel.ScopeKey(f"ready:group.{_G1.value}")]
    env.publish_obs([p1, p2, t_dep, t_later], "d1")
    env.rebuild_owners(scopes, "d1")
    env.clean_all_obs_and_catalog("d1")

    # Repeated calls with FIXED max_task_hydrations=1 make strict progress across t_dep + p1 + p2 + verify.
    cont = None
    steps = 0
    final_outcome = None
    for steps in range(1, 10):
        res = env.engine.select_next(_ctx(1), _mv(), continuation=cont, max_task_hydrations=1)
        final_outcome = res.outcome
        if not isinstance(res.outcome, kernel.BudgetExhausted):
            break
        assert "pending_dep" in res.outcome.next_continuation
        cont = res.outcome.next_continuation

    assert steps == 3
    assert isinstance(final_outcome, kernel.Selected)
    assert final_outcome.candidate.task_id == t_dep.task_id


def test_three_nonempty_owners_interleaving_converges_fixed_page_reads_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grp_c = kernel.GroupName("grp-three")
    env = _Env(tmp_path)
    env.put_group(_G1)
    env.put_group(_G2)
    env.put_group(grp_c)
    t1 = env.put_task(_tid(50), group=_G1, rank=1, gpus=4)
    t2 = env.put_task(_tid(51), group=_G2, rank=2, gpus=4)
    t3 = env.put_task(_tid(52), group=grp_c, rank=3, gpus=4)
    t4 = env.put_task(_tid(53), group=_G1, rank=4, gpus=4)
    t5 = env.put_task(_tid(54), group=_G2, rank=5, gpus=4)
    t6 = env.put_task(_tid(55), group=grp_c, rank=6, gpus=4)
    scopes = [
        kernel.ScopeKey(f"ready:group.{_G1.value}"),
        kernel.ScopeKey(f"ready:group.{_G2.value}"),
        kernel.ScopeKey(f"ready:group.{grp_c.value}"),
    ]
    env.publish_obs([t1, t2, t3, t4, t5, t6], "o3")
    env.rebuild_owners(scopes, "o3")
    env.clean_all_obs_and_catalog("o3")

    visited: list[kernel.TaskId] = []
    orig_read_task = env.proj.reader.read_task

    def _spy(task_id: kernel.TaskId, **kwargs):
        visited.append(task_id)
        return orig_read_task(task_id, **kwargs)

    monkeypatch.setattr(env.proj.reader, "read_task", _spy)

    cont = None
    final_outcome = None
    for _ in range(20):
        res = env.engine.select_next(_ctx(1), _mv(), continuation=cont, max_page_reads=1)
        final_outcome = res.outcome
        if not isinstance(res.outcome, kernel.BudgetExhausted):
            break
        cont = res.outcome.next_continuation

    assert isinstance(final_outcome, kernel.Exhausted)
    assert visited == [t1.task_id, t2.task_id, t3.task_id, t4.task_id, t5.task_id, t6.task_id]


def test_combined_budget_one_never_skips_pending_dep_across_owners(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Cover all 3 page-position cases inside ONE shared width bucket (`any.gpu.w1`) under fixed
    # max_page_reads=1, max_task_hydrations=1:
    # (1) remaining-entry: [a1, a2, a4] on 1 page
    # (2) next-page (1 entry/page): [a1] | [a2] | [a4]
    # (3) exhausted-page: [a1, a2] on 1 page (a2 is the final entry of Owner A)
    for case_name, page_max, add_a4, expected_pages in (
        ("remaining_entry", 512, True, (3,)),
        ("next_page", 1, True, (1, 1, 1)),
        ("exhausted_page", 512, False, (2,)),
    ):
        monkeypatch.setattr(ready_layout, "READY_PAGE_MAX_ENTRIES", page_max)
        env = _Env(tmp_path / case_name)
        env.put_group(_G1)
        env.put_group(_G2)
        p_done = env.put_task(_tid(60), group=_G1, rank=0, gpus=1, phase="succeeded")
        # All three Owner-A entries request gpus=1 so they share bucket `any.gpu.w1`.
        a1 = env.put_task(_tid(61), group=_G1, rank=1, gpus=1)
        # a2 is runnable so it MUST be selected before b3; skipping a2 cannot pass!
        a2 = env.put_task(_tid(62), group=_G1, rank=2, gpus=1, deps=(p_done.task_id,))
        b3 = env.put_task(_tid(63), group=_G2, rank=3, gpus=4)
        tasks = [p_done, a1, a2, b3]
        if add_a4:
            a4 = env.put_task(_tid(64), group=_G1, rank=4, gpus=1)
            tasks.append(a4)
        scopes = [kernel.ScopeKey(f"ready:group.{_G1.value}"), kernel.ScopeKey(f"ready:group.{_G2.value}")]
        env.publish_obs(tasks, f"cb-{case_name}")
        env.rebuild_owners(scopes, f"cb-{case_name}")
        env.clean_all_obs_and_catalog(f"cb-{case_name}")

        # Verify Owner A's shared `any.gpu.w1` bucket has the exact expected page layout before scanning.
        manifest_a = env.ready.read_owner_manifest(scopes[0])
        assert manifest_a is not None
        assert list(manifest_a.buckets.keys()) == ["any.gpu.w1"]
        meta_a = manifest_a.buckets["any.gpu.w1"]
        assert tuple(ref.entry_count for ref in meta_a.page_refs) == expected_pages

        # Mark a1 paused in task cell only so _hydrate_live_task skips a1 while it stays in `any.gpu.w1`.
        env.put_task(_tid(61), group=_G1, rank=1, gpus=1, paused=True)

        visited: list[kernel.TaskId] = []
        orig_read_task = env.proj.reader.read_task

        def _spy(task_id: kernel.TaskId, *, _orig=orig_read_task, _visited=visited, **kwargs):
            _visited.append(task_id)
            return _orig(task_id, **kwargs)

        monkeypatch.setattr(env.proj.reader, "read_task", _spy)

        cont = None
        final_outcome = None
        for _ in range(20):
            res = env.engine.select_next(_ctx(1), _mv(), continuation=cont, max_page_reads=1, max_task_hydrations=1)
            final_outcome = res.outcome
            if not isinstance(res.outcome, kernel.BudgetExhausted):
                break
            cont = res.outcome.next_continuation

        assert isinstance(final_outcome, kernel.Selected), f"{case_name}: got {final_outcome!r}"
        assert final_outcome.candidate.task_id == a2.task_id
        assert p_done.task_id in visited
        assert b3.task_id not in visited


def test_resumed_pending_dep_detects_task_prereq_obs_rev_and_incarnation_mutations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    # (a) Task revision & prereq list mutation between pending_dep steps switches to fresh evaluation (WAITING).
    env_a = _Env(tmp_path / "mut_task")
    env_a.put_group(_G1)
    p_ok = env_a.put_task(_tid(70), group=_G1, rank=0, gpus=1, phase="succeeded")
    p_ok2 = env_a.put_task(_tid(79), group=_G1, rank=0, gpus=1, phase="succeeded")
    p_run = env_a.put_task(_tid(71), group=_G1, rank=0, gpus=1, phase="running")
    t_dep = env_a.put_task(_tid(72), group=_G1, rank=1, gpus=1, deps=(p_ok.task_id, p_ok2.task_id))
    scopes_a = [kernel.ScopeKey(f"ready:group.{_G1.value}")]
    env_a.publish_obs([p_ok, p_ok2, p_run, t_dep], "mt1")
    env_a.rebuild_owners(scopes_a, "mt1")
    env_a.clean_all_obs_and_catalog("mt1")

    step1 = env_a.engine.select_next(_ctx(1), _mv(), max_task_hydrations=1)
    assert isinstance(step1.outcome, kernel.BudgetExhausted)
    step2 = env_a.engine.select_next(
        _ctx(1), _mv(), continuation=step1.outcome.next_continuation, max_task_hydrations=1
    )
    assert isinstance(step2.outcome, kernel.BudgetExhausted)
    # Mutate task revision and prereqs to add p_run (running) before final verification step.
    env_a.put_task(_tid(72), group=_G1, rank=1, gpus=1, deps=(p_ok.task_id, p_run.task_id))
    cont_a = step2.outcome.next_continuation
    res_a = None
    for _ in range(10):
        res_a = env_a.engine.select_next(_ctx(1), _mv(), continuation=cont_a, max_task_hydrations=1)
        if not isinstance(res_a.outcome, kernel.BudgetExhausted):
            break
        cont_a = res_a.outcome.next_continuation
    assert res_a is not None and isinstance(res_a.outcome, kernel.Exhausted)
    assert res_a.skipped_dependencies_waiting == (t_dep.task_id,)

    # (b) Observation revision change invalidates cached succeeded evidence.
    env_b = _Env(tmp_path / "mut_obs_rev")
    env_b.put_group(_G1)
    pb = env_b.put_task(_tid(73), group=_G1, rank=0, gpus=1, phase="succeeded")
    pb2 = env_b.put_task(_tid(89), group=_G1, rank=0, gpus=1, phase="succeeded")
    tb = env_b.put_task(_tid(74), group=_G1, rank=1, gpus=1, deps=(pb.task_id, pb2.task_id))
    scopes_b = [kernel.ScopeKey(f"ready:group.{_G1.value}")]
    env_b.publish_obs([pb, pb2, tb], "mb1")
    env_b.rebuild_owners(scopes_b, "mb1")
    env_b.clean_all_obs_and_catalog("mb1")

    b1 = env_b.engine.select_next(_ctx(1), _mv(), max_task_hydrations=1)
    assert isinstance(b1.outcome, kernel.BudgetExhausted)
    b2 = env_b.engine.select_next(_ctx(1), _mv(), continuation=b1.outcome.next_continuation, max_task_hydrations=1)
    assert isinstance(b2.outcome, kernel.BudgetExhausted)
    pb_run = env_b.put_task(_tid(73), group=_G1, rank=0, gpus=1, phase="running")
    env_b.publish_obs([pb_run], "mb2")
    env_b.clean_all_obs_and_catalog("mb2")
    b3 = env_b.engine.select_next(_ctx(1), _mv(), continuation=b2.outcome.next_continuation, max_task_hydrations=1)
    assert isinstance(b3.outcome, kernel.BudgetExhausted)
    b4 = env_b.engine.select_next(_ctx(1), _mv(), continuation=b3.outcome.next_continuation, max_task_hydrations=1)
    assert isinstance(b4.outcome, kernel.Exhausted)
    assert b4.skipped_dependencies_waiting == (tb.task_id,)

    # (c) Observation scope incarnation replacement (same numeric rev!) invalidates cached evidence.
    env_c = _Env(tmp_path / "mut_obs_inc")
    env_c.put_group(_G1)
    pc = env_c.put_task(_tid(75), group=_G1, rank=0, gpus=1, phase="succeeded")
    pc2 = env_c.put_task(_tid(99), group=_G1, rank=0, gpus=1, phase="succeeded")
    tc = env_c.put_task(_tid(76), group=_G1, rank=1, gpus=1, deps=(pc.task_id, pc2.task_id))
    scopes_c = [kernel.ScopeKey(f"ready:group.{_G1.value}")]
    env_c.publish_obs([pc, pc2, tc], "mc1")
    env_c.rebuild_owners(scopes_c, "mc1")
    env_c.clean_all_obs_and_catalog("mc1")

    c1 = env_c.engine.select_next(_ctx(1), _mv(), max_task_hydrations=1)
    assert isinstance(c1.outcome, kernel.BudgetExhausted)
    c2 = env_c.engine.select_next(_ctx(1), _mv(), continuation=c1.outcome.next_continuation, max_task_hydrations=1)
    assert isinstance(c2.outcome, kernel.BudgetExhausted)
    # Replace incarnation while keeping numeric rev identical, and flip prereq to running on disk.
    env_c.put_task(_tid(75), group=_G1, rank=0, gpus=1, phase="running")
    orig_capture = env_c.verifier.capture_vector

    def _inc_replaced(domain: str, scope_keys, *, include_catalog: bool = True):
        status, vector, dirty = orig_capture(domain, scope_keys, include_catalog=include_catalog)
        if domain == "observation" and vector is not None:
            new_entries = tuple(replace(entry, incarnation="replaced-inc-99") for entry in vector.entries)
            vector = replace(vector, entries=new_entries)
        return status, vector, dirty

    monkeypatch.setattr(env_c.verifier, "capture_vector", _inc_replaced)
    orig_finalize_c = env_c.verifier.finalize_proof

    def _finalize_with_replaced_inc(vector_before, *, extra_prereq_scope_keys=()):
        from qqtools.plugins.qexp.projections.coverage import compute_coverage_proof_digest

        res = orig_finalize_c(vector_before, extra_prereq_scope_keys=extra_prereq_scope_keys)
        if res.proof is not None and res.proof.extra_prereq_scopes:
            new_extra = tuple(replace(entry, incarnation="replaced-inc-99") for entry in res.proof.extra_prereq_scopes)
            new_digest = compute_coverage_proof_digest(res.proof.project_id, res.proof.vector, new_extra)
            new_proof = replace(res.proof, extra_prereq_scopes=new_extra, proof_digest=new_digest)
            return replace(res, proof=new_proof)
        return res

    monkeypatch.setattr(env_c.verifier, "finalize_proof", _finalize_with_replaced_inc)
    c3 = env_c.engine.select_next(_ctx(1), _mv(), continuation=c2.outcome.next_continuation, max_task_hydrations=1)
    assert isinstance(c3.outcome, kernel.BudgetExhausted)
    assert c3.outcome.next_continuation["pending_dep"]["gate_state"] == "waiting"
    assert c3.outcome.next_continuation["pending_dep"]["next_index"] == 1
    c4 = env_c.engine.select_next(_ctx(1), _mv(), continuation=c3.outcome.next_continuation, max_task_hydrations=1)
    assert isinstance(c4.outcome, kernel.Exhausted)
    assert c4.skipped_dependencies_waiting == (tc.task_id,)

    # (d) Concurrent observation scope change during finalization of a resumed READY task returns Unresolved.
    env_d = _Env(tmp_path / "mut_finalize_obs")
    env_d.put_group(_G1)
    pd = env_d.put_task(_tid(77), group=_G1, rank=0, gpus=1, phase="succeeded")
    pd2 = env_d.put_task(_tid(109), group=_G1, rank=0, gpus=1, phase="succeeded")
    td = env_d.put_task(_tid(78), group=_G1, rank=1, gpus=1, deps=(pd.task_id, pd2.task_id))
    scopes_d = [kernel.ScopeKey(f"ready:group.{_G1.value}")]
    env_d.publish_obs([pd, pd2, td], "md1")
    env_d.rebuild_owners(scopes_d, "md1")
    env_d.clean_all_obs_and_catalog("md1")

    d1 = env_d.engine.select_next(_ctx(1), _mv(), max_task_hydrations=1)
    d2 = env_d.engine.select_next(_ctx(1), _mv(), continuation=d1.outcome.next_continuation, max_task_hydrations=1)
    assert isinstance(d2.outcome, kernel.BudgetExhausted)
    orig_d_capture = env_d.verifier.capture_vector
    obs_calls = 0

    def _race_obs_finalize(domain: str, scope_keys, *, include_catalog: bool = True):
        nonlocal obs_calls
        status, vector, dirty = orig_d_capture(domain, scope_keys, include_catalog=include_catalog)
        if domain == "observation" and vector is not None:
            obs_calls += 1
            if obs_calls >= 3:
                new_entries = tuple(replace(entry, incarnation="raced-finalize-inc") for entry in vector.entries)
                vector = replace(vector, entries=new_entries)
        return status, vector, dirty

    monkeypatch.setattr(env_d.verifier, "capture_vector", _race_obs_finalize)
    d3 = env_d.engine.select_next(_ctx(1), _mv(), continuation=d2.outcome.next_continuation, max_task_hydrations=1)
    assert isinstance(d3.outcome, kernel.Unresolved)
    assert d3.coverage_proof is None


def test_active_gather_slot_does_not_starve_ready_scan_under_hydration_budget_one(tmp_path: Path) -> None:
    env = _Env(tmp_path)
    env.put_group(_G1)
    g_id = kernel.GatherId("gth-cont-1")
    t_target = TaskAggregate(
        task_id=_tid(80),
        name="gather-target",
        group_name=_G1,
        phase="queued",
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP),
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=4,
            requested_cpus=None,
            working_directory="/tmp/work",
            spec_digest=_dig("gth-80"),
            inline_spec={"cmd": ["echo", "g"]},
        ),
        actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_M1),
        scheduling=TaskSchedulingState(
            ready_generation=1,
            queue_rank=0,
            gather=kernel.GatherBinding(g_id, _M1, kernel.Generation(1)),
        ),
        phase_changed_at=_UTC_STR,
        created_at=_UTC_STR,
        updated_at=_UTC_STR,
    )
    res_t = env.tasks.publish_task_via_tx(
        env.ptx,
        t_target.task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId("put-gth-80"),
        build_update=lambda _c: (t_target, lambda: None, ()),
        actor=_actor(kernel.PrincipalKind.CLI),
        updated_at=_UTC_STR,
    )
    assert res_t.task is not None
    t1 = env.put_task(_tid(81), group=_G1, rank=1, gpus=4)
    t2 = env.put_task(_tid(82), group=_G1, rank=2, gpus=1)
    scopes = [kernel.ScopeKey(f"ready:group.{_G1.value}")]
    env.publish_obs([res_t.task, t1, t2], "ag1")
    env.rebuild_owners(scopes, "ag1")
    env.clean_all_obs_and_catalog("ag1")

    with env.locks.shared(env.locks.schema_key()):
        with env.locks.exclusive(env.locks.gather_key(_M1)):
            cell = storage.VersionedCasCell(
                env.layout.gather_dir(_M1),
                storage.StagingArea(env.layout.tmp_dir, "test", "gather"),
                max_bytes=project.GATHER_SLOT_MAX_BYTES,
                lock_key=env.locks.gather_key(_M1),
            )
            snap = project.GatherSlotSnapshot(
                machine_name=_M1,
                phase="ACTIVE",
                generation=1,
                op_id=kernel.OperationId("gthop-cont-1"),
                gather_id=g_id,
                active_target=project.GatherTargetRef(t_target.task_id, _G1, g_id, kernel.Generation(1)),
                requested_gpus=4,
                updated_at=_UTC_STR,
            )
            cell.cas_publish(
                0,
                snap.to_payload(),
                tx_id="gth-cont-1",
                commit_nonce=secrets.token_hex(16),
                causal_chain_verifier=lambda hr, _t, n: cell.verify_hash_chain_membership(hr, 1, n),
            )
    env.clean_scope(kernel.ScopeKey(f"ready:gather.{_M1.value}"), "gth-cont-cln")

    # Under ACTIVE gather slot + fixed max_task_hydrations=1, ready scan still advances through every queued entry.
    cont = None
    cursors: list[tuple[object, ...]] = []
    final_outcome = None
    for _ in range(10):
        res = env.engine.select_next(_ctx(4), _mv(visible=(0, 1, 2, 3)), continuation=cont, max_task_hydrations=1)
        final_outcome = res.outcome
        if not isinstance(res.outcome, kernel.BudgetExhausted):
            break
        cursors.append(res.outcome.next_continuation["after_key"])
        cont = res.outcome.next_continuation

    assert isinstance(final_outcome, kernel.Exhausted) or (
        isinstance(final_outcome, kernel.Selected) and final_outcome.candidate.task_id == t_target.task_id
    )
    if isinstance(final_outcome, kernel.Selected):
        assert final_outcome.candidate.task_id == t_target.task_id
    else:
        assert cursors == [
            (0, 0, t_target.task_id.value),
            (0, 1, t1.task_id.value),
        ]


def test_active_gather_with_two_prereqs_resumes_to_selected_under_budget_one(tmp_path: Path) -> None:
    env = _Env(tmp_path)
    env.put_group(_G1)
    gp1 = env.put_task(_tid(85), group=_G1, rank=0, gpus=1, phase="succeeded")
    gp2 = env.put_task(_tid(86), group=_G1, rank=0, gpus=1, phase="succeeded")
    g_id = kernel.GatherId("gth-2p-1")
    t_target = TaskAggregate(
        task_id=_tid(87),
        name="gather-target-2p",
        group_name=_G1,
        phase="queued",
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP),
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=4,
            requested_cpus=None,
            working_directory="/tmp/work",
            spec_digest=_dig("gth-87"),
            inline_spec={"cmd": ["echo", "g2"]},
        ),
        actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_M1),
        scheduling=TaskSchedulingState(
            ready_generation=1,
            queue_rank=0,
            gather=kernel.GatherBinding(g_id, _M1, kernel.Generation(1)),
        ),
        depends_on_task_ids=tuple(sorted((gp1.task_id, gp2.task_id))),
        phase_changed_at=_UTC_STR,
        created_at=_UTC_STR,
        updated_at=_UTC_STR,
    )
    res_t = env.tasks.publish_task_via_tx(
        env.ptx,
        t_target.task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId("put-gth-87"),
        build_update=lambda _c: (t_target, lambda: None, ()),
        actor=_actor(kernel.PrincipalKind.CLI),
        updated_at=_UTC_STR,
    )
    assert res_t.task is not None
    scopes = [kernel.ScopeKey(f"ready:group.{_G1.value}")]
    env.publish_obs([gp1, gp2, res_t.task], "ag2p")
    env.rebuild_owners(scopes, "ag2p")
    env.clean_all_obs_and_catalog("ag2p")

    with env.locks.shared(env.locks.schema_key()):
        with env.locks.exclusive(env.locks.gather_key(_M1)):
            cell = storage.VersionedCasCell(
                env.layout.gather_dir(_M1),
                storage.StagingArea(env.layout.tmp_dir, "test", "gather"),
                max_bytes=project.GATHER_SLOT_MAX_BYTES,
                lock_key=env.locks.gather_key(_M1),
            )
            snap = project.GatherSlotSnapshot(
                machine_name=_M1,
                phase="ACTIVE",
                generation=1,
                op_id=kernel.OperationId("gthop-2p-1"),
                gather_id=g_id,
                active_target=project.GatherTargetRef(t_target.task_id, _G1, g_id, kernel.Generation(1)),
                requested_gpus=4,
                updated_at=_UTC_STR,
            )
            cell.cas_publish(
                0,
                snap.to_payload(),
                tx_id="gth-2p-1",
                commit_nonce=secrets.token_hex(16),
                causal_chain_verifier=lambda hr, _t, n: cell.verify_hash_chain_membership(hr, 1, n),
            )
    env.clean_scope(kernel.ScopeKey(f"ready:gather.{_M1.value}"), "gth-2p-cln")

    cont = None
    saw_gather_pending = False
    final_res = None
    for _ in range(10):
        final_res = env.engine.select_next(_ctx(4), _mv(visible=(0, 1, 2, 3)), continuation=cont, max_task_hydrations=1)
        if not isinstance(final_res.outcome, kernel.BudgetExhausted):
            break
        if "gather_pending_dep" in final_res.outcome.next_continuation:
            saw_gather_pending = True
        cont = final_res.outcome.next_continuation

    assert saw_gather_pending is True
    assert final_res is not None and isinstance(final_res.outcome, kernel.Selected)
    assert final_res.outcome.candidate.task_id == t_target.task_id


def test_carried_waiting_pins_detect_stale_prereq_and_preserve_waiting_on_exhausted(tmp_path: Path) -> None:
    env = _Env(tmp_path)
    env.put_group(_G1)
    p_run = env.put_task(_tid(90), group=_G1, rank=0, gpus=1, phase="running")
    t_wait = env.put_task(_tid(91), group=_G1, rank=1, gpus=1, deps=(p_run.task_id,))
    t_skip = env.put_task(_tid(92), group=_G1, rank=2, gpus=4)
    p_obs = project.observation_shard_scope_key(p_run.task_id)
    scopes = [kernel.ScopeKey(f"ready:group.{_G1.value}")]
    env.publish_obs([p_run, t_wait, t_skip], "cw1")
    env.rebuild_owners(scopes, "cw1")
    env.clean_all_obs_and_catalog("cw1")

    # Hydration budget 2 completes t_wait (WAITING on p_run) and stops before t_skip.
    step1 = env.engine.select_next(_ctx(1), _mv(), max_task_hydrations=2)
    assert isinstance(step1.outcome, kernel.BudgetExhausted)
    assert t_wait.task_id.value in step1.outcome.next_continuation["waiting_task_ids"]
    assert p_obs.value in step1.outcome.next_continuation["pinned_prereq_versions"]

    # Case 1: prereq stays running -> resumed Exhausted preserves skipped_dependencies_waiting + pinned_prereq_scopes.
    step2_ok = env.engine.select_next(
        _ctx(1), _mv(), continuation=step1.outcome.next_continuation, max_task_hydrations=2
    )
    assert isinstance(step2_ok.outcome, kernel.Exhausted)
    assert step2_ok.skipped_dependencies_waiting == (t_wait.task_id,)
    assert step2_ok.pinned_prereq_scopes == (p_obs,)

    # Case 2: prereq succeeds between calls -> resume detects stale carried waiting pin and returns VECTOR_CHANGED.
    p_done = env.put_task(_tid(90), group=_G1, rank=0, gpus=1, phase="succeeded")
    env.publish_obs([p_done], "cw2")
    env.clean_all_obs_and_catalog("cw2")
    step2_stale = env.engine.select_next(
        _ctx(1), _mv(), continuation=step1.outcome.next_continuation, max_task_hydrations=2
    )
    assert isinstance(step2_stale.outcome, kernel.Unresolved)
    assert step2_stale.outcome.reason.code == "vector_changed"
    assert step2_stale.coverage_proof is None


def test_one_item_work_budget_advances_ordinary_and_gather_pending_dep_continuations(tmp_path: Path) -> None:
    """WorkBudget(items_limit=1) with max_task_hydrations=None must advance pending_dep on resume without stalling."""
    env = _Env(tmp_path)
    env.put_group(_G1)
    p1 = env.put_task(_tid(101), group=_G1, rank=0, gpus=1, phase="succeeded")
    p2 = env.put_task(_tid(102), group=_G1, rank=1, gpus=1, phase="succeeded")
    t_ord = env.put_task(_tid(103), group=_G1, rank=2, gpus=1, deps=(p1.task_id, p2.task_id))
    scopes = [kernel.ScopeKey(f"ready:group.{_G1.value}")]
    env.publish_obs([p1, p2, t_ord], "wb1")
    env.rebuild_owners(scopes, "wb1")
    env.clean_all_obs_and_catalog("wb1")

    def _one_item_budget() -> kernel.WorkBudget:
        import time

        return kernel.WorkBudget(
            kernel.WorkBudgetPolicy(
                items_limit=1,
                operations_limit=32,
                bytes_limit=1024 * 1024,
                soft_deadline_ms=10_000,
                initial_batch_size=1,
            ),
            clock_ns=time.monotonic_ns,
        )

    # Ordinary target with 2 prerequisites under 1-item WorkBudget (max_task_hydrations=None).
    cont = None
    saw_pending_dep = False
    final_ord = None
    for _ in range(8):
        final_ord = env.engine.select_next(_ctx(1), _mv(), continuation=cont, budget=_one_item_budget())
        if not isinstance(final_ord.outcome, kernel.BudgetExhausted):
            break
        if "pending_dep" in final_ord.outcome.next_continuation:
            saw_pending_dep = True
        cont = final_ord.outcome.next_continuation
    assert saw_pending_dep is True
    assert final_ord is not None and isinstance(final_ord.outcome, kernel.Selected)
    assert final_ord.outcome.candidate.task_id == t_ord.task_id

    # Gather target with 2 prerequisites under 1-item WorkBudget (max_task_hydrations=None).
    g_id = kernel.GatherId("gth-wb1-1")
    t_gather = TaskAggregate(
        task_id=_tid(104),
        name="gather-target-wb1",
        group_name=_G1,
        phase="queued",
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP),
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=4,
            requested_cpus=None,
            working_directory="/tmp/work",
            spec_digest=_dig("gth-wb1"),
            inline_spec={"cmd": ["echo", "gwb1"]},
        ),
        actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_M1),
        scheduling=TaskSchedulingState(
            ready_generation=1,
            queue_rank=0,
            gather=kernel.GatherBinding(g_id, _M1, kernel.Generation(1)),
        ),
        depends_on_task_ids=tuple(sorted((p1.task_id, p2.task_id))),
        phase_changed_at=_UTC_STR,
        created_at=_UTC_STR,
        updated_at=_UTC_STR,
    )
    res_g = env.tasks.publish_task_via_tx(
        env.ptx,
        t_gather.task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId("put-gth-wb1"),
        build_update=lambda _c: (t_gather, lambda: None, ()),
        actor=_actor(kernel.PrincipalKind.CLI),
        updated_at=_UTC_STR,
    )
    assert res_g.task is not None
    env.publish_obs([res_g.task], "wb1g")
    env.rebuild_owners(scopes, "wb1g")
    env.clean_all_obs_and_catalog("wb1g")
    with env.locks.shared(env.locks.schema_key()):
        with env.locks.exclusive(env.locks.gather_key(_M1)):
            cell = storage.VersionedCasCell(
                env.layout.gather_dir(_M1),
                storage.StagingArea(env.layout.tmp_dir, "test", "gather"),
                max_bytes=project.GATHER_SLOT_MAX_BYTES,
                lock_key=env.locks.gather_key(_M1),
            )
            snap = project.GatherSlotSnapshot(
                machine_name=_M1,
                phase="ACTIVE",
                generation=1,
                op_id=kernel.OperationId("gthop-wb1-1"),
                gather_id=g_id,
                active_target=project.GatherTargetRef(t_gather.task_id, _G1, g_id, kernel.Generation(1)),
                requested_gpus=4,
                updated_at=_UTC_STR,
            )
            cell.cas_publish(
                0,
                snap.to_payload(),
                tx_id="wb1-gcell",
                commit_nonce=secrets.token_hex(16),
                causal_chain_verifier=lambda hr, _t, n: cell.verify_hash_chain_membership(hr, 1, n),
            )
    env.clean_scope(kernel.ScopeKey(f"ready:gather.{_M1.value}"), "wb1-gcln")

    cont_g = None
    saw_gather_pending = False
    final_g = None
    for _ in range(8):
        final_g = env.engine.select_next(
            _ctx(4), _mv(visible=(0, 1, 2, 3)), continuation=cont_g, budget=_one_item_budget()
        )
        if not isinstance(final_g.outcome, kernel.BudgetExhausted):
            break
        if "gather_pending_dep" in final_g.outcome.next_continuation:
            saw_gather_pending = True
        cont_g = final_g.outcome.next_continuation
    assert saw_gather_pending is True
    assert final_g is not None and isinstance(final_g.outcome, kernel.Selected)
    assert final_g.outcome.candidate.task_id == t_gather.task_id


def test_work_budget_exhaustion_preserves_pending_dep_and_reports_budget_reason(tmp_path: Path) -> None:
    """Zero-progress manifest exhaustion reports budget_exhausted; ops exhaustion preserves pending_dep cursors."""
    import time

    env = _Env(tmp_path)
    env.put_group(_G1)
    p1 = env.put_task(_tid(111), group=_G1, rank=0, gpus=1, phase="succeeded")
    p2 = env.put_task(_tid(112), group=_G1, rank=1, gpus=1, phase="succeeded")
    t_ord = env.put_task(_tid(113), group=_G1, rank=2, gpus=1, deps=(p1.task_id, p2.task_id))
    scopes = [kernel.ScopeKey(f"ready:group.{_G1.value}")]
    env.publish_obs([p1, p2, t_ord], "wb2")
    env.rebuild_owners(scopes, "wb2")
    env.clean_all_obs_and_catalog("wb2")

    # 1. Zero-progress manifest budget exhaustion (already expired deadline, ops=1 consumed before manifest).
    expired_budget = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=1, operations_limit=1, bytes_limit=1024 * 1024, soft_deadline_ms=1, initial_batch_size=1
        ),
        clock_ns=lambda: 10_000_000_000,
    )
    res_zero_prog = expired_budget.reserve(max_operations=1)
    assert res_zero_prog is not None
    res_zero_prog.commit(actual_operations=1)
    unres = env.engine.select_next(_ctx(1), _mv(), budget=expired_budget)
    assert isinstance(unres.outcome, kernel.Unresolved)
    assert unres.outcome.reason.code == "budget_exhausted"

    # 2. Obtain an ordinary pending_dep continuation (1-item slice), then resume with an ops-exhausted budget
    #    at manifest load (1 op) and at task revalidation (2 ops): pending_dep cursor MUST be preserved both times.
    s1 = env.engine.select_next(
        _ctx(1),
        _mv(),
        budget=kernel.WorkBudget(
            kernel.WorkBudgetPolicy(
                items_limit=1,
                operations_limit=32,
                bytes_limit=1024 * 1024,
                soft_deadline_ms=10_000,
                initial_batch_size=1,
            ),
            clock_ns=time.monotonic_ns,
        ),
    )
    assert isinstance(s1.outcome, kernel.BudgetExhausted)
    assert "pending_dep" in s1.outcome.next_continuation
    saved_pd = s1.outcome.next_continuation["pending_dep"]

    # Ops=1: hits budget at _load_owners or page read -> preserves pending_dep.
    s2_ops1 = env.engine.select_next(
        _ctx(1),
        _mv(),
        continuation=s1.outcome.next_continuation,
        budget=kernel.WorkBudget(
            kernel.WorkBudgetPolicy(
                items_limit=4, operations_limit=1, bytes_limit=1024 * 1024, soft_deadline_ms=10_000
            ),
            clock_ns=time.monotonic_ns,
        ),
    )
    assert isinstance(s2_ops1.outcome, kernel.BudgetExhausted)
    assert s2_ops1.outcome.next_continuation.get("pending_dep") == saved_pd

    # Ops=2 (1 manifest + 1 page, 0 left for target revalidation): hits budget at resume admission -> preserves pending_dep.
    s2_ops2 = env.engine.select_next(
        _ctx(1),
        _mv(),
        continuation=s1.outcome.next_continuation,
        budget=kernel.WorkBudget(
            kernel.WorkBudgetPolicy(
                items_limit=4, operations_limit=2, bytes_limit=1024 * 1024, soft_deadline_ms=10_000
            ),
            clock_ns=time.monotonic_ns,
        ),
    )
    assert isinstance(s2_ops2.outcome, kernel.BudgetExhausted)
    assert s2_ops2.outcome.next_continuation.get("pending_dep") == saved_pd

    # 3. Active Gather admission failure on ops exhaustion preserves both gather_pending_dep and pending_dep.
    g_id = kernel.GatherId("gth-wb2-1")
    t_gather = TaskAggregate(
        task_id=_tid(114),
        name="gather-target-wb2",
        group_name=_G1,
        phase="queued",
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP),
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=4,
            requested_cpus=None,
            working_directory="/tmp/work",
            spec_digest=_dig("gth-wb2"),
            inline_spec={"cmd": ["echo", "gwb2"]},
        ),
        actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_M1),
        scheduling=TaskSchedulingState(
            ready_generation=1,
            queue_rank=0,
            gather=kernel.GatherBinding(g_id, _M1, kernel.Generation(1)),
        ),
        depends_on_task_ids=tuple(sorted((p1.task_id, p2.task_id))),
        phase_changed_at=_UTC_STR,
        created_at=_UTC_STR,
        updated_at=_UTC_STR,
    )
    res_g = env.tasks.publish_task_via_tx(
        env.ptx,
        t_gather.task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId("put-gth-wb2"),
        build_update=lambda _c: (t_gather, lambda: None, ()),
        actor=_actor(kernel.PrincipalKind.CLI),
        updated_at=_UTC_STR,
    )
    assert res_g.task is not None
    env.publish_obs([res_g.task], "wb2g")
    env.rebuild_owners(scopes, "wb2g")
    env.clean_all_obs_and_catalog("wb2g")
    with env.locks.shared(env.locks.schema_key()):
        with env.locks.exclusive(env.locks.gather_key(_M1)):
            cell = storage.VersionedCasCell(
                env.layout.gather_dir(_M1),
                storage.StagingArea(env.layout.tmp_dir, "test", "gather"),
                max_bytes=project.GATHER_SLOT_MAX_BYTES,
                lock_key=env.locks.gather_key(_M1),
            )
            snap = project.GatherSlotSnapshot(
                machine_name=_M1,
                phase="ACTIVE",
                generation=1,
                op_id=kernel.OperationId("gthop-wb2-1"),
                gather_id=g_id,
                active_target=project.GatherTargetRef(t_gather.task_id, _G1, g_id, kernel.Generation(1)),
                requested_gpus=4,
                updated_at=_UTC_STR,
            )
            cell.cas_publish(
                0,
                snap.to_payload(),
                tx_id="wb2-gcell",
                commit_nonce=secrets.token_hex(16),
                causal_chain_verifier=lambda hr, _t, n: cell.verify_hash_chain_membership(hr, 1, n),
            )
    env.clean_scope(kernel.ScopeKey(f"ready:gather.{_M1.value}"), "wb2-gcln")

    gs1 = env.engine.select_next(
        _ctx(4),
        _mv(visible=(0, 1, 2, 3)),
        budget=kernel.WorkBudget(
            kernel.WorkBudgetPolicy(
                items_limit=1,
                operations_limit=32,
                bytes_limit=1024 * 1024,
                soft_deadline_ms=10_000,
                initial_batch_size=1,
            ),
            clock_ns=time.monotonic_ns,
        ),
    )
    assert isinstance(gs1.outcome, kernel.BudgetExhausted)
    assert "gather_pending_dep" in gs1.outcome.next_continuation
    saved_gpd = gs1.outcome.next_continuation["gather_pending_dep"]

    # Pre-exhausted budget fails Gather admission immediately -> preserves gather_pending_dep!
    exhausted_for_gather = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(items_limit=4, operations_limit=1, bytes_limit=1024 * 1024, soft_deadline_ms=10_000),
        clock_ns=time.monotonic_ns,
    )
    gr = exhausted_for_gather.reserve(max_operations=1)
    assert gr is not None
    gr.commit(actual_operations=1)
    gs2 = env.engine.select_next(
        _ctx(4),
        _mv(visible=(0, 1, 2, 3)),
        continuation=gs1.outcome.next_continuation,
        budget=exhausted_for_gather,
    )
    assert isinstance(gs2.outcome, kernel.BudgetExhausted)
    assert gs2.outcome.next_continuation.get("gather_pending_dep") == saved_gpd
