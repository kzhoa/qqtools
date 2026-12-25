"""Integration tests for resumable CoW candidate rebuilds and ScopeFence evidence helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.scope_fence import ScopeEvidence, build_scope_evidence
from qqtools.plugins.qexp.projections.coverage.cow_pages import (
    COW_PAGE_MAX_BYTES,
    CowCandidateBuilder,
    CowCandidateState,
    CowPageStore,
    candidate_dir_rel,
    candidate_page_rel,
)
from qqtools.plugins.qexp.projections.coverage.publisher import MonotonicProjectionPublisher, default_leaf_base_dir
from qqtools.plugins.qexp.projections.coverage.vector import CoverageVerifier

_UTC = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-24T12:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-cow-resumable")
_MACHINE = kernel.MachineName("gpu-01")
_RUNTIME_ID = kernel.RuntimeId("a" * 64)
_SCOPE = kernel.ScopeKey("obs:03")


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


def _setup_project(
    tmp_path: Path,
    name: str = "shared",
) -> tuple[project.ProjectLayout, storage.DurableStore, project.ProjectStore, project.ScopeFenceStore]:
    root = tmp_path / name / ".qexp"
    store = storage.DurableStore()
    proj_store = project.ProjectStore(root, storage=store, require_class_a_for_multiwriter=False)
    proj_store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)
    layout = proj_store.layout
    fences = project.ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=store, locks=proj_store.locks)
    return layout, store, proj_store, fences


def _cow_store(
    layout: project.ProjectLayout,
    store: storage.DurableStore,
    scope_key: kernel.ScopeKey = _SCOPE,
) -> CowPageStore:
    return CowPageStore(
        default_leaf_base_dir(layout, scope_key),
        project_id=_PROJECT_ID,
        domain=project.scope_domain(scope_key),
        scope_key=scope_key,
        storage=store,
    )


def _clock_ns() -> int:
    return 1_000_000_000


def _bump_scope(
    proj_store: project.ProjectStore,
    scope_key: kernel.ScopeKey,
    tx_name: str,
    *,
    subject_id: str = "task-0001",
    min_source_rev: int = 1,
    op_kind: str = "upsert",
    registered_at: str = _UTC_STR,
) -> project.ScopeFenceSnapshot:
    touch = project.ScopeTouch(
        scope_key=scope_key,
        entity_kind="task",
        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
        subject_id=subject_id,
        min_source_rev=min_source_rev,
        op_kind=op_kind,
    )
    snaps = proj_store.bump_scope_fences(
        project.BumpScopeFencesRequest(touches=(touch,), tx_id=kernel.TxId(tx_name), updated_at=registered_at),
        actor=_actor(),
    )
    return snaps[0]


def _seed_clean_scope(
    layout: project.ProjectLayout,
    store: storage.DurableStore,
    proj_store: project.ProjectStore,
    scope_key: kernel.ScopeKey = _SCOPE,
    incarnation: str = "inc-base-01",
) -> project.ScopeFenceSnapshot:
    cow = _cow_store(layout, store, scope_key)
    ref = cow.write_page(
        incarnation=incarnation,
        page_rev=1,
        page_index=0,
        entries=[{"k": "a0", "v": 1}],
        min_key=("a0",),
        max_key=("a0",),
    )
    manifest_rel, manifest_digest = cow.write_manifest(incarnation=incarnation, rev=1, page_refs=(ref,))
    pub = MonotonicProjectionPublisher(proj_store, project_id=_PROJECT_ID, storage=store)
    result = pub.commit_rebuild(
        scope_key,
        incarnation,
        manifest_rel,
        manifest_digest,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        covered_rev=1,
        actor=_actor(),
        updated_at=_UTC,
    )
    return result.snapshot


def test_resumable_candidate_multi_turn_under_tight_budget_and_publish(tmp_path: Path) -> None:
    layout, store, proj_store, fences = _setup_project(tmp_path)
    base_snap = _seed_clean_scope(layout, store, proj_store, _SCOPE, incarnation="inc-v1")
    cow = _cow_store(layout, store, _SCOPE)
    builder = CowCandidateBuilder(cow)
    pub = MonotonicProjectionPublisher(proj_store, project_id=_PROJECT_ID, storage=store)

    evidence = fences.capture_scope_evidence((_SCOPE,))[0]
    assert evidence.exists is True
    assert evidence.rev == base_snap.rev.value
    assert evidence.pending_empty is True

    state = builder.begin(
        incarnation="inc-v2",
        target_rev=base_snap.rev.value + 1,
        source_evidence_digest=evidence.digest(),
        source_scope_rev=evidence.rev,
        candidate_gen="cand-obs03-v2",
    )

    # Turn 1: budget allows exactly 1 page write operation.
    budget_t1 = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=8, operations_limit=1, bytes_limit=COW_PAGE_MAX_BYTES, soft_deadline_ms=5000
        ),
        clock_ns=_clock_ns,
    )
    step1 = builder.append_page(
        state,
        entries=[{"k": "a0", "v": 1}, {"k": "b0", "v": 2}],
        min_key=("a0",),
        max_key=("b0",),
        scan_cursor="after:b0",
        budget=budget_t1,
    )
    assert step1.committed is True
    assert step1.state.pages_written == 1
    assert step1.state.entries_written == 2
    assert budget_t1.snapshot().operations_consumed == 1
    assert budget_t1.snapshot().bytes_consumed > 0

    # Same tight turn budget refuses second page without overrunning.
    step1_blocked = builder.append_page(
        step1.state,
        entries=[{"k": "c0", "v": 3}],
        min_key=("c0",),
        max_key=("c0",),
        scan_cursor="after:c0",
        budget=budget_t1,
    )
    assert step1_blocked.committed is False
    assert step1_blocked.exhausted_reason is kernel.ExhaustionReason.OPERATIONS
    assert step1_blocked.state == step1.state
    assert budget_t1.snapshot().operations_consumed == 1

    # Partial candidate must remain invisible and rejected by publisher.
    with pytest.raises(kernel.ValidationError) as exc_partial:
        pub.publish_candidate_rebuild(
            _SCOPE,
            step1.state,
            expected_evidence=evidence,
            covered_rev=evidence.rev + 1,
            actor=_actor(),
        )
    assert exc_partial.value.code == "candidate_not_finalized"
    live_snap = fences.read_scope_fence(_SCOPE)
    assert live_snap is not None
    assert live_snap.view_root == base_snap.view_root

    # Round-trip compact fixed-size continuation state as JSON cursor payload (Turn 2).
    resumed = CowCandidateState.from_dict(step1.state.to_dict())
    assert resumed == step1.state

    budget_t2 = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=8, operations_limit=1, bytes_limit=COW_PAGE_MAX_BYTES, soft_deadline_ms=5000
        ),
        clock_ns=_clock_ns,
    )
    step2 = builder.append_page(
        resumed,
        entries=[{"k": "c0", "v": 3}],
        min_key=("c0",),
        max_key=("c0",),
        scan_cursor="done",
        budget=budget_t2,
    )
    assert step2.committed is True
    assert step2.state.pages_written == 2
    assert step2.state.entries_written == 3

    # Finalize fails cleanly under insufficient budget (2 page reads + 1 dir write = 3 ops).
    budget_too_small = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=8, operations_limit=2, bytes_limit=COW_PAGE_MAX_BYTES * 4, soft_deadline_ms=5000
        ),
        clock_ns=_clock_ns,
    )
    fin_blocked = builder.finalize_manifest(step2.state, budget=budget_too_small)
    assert fin_blocked.committed is False
    assert fin_blocked.exhausted_reason is kernel.ExhaustionReason.OPERATIONS
    assert fin_blocked.state.is_finalized is False

    # Finalize succeeds with sufficient budget.
    budget_fin = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=8, operations_limit=8, bytes_limit=COW_PAGE_MAX_BYTES * 8, soft_deadline_ms=5000
        ),
        clock_ns=_clock_ns,
    )
    fin_ok = builder.finalize_manifest(step2.state, budget=budget_fin)
    assert fin_ok.committed is True
    assert fin_ok.state.is_finalized is True
    assert (
        budget_fin.snapshot().operations_consumed == 6
    )  # 2 page reads + 1 dir write + 1 idx write + 1 idx read + 1 manifest write

    # Readers still see old active manifest until CAS publish.
    assert fences.read_scope_fence(_SCOPE).view_root == base_snap.view_root  # type: ignore[union-attr]

    # Publish atomically switches ScopeFence to candidate manifest.
    rebuild_res = pub.publish_candidate_rebuild(
        _SCOPE,
        fin_ok.state,
        expected_evidence=evidence,
        covered_rev=evidence.rev + 1,
        actor=_actor(),
        updated_at=_UTC,
    )
    assert rebuild_res.scope_incarnation == kernel.Incarnation("inc-v2")
    assert rebuild_res.view_root == fin_ok.state.manifest_path
    assert rebuild_res.view_root_digest == fin_ok.state.manifest_digest

    # B1 regression: live published candidate MUST NOT be reclaimable!
    with pytest.raises(kernel.ConflictError) as exc_live:
        pub.reclaim_candidate(_SCOPE, "cand-obs03-v2", actor=_actor())
    assert exc_live.value.code == "candidate_in_use"
    assert fin_ok.state.manifest_path is not None
    live_manifest = cow.read_manifest(fin_ok.state.manifest_path, expected_digest=fin_ok.state.manifest_digest)
    assert live_manifest["candidate_meta"] == fin_ok.state.candidate_meta()
    page_refs = cow.iter_manifest_page_refs(live_manifest)
    assert len(page_refs) == 2
    for pref in page_refs:
        assert cow.read_page(pref.page_path, expected_digest=pref.content_digest).entry_count == pref.entry_count

    # CoverageVerifier sees verified clean vector matching current ScopeEvidence.
    verifier = CoverageVerifier(layout, project_id=_PROJECT_ID, storage=store, locks=proj_store.locks)
    check, vector = verifier.capture_vector_checked("observation", (_SCOPE,), include_catalog=False)
    assert check.verdict is kernel.ProofVerdict.VERIFIED
    assert vector is not None
    latest_ev = fences.capture_scope_evidence((_SCOPE,))[0]
    assert vector.entries[0].matches_evidence(latest_ev) is True


def test_resumable_finalize_384_pages_under_unchanged_24_op_budget_and_cross_gen_reclaim_guard(
    tmp_path: Path,
) -> None:
    """B2 + B1 regression: 384 pages (24 checkpoints) finalize under unchanged 24-op budget."""
    layout, store, proj_store, fences = _setup_project(tmp_path)
    base_snap = _seed_clean_scope(layout, store, proj_store, _SCOPE, incarnation="inc-base")
    cow = _cow_store(layout, store, _SCOPE)
    builder = CowCandidateBuilder(cow)
    pub = MonotonicProjectionPublisher(proj_store, project_id=_PROJECT_ID, storage=store)

    evidence = fences.capture_scope_evidence((_SCOPE,))[0]
    state = builder.begin(
        incarnation="inc-384",
        target_rev=base_snap.rev.value + 1,
        source_evidence_digest=evidence.digest(),
        source_scope_rev=evidence.rev,
        candidate_gen="cand-384",
    )
    total_pages = 384  # 24 * 16 checkpoint dir nodes
    for idx in range(total_pages):
        key = f"k{idx:04d}"
        step = builder.append_page(state, entries=[{"k": key}], min_key=(key,), max_key=(key,))
        assert step.committed is True
        state = step.state

    # Constant 24-op budget per turn (Phase A needs 19 ops/chunk; Phase B is O(1) = 2 ops!).
    turns = 0
    while not state.is_finalized:
        turns += 1
        assert turns <= 35, "finalize_manifest failed to converge for 384 pages under 24-op budget"
        turn_budget = kernel.WorkBudget(
            kernel.WorkBudgetPolicy(
                items_limit=32,
                operations_limit=24,
                bytes_limit=COW_PAGE_MAX_BYTES * 32,
                soft_deadline_ms=5000,
            ),
            clock_ns=_clock_ns,
        )
        res = builder.finalize_manifest(state, budget=turn_budget, checkpoint_refs=16)
        state = CowCandidateState.from_dict(res.state.to_dict())
        if not res.committed:
            assert state.pages_checkpointed > 0
            assert state.dirs_written > 0

    assert turns >= 2
    assert state.is_finalized is True
    assert state.manifest_path is not None

    pub.publish_candidate_rebuild(
        _SCOPE,
        state,
        expected_evidence=evidence,
        covered_rev=evidence.rev + 1,
        actor=_actor(),
        updated_at=_UTC,
    )
    manifest = cow.read_manifest(state.manifest_path, expected_digest=state.manifest_digest)
    assert manifest["page_index_mode"] == "two_level"
    assert 1 <= len(manifest["page_dir_refs"]) <= 24
    all_refs = cow.iter_manifest_page_refs(manifest)
    assert len(all_refs) == total_pages
    assert cow.read_page(all_refs[-1].page_path, expected_digest=all_refs[-1].content_digest).min_key == ("k0383",)

    # Live 2-level candidate cannot be reclaimed.
    with pytest.raises(kernel.ConflictError) as exc_live:
        pub.reclaim_candidate(_SCOPE, "cand-384", actor=_actor())
    assert exc_live.value.code == "candidate_in_use"

    # Cross-generation guard: publish a new manifest outside candidates/cand-384/ whose dir node
    # still references page 0 from cand-384 -> reclaim_candidate("cand-384") MUST STILL refuse!
    reused_ref = all_refs[0]
    next_manifest_rel, next_manifest_dig = cow.write_manifest(
        incarnation="inc-next",
        rev=base_snap.rev.value + 2,
        page_refs=(reused_ref,),
        extra_fields=None,
    )
    # Force a two-level manifest referencing the reused page via write_dir_node + write_manifest_with_dir_refs.
    next_dir_ref = cow.write_dir_node(
        incarnation="inc-next",
        dir_rev=base_snap.rev.value + 2,
        dir_index=0,
        page_refs=(reused_ref,),
        rel_path="dirs/d0000.crossgen.json",
    )
    next_manifest_rel, next_manifest_dig = cow.write_manifest_with_dir_refs(
        incarnation="inc-next",
        rev=base_snap.rev.value + 2,
        dir_refs=(next_dir_ref,),
        rel_path=f"manifests/m{base_snap.rev.value + 2:010d}.crossgen.json",
    )
    live_snap = fences.read_scope_fence(_SCOPE)
    assert live_snap is not None
    pub.commit_rebuild(
        _SCOPE,
        "inc-next",
        next_manifest_rel,
        next_manifest_dig,
        expected_rev=kernel.ExpectedRevision(live_snap.rev),
        covered_rev=live_snap.rev.value + 1,
        actor=_actor(),
        updated_at=_UTC,
    )
    with pytest.raises(kernel.ConflictError) as exc_cross:
        pub.reclaim_candidate(_SCOPE, "cand-384", actor=_actor())
    assert exc_cross.value.code == "candidate_in_use"
    assert cow.read_page(reused_ref.page_path, expected_digest=reused_ref.content_digest).min_key == ("k0000",)


def test_out_of_order_pages_and_non_deterministic_manifest_rejected(tmp_path: Path) -> None:
    layout, store, proj_store, fences = _setup_project(tmp_path)
    _seed_clean_scope(layout, store, proj_store, _SCOPE)
    cow = _cow_store(layout, store, _SCOPE)
    builder = CowCandidateBuilder(cow)
    evidence = fences.capture_scope_evidence((_SCOPE,))[0]

    state = builder.begin(
        incarnation="inc-order",
        target_rev=2,
        source_evidence_digest=evidence.digest(),
        source_scope_rev=evidence.rev,
        candidate_gen="cand-order",
    )
    s1 = builder.append_page(state, entries=[{"k": "z"}], min_key=("z",), max_key=("z",))
    assert s1.committed is True
    with pytest.raises(kernel.ValidationError) as exc_order:
        builder.append_page(s1.state, entries=[{"k": "a"}], min_key=("a",), max_key=("a",))
    assert exc_order.value.code == "cow_page_out_of_order"

    # H1: arbitrary manifest path rejected by CowCandidateState.from_dict.
    with pytest.raises(kernel.FailClosedError) as exc_path:
        CowCandidateState.from_dict(
            {
                **s1.state.to_dict(),
                "manifest_path": "manifests/arbitrary.json",
                "manifest_digest": "a" * 64,
            }
        )
    assert exc_path.value.code == "corrupt_cow_candidate_state"


def test_source_evidence_mismatch_aborts_publish_and_reclaims_candidate(tmp_path: Path) -> None:
    layout, store, proj_store, fences = _setup_project(tmp_path)
    base_snap = _seed_clean_scope(layout, store, proj_store, _SCOPE, incarnation="inc-orig")
    cow = _cow_store(layout, store, _SCOPE)
    builder = CowCandidateBuilder(cow)
    pub = MonotonicProjectionPublisher(proj_store, project_id=_PROJECT_ID, storage=store)

    evidence = fences.capture_scope_evidence((_SCOPE,))[0]
    state = builder.begin(
        incarnation="inc-cand",
        target_rev=base_snap.rev.value + 1,
        source_evidence_digest=evidence.digest(),
        source_scope_rev=evidence.rev,
        candidate_gen="cand-stale-01",
    )
    s1 = builder.append_page(state, entries=[{"k": "z", "v": 9}], min_key=("z",), max_key=("z",))
    fin = builder.finalize_manifest(s1.state)
    assert fin.committed is True
    assert cow.list_candidates() == ("cand-stale-01",)

    # Concurrent write bumps scope fence rev and adds a pending intent.
    _bump_scope(proj_store, _SCOPE, "tx-concurrent-01")

    with pytest.raises(kernel.ConflictError) as exc_changed:
        pub.publish_candidate_rebuild(
            _SCOPE,
            fin.state,
            expected_evidence=evidence,
            covered_rev=evidence.rev + 1,
            actor=_actor(),
        )
    assert exc_changed.value.code == "scope_evidence_changed"

    # Active manifest remains untouched.
    live_snap = fences.read_scope_fence(_SCOPE)
    assert live_snap is not None
    assert live_snap.view_root == base_snap.view_root

    # Lock-coordinated reclaim removes aborted candidate without touching live manifest.
    assert pub.reclaim_candidate(_SCOPE, "cand-stale-01", actor=_actor()) is True
    assert pub.reclaim_candidate(_SCOPE, "cand-stale-01", actor=_actor()) is False
    assert cow.list_candidates() == ()
    assert (
        cow.read_manifest(base_snap.view_root, expected_digest=base_snap.view_root_digest)["incarnation"]  # type: ignore[arg-type]
        == "inc-orig"
    )


def test_reclaim_candidate_refuses_symlinks(tmp_path: Path) -> None:
    """H2 regression: symlinked candidate dirs/entries cannot escape the candidate tree."""
    layout, store, proj_store, _fences = _setup_project(tmp_path)
    _seed_clean_scope(layout, store, proj_store, _SCOPE)
    cow = _cow_store(layout, store, _SCOPE)
    base = default_leaf_base_dir(layout, _SCOPE)
    outside = tmp_path / "outside-keep"
    outside.mkdir()
    sentinel = outside / "keep.txt"
    sentinel.write_text("do-not-delete")

    # 1. Symlinked generation dir is rejected and outside target is untouched.
    cand_root = base / "candidates"
    cand_root.mkdir(parents=True, exist_ok=True)
    gen_link = cand_root / "cand-sym"
    gen_link.symlink_to(outside)
    with pytest.raises(kernel.FailClosedError) as exc_gen:
        cow._reclaim_candidate_locked("cand-sym", protected_manifest_paths=())
    assert exc_gen.value.code == "invalid_candidate_dir"
    assert sentinel.exists()
    gen_link.unlink()

    # 2. Nested symlink to outside directory unlinks only the symlink, preserving outside target.
    real_gen = cand_root / "cand-nested-sym"
    real_gen.mkdir()
    (real_gen / "escape").symlink_to(outside)
    assert cow._reclaim_candidate_locked("cand-nested-sym", protected_manifest_paths=()) is True
    assert not real_gen.exists()
    assert sentinel.exists()

    # 3. Symlinked candidates root is rejected.
    cand_root.rmdir()
    cand_root.symlink_to(outside)
    with pytest.raises(kernel.FailClosedError) as exc_root:
        cow._reclaim_candidate_locked("any-gen", protected_manifest_paths=())
    assert exc_root.value.code == "invalid_candidate_dir"
    assert sentinel.exists()


def test_tampered_dir_index_rejected_on_finalize_phase_b(tmp_path: Path) -> None:
    """B2 regression: tampered dir_refs payload in dir_index fails chain recomputation in Phase B."""
    import json

    layout, store, proj_store, fences = _setup_project(tmp_path)
    _seed_clean_scope(layout, store, proj_store, _SCOPE)
    cow = _cow_store(layout, store, _SCOPE)
    builder = CowCandidateBuilder(cow)
    evidence = fences.capture_scope_evidence((_SCOPE,))[0]
    state = builder.begin(
        incarnation="inc-idx-tamper",
        target_rev=2,
        source_evidence_digest=evidence.digest(),
        source_scope_rev=evidence.rev,
        candidate_gen="cand-idx-tamper",
    )
    s1 = builder.append_page(state, entries=[{"k": "a", "v": 1}], min_key=("a",), max_key=("a",))
    # Force Phase A checkpoint with a 3-op budget (1 page read + 1 dir write + 1 idx write).
    b_a = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=8, operations_limit=3, bytes_limit=COW_PAGE_MAX_BYTES * 8, soft_deadline_ms=5000
        ),
        clock_ns=_clock_ns,
    )
    res_a = builder.finalize_manifest(s1.state, budget=b_a)
    assert res_a.committed is False
    assert res_a.state.dirs_written == 1

    # Tamper dir_refs inside dir_index.000001.json while leaving dir_refs_chain_digest unchanged.
    idx_path = default_leaf_base_dir(layout, _SCOPE) / "candidates" / "cand-idx-tamper" / "dir_index.000001.json"
    payload = json.loads(idx_path.read_text(encoding="utf-8"))
    if isinstance(payload["dir_refs"][0], list):
        payload["dir_refs"][0][3] = 999
    else:
        payload["dir_refs"][0]["entry_count"] = 999
    idx_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(kernel.FailClosedError) as exc_idx:
        builder.finalize_manifest(res_a.state)
    assert exc_idx.value.code == "cow_candidate_dir_chain_mismatch"


def test_candidate_chain_tamper_rejected_on_finalize(tmp_path: Path) -> None:
    layout, store, proj_store, fences = _setup_project(tmp_path)
    _seed_clean_scope(layout, store, proj_store, _SCOPE)
    cow = _cow_store(layout, store, _SCOPE)
    builder = CowCandidateBuilder(cow)

    evidence = fences.capture_scope_evidence((_SCOPE,))[0]
    state = builder.begin(
        incarnation="inc-tamper",
        target_rev=2,
        source_evidence_digest=evidence.digest(),
        source_scope_rev=evidence.rev,
        candidate_gen="cand-tamper",
    )
    s1 = builder.append_page(state, entries=[{"k": "a", "v": 1}], min_key=("a",), max_key=("a",))
    assert s1.committed is True

    tampered = CowCandidateState.from_dict({**s1.state.to_dict(), "page_refs_chain_digest": "f" * 64})
    with pytest.raises(kernel.FailClosedError) as exc_tamper:
        builder.finalize_manifest(tampered)
    assert exc_tamper.value.code == "cow_candidate_chain_mismatch"

    page_path = default_leaf_base_dir(layout, _SCOPE) / candidate_page_rel("cand-tamper", 0, 2)
    assert page_path.exists()
    pub = MonotonicProjectionPublisher(proj_store, project_id=_PROJECT_ID, storage=store)
    assert pub.reclaim_candidate(_SCOPE, "cand-tamper", actor=_actor()) is True
    assert not (default_leaf_base_dir(layout, _SCOPE) / candidate_dir_rel("cand-tamper")).exists()


def test_scope_evidence_detects_missing_rev_incarnation_pending_replay_and_validates_builder(tmp_path: Path) -> None:
    layout, store, proj_store, fences = _setup_project(tmp_path)
    scope = kernel.ScopeKey("ready:group.g1")

    ev_missing = fences.capture_scope_evidence((scope,))[0]
    assert ev_missing.exists is False
    assert ev_missing.rev == 0
    assert ev_missing.pending_empty is True
    assert ScopeEvidence.from_dict(ev_missing.to_dict()) == ev_missing
    assert fences.verify_scope_evidence_unchanged((ev_missing,)) == ()

    snap1 = _bump_scope(proj_store, scope, "tx-pend-1", subject_id="task-a")
    assert fences.verify_scope_evidence_unchanged((ev_missing,)) == (scope,)

    # H3 regression: build_scope_evidence rejects omitted pending intents for dirty snapshot.
    with pytest.raises(kernel.ValidationError) as exc_incomplete:
        build_scope_evidence(scope, snap1, ())
    assert exc_incomplete.value.code == "incomplete_pending_evidence"

    ev1 = fences.capture_scope_evidence((scope,))[0]
    assert ev1.exists is True
    assert ev1.rev == snap1.rev.value
    assert ev1.pending_count == 1
    assert ev1.pending_empty is False
    assert ScopeEvidence.from_dict(ev1.to_dict()) == ev1

    # Idempotent replay does NOT bump rev, yet fail_on_pending=True flags the scope.
    snap_replay = _bump_scope(proj_store, scope, "tx-pend-1", subject_id="task-a")
    assert snap_replay.rev == snap1.rev
    assert fences.verify_scope_evidence_unchanged((ev1,), fail_on_pending=False) == ()
    assert fences.verify_scope_evidence_unchanged((ev1,), fail_on_pending=True) == (scope,)

    # Caller-held lock compatibility: 10(SH)+69(EX) (N03) and 10(SH)+40(EX)+81(EX) (A-6).
    locks = proj_store.locks
    with locks.shared(locks.schema_key(), create=False):
        with locks.exclusive(locks.project_config_key()):
            assert fences.verify_scope_evidence_unchanged((ev1,)) == ()
    with locks.shared(locks.schema_key(), create=False):
        with locks.exclusive(locks.group_key(kernel.GroupName("g1"))):
            with locks.exclusive(locks.scope_key(scope)):
                assert fences.verify_scope_evidence_unchanged((ev1,), fail_on_pending=True) == (scope,)

    # Overflow pending intents (> 32) stay fixed-size in ScopeEvidence.
    for i in range(34):
        _bump_scope(proj_store, scope, f"tx-ovf-{i:02d}", subject_id=f"task-{i:02d}")
    ev_ovf = fences.capture_scope_evidence((scope,))[0]
    assert ev_ovf.pending_count == 35
    assert ev_ovf.pending_digest != ev1.pending_digest
    assert fences.verify_scope_evidence_unchanged((ev1,)) == (scope,)
    assert len(ev_ovf.to_dict()) == len(ev1.to_dict())

    # Incarnation change detected via verify_scope_evidence_unchanged.
    pub = MonotonicProjectionPublisher(proj_store, project_id=_PROJECT_ID, storage=store)
    cow = _cow_store(layout, store, scope)
    ref = cow.write_page(
        incarnation="inc-r1", page_rev=1, page_index=0, entries=[{"k": "a"}], min_key=("a",), max_key=("a",)
    )
    m_rel, m_dig = cow.write_manifest(incarnation="inc-r1", rev=1, page_refs=(ref,))
    res = pub.commit_rebuild(
        scope,
        "inc-r1",
        m_rel,
        m_dig,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(ev_ovf.rev)),
        covered_rev=ev_ovf.rev + 1,
        actor=_actor(),
        updated_at=_UTC,
    )
    ev_after = fences.capture_scope_evidence((scope,))[0]
    assert ev_after.scope_incarnation != ev_ovf.scope_incarnation
    assert fences.verify_scope_evidence_unchanged((ev_ovf,)) == (scope,)
    assert build_scope_evidence(scope, res.snapshot, fences.iter_pending_intents(res.snapshot)) == ev_after
