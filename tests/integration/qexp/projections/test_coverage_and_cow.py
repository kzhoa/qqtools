"""Integration tests for ``qexp_v2.projections.coverage`` (G2-PR01)."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest

from qqtools.plugins.qexp.kernel import (
    Digest,
    ExpectedRevision,
    ProjectId,
    ProofVerdict,
    Revision,
    ScopeKey,
    TxId,
    ValidationError,
    VersionVector,
)
from qqtools.plugins.qexp.project import (
    BumpScopeFencesRequest,
    ClearScopeTxRequest,
    ProjectLayout,
    ProjectLockManager,
    ProjectTruthReader,
    ScopeFenceStore,
    ScopeTouch,
    initialize_shared_root,
)
from qqtools.plugins.qexp.projections.coverage import (
    COW_INLINE_PAGE_DIR_LIMIT,
    COW_MANIFEST_MAX_BYTES,
    COW_PAGE_MAX_BYTES,
    COW_PAGE_SCHEMA_VERSION,
    PROJECTIONS_REASON_NAMESPACE,
    CoverageState,
    CoverageStatus,
    CoverageVector,
    CoverageVerifier,
    CowPageRef,
    CowPageStore,
    ProjectionReasonCode,
    ProjectionUnavailableError,
    SharedProjectionLeafLockRank,
    compute_coverage_proof_digest,
    projection_leaf_lock_key,
    projection_leaf_lock_path,
    scope_lock_key,
)
from qqtools.plugins.qexp.storage import (
    AlreadyExistsError,
    DurableStore,
    LockHierarchy,
    RecordSizeError,
    canonical_json_bytes,
    canonical_json_digest,
    ensure_lock_file,
    read_only_guard,
)

_TS = "2026-12-21T16:30:00Z"


def _init_project(
    tmp_path: Path, name: str = "shared"
) -> tuple[ProjectLayout, ProjectId, DurableStore, ScopeFenceStore]:
    root = tmp_path / name
    storage = DurableStore()
    identity = initialize_shared_root(root, storage=storage, project_id="proj-cov-01")
    layout = ProjectLayout(root)
    fences = ScopeFenceStore(layout, project_id=identity.project_id, storage=storage)
    return layout, identity.project_id, storage, fences


def _bump_and_clean(
    layout: ProjectLayout,
    fences: ScopeFenceStore,
    scope_key: ScopeKey,
    tx_name: str,
    *,
    entity_kind: str = "task",
    covered_rev: int | None = None,
    view_root: str | None = None,
    view_root_digest: Digest | None = None,
    domain_meta_updates: dict[str, object] | None = None,
) -> int:
    locks = ProjectLockManager(layout)
    ensure_lock_file(layout.scope_lock_file(scope_key), mode=0o644)
    tx_id = TxId(tx_name)
    touch = ScopeTouch(
        scope_key=scope_key,
        entity_kind=entity_kind,  # type: ignore[arg-type]
        subject_id=f"subj-{tx_name}",
        min_source_rev=1,
        op_kind="upsert",
        domain_meta_updates=domain_meta_updates,
    )
    bumped = fences.bump_scope_fences(BumpScopeFencesRequest(touches=(touch,), tx_id=tx_id, updated_at=_TS))[0]
    target_rev = bumped.rev.value + 1
    with locks.shared(locks.schema_key(), create=False), locks.exclusive(locks.scope_key(scope_key)):
        cleared = fences.clear_scope_tx(
            ClearScopeTxRequest(
                scope_key=scope_key,
                expected_rev=ExpectedRevision(bumped.rev),
                tx_id=TxId(f"{tx_name}-clear"),
                clear_tx_ids=(tx_id,),
                covered_rev=target_rev if covered_rev is None else covered_rev,
                view_root=view_root,
                view_root_digest=view_root_digest,
                update_view=view_root is not None,
                updated_at=_TS,
            )
        )
    return cleared.rev.value


def _make_verifier(
    layout: ProjectLayout,
    project_id: ProjectId,
    storage: DurableStore,
) -> CoverageVerifier:
    locks = LockHierarchy()
    reader = ProjectTruthReader(
        layout,
        storage=storage,
        locks=ProjectLockManager(layout, hierarchy=locks),
        project_id_resolver=lambda: project_id,
    )
    return CoverageVerifier(layout, project_id=project_id, reader=reader, storage=storage, locks=locks)


def _advance_fence_to_rev(
    layout: ProjectLayout,
    fences: ScopeFenceStore,
    scope_key: ScopeKey,
    *,
    target_rev: int,
    final_covered_rev: int,
    entity_kind: str,
) -> None:
    locks = ProjectLockManager(layout)
    ensure_lock_file(layout.scope_lock_file(scope_key), mode=0o644)
    current_rev = 0
    step = 0
    tx_ids: list[TxId] = []
    while current_rev < target_rev - 1:
        step += 1
        tx_id = TxId(f"adv-{entity_kind}-{step}")
        tx_ids.append(tx_id)
        bumped = fences.bump_scope_fences(
            BumpScopeFencesRequest(
                touches=(
                    ScopeTouch(
                        scope_key=scope_key,
                        entity_kind=entity_kind,  # type: ignore[arg-type]
                        subject_id=f"s-{step}",
                        min_source_rev=step,
                        op_kind="upsert",
                    ),
                ),
                tx_id=tx_id,
                updated_at=_TS,
            )
        )[0]
        current_rev = bumped.rev.value
        if current_rev == target_rev - 1:
            with locks.shared(locks.schema_key(), create=False), locks.exclusive(locks.scope_key(scope_key)):
                cleared = fences.clear_scope_tx(
                    ClearScopeTxRequest(
                        scope_key=scope_key,
                        expected_rev=ExpectedRevision(bumped.rev),
                        tx_id=TxId(f"adv-{entity_kind}-clear-{step}"),
                        clear_tx_ids=tuple(tx_ids),
                        covered_rev=final_covered_rev,
                        updated_at=_TS,
                    )
                )
            current_rev = cleared.rev.value


def test_projection_leaf_lock_rank_and_paths(tmp_path: Path) -> None:
    layout = ProjectLayout(tmp_path / "proj")
    assert int(SharedProjectionLeafLockRank.PROJECTION_LEAF) == 90
    assert SharedProjectionLeafLockRank.PROJECTION_LEAF.name == "PROJECTION_LEAF"

    for scope_str, expected_rel in (
        ("ready:standalone", "locks/projections/ready/standalone.lock"),
        ("ready:group.train", "locks/projections/ready/group.train.lock"),
        ("ready:machine.gpu1", "locks/projections/ready/machine.gpu1.lock"),
        ("obs:0a", "locks/projections/observation/0a.lock"),
        ("dep:0f", "locks/projections/dependency/0f.lock"),
    ):
        scope_key = ScopeKey(scope_str)
        leaf_path = projection_leaf_lock_path(layout, scope_key)
        assert leaf_path == layout.shared_root / expected_rel
        leaf_key = projection_leaf_lock_key(layout, scope_key)
        assert leaf_key.domain == "shared"
        assert leaf_key.rank == 90
        assert leaf_key.path == leaf_path
        s_key = scope_lock_key(layout, scope_key)
        assert s_key.domain == "shared"
        assert s_key.rank == 81
        assert s_key.path == layout.scope_lock_file(scope_key)

    for root_scope in ("ready:catalog", "dep:graph"):
        scope_key = ScopeKey(root_scope)
        s_key = scope_lock_key(layout, scope_key)
        assert s_key.domain == "shared"
        assert s_key.rank == 80
        assert s_key.path == layout.scope_lock_file(scope_key)
        with pytest.raises(ValidationError):
            projection_leaf_lock_path(layout, scope_key)

    with pytest.raises(ValidationError):
        projection_leaf_lock_path(layout, ScopeKey("ready:gather.gpu1"))


@pytest.mark.parametrize(
    ("domain", "catalog_scope", "entity_kind", "leaf_scope"),
    [
        ("ready", ScopeKey("ready:catalog"), "catalog", ScopeKey("ready:standalone")),
        ("dependency", ScopeKey("dep:graph"), "dependency", ScopeKey("dep:00")),
    ],
)
def test_ab03_catalog_fence_gap_refuses_verified(
    tmp_path: Path,
    domain: str,
    catalog_scope: ScopeKey,
    entity_kind: str,
    leaf_scope: ScopeKey,
) -> None:
    layout, project_id, storage, fences = _init_project(tmp_path, name=f"ab03-{domain}")
    _advance_fence_to_rev(
        layout,
        fences,
        catalog_scope,
        target_rev=20,
        final_covered_rev=19,
        entity_kind=entity_kind,
    )
    _bump_and_clean(layout, fences, leaf_scope, f"{domain}-leaf")

    verifier = _make_verifier(layout, project_id, storage)
    status, vector, dirty = verifier.capture_vector(domain, (leaf_scope,))  # type: ignore[arg-type]
    assert status is CoverageStatus.PENDING_WRITES
    assert vector is not None
    assert vector.catalog_entry is not None
    assert vector.catalog_entry.rev == 20
    assert vector.catalog_entry.covered_rev == 19
    assert vector.catalog_entry.pending_empty is True
    assert vector.is_clean() is False
    assert dirty == (catalog_scope,)
    assert catalog_scope.value in vector.to_version_vector().entries

    result = verifier.finalize_proof(vector)
    assert result.verdict is not ProofVerdict.VERIFIED
    assert result.verdict is ProofVerdict.INCOMPLETE
    assert result.envelope.state is CoverageState.INCOMPLETE
    assert result.proof is None
    assert catalog_scope in result.dirty_scope_keys
    assert result.reason is not None
    assert result.reason.namespace == PROJECTIONS_REASON_NAMESPACE

    # Missing catalog_entry must also fail is_clean() and refuse VERIFIED.
    without_catalog = CoverageVector(domain=domain, catalog_entry=None, entries=vector.entries)  # type: ignore[arg-type]
    assert without_catalog.is_clean() is False
    missing_cat_res = verifier.finalize_proof(without_catalog)
    assert missing_cat_res.verdict is ProofVerdict.INCOMPLETE
    assert missing_cat_res.proof is None
    assert catalog_scope in missing_cat_res.dirty_scope_keys


def test_two_phase_proof_concurrent_change_and_tamper_detection(tmp_path: Path) -> None:
    layout, project_id, storage, fences = _init_project(tmp_path, name="two-phase")
    catalog = ScopeKey("ready:catalog")
    leaf = ScopeKey("ready:standalone")
    prereq = ScopeKey("obs:00")

    _bump_and_clean(
        layout,
        fences,
        catalog,
        "cat-init",
        entity_kind="catalog",
        domain_meta_updates={"owner_keys_digest": "a" * 64},
    )
    _bump_and_clean(
        layout,
        fences,
        leaf,
        "leaf-init",
        view_root="manifests/m0000000002.12345678.json",
        view_root_digest=Digest("b" * 64),
    )
    _bump_and_clean(layout, fences, prereq, "obs-init")

    verifier = _make_verifier(layout, project_id, storage)
    status, v_before, dirty = verifier.capture_vector("ready", (leaf,))
    assert status is CoverageStatus.VERIFIED
    assert dirty == ()
    assert v_before is not None
    assert v_before.is_clean() is True
    assert isinstance(v_before.to_version_vector(), VersionVector)

    ok = verifier.finalize_proof(v_before, extra_prereq_scope_keys=(prereq,))
    assert ok.verdict is ProofVerdict.VERIFIED
    assert ok.status is CoverageStatus.VERIFIED
    assert ok.envelope.state is CoverageState.VERIFIED
    assert ok.proof is not None
    assert ok.proof.extra_prereq_scopes[0].scope_key == prereq
    assert ok.proof.proof_digest == compute_coverage_proof_digest(
        project_id,
        ok.proof.vector,
        ok.proof.extra_prereq_scopes,
    )
    assert Revision(ok.proof.vector.catalog_entry.rev) == Revision(2)  # type: ignore[union-attr]

    # Re-verify clean live proof -> VERIFIED.
    recheck = verifier.verify_proof(ok.proof)
    assert recheck.verdict is ProofVerdict.VERIFIED
    assert recheck.proof == ok.proof

    # Tampered proof_digest -> CORRUPT.
    tampered = dataclasses.replace(ok.proof, proof_digest=Digest("0" * 64))
    corrupt_res = verifier.verify_proof(tampered)
    assert corrupt_res.verdict is ProofVerdict.CORRUPT
    assert corrupt_res.status is CoverageStatus.UNVERIFIED
    assert corrupt_res.envelope.state is CoverageState.UNVERIFIED
    assert corrupt_res.reason == ProjectionReasonCode.DIGEST_MISMATCH.to_ref()

    # Advance leaf cleanly between Phase 1 and Phase 2 -> STALE (CONCURRENT_CHANGE).
    _bump_and_clean(
        layout,
        fences,
        leaf,
        "leaf-next",
        view_root="manifests/m0000000004.87654321.json",
        view_root_digest=Digest("c" * 64),
    )
    stale = verifier.finalize_proof(v_before)
    assert stale.verdict is ProofVerdict.STALE
    assert stale.status is CoverageStatus.CONCURRENT_CHANGE
    assert stale.envelope.state is CoverageState.UNVERIFIED
    assert stale.reason == ProjectionReasonCode.VECTOR_CHANGED.to_ref()
    assert stale.dirty_scope_keys == (leaf,)
    assert stale.proof is None

    # Live verify_proof against advanced leaf -> STALE.
    stale_verify = verifier.verify_proof(ok.proof)
    assert stale_verify.verdict is ProofVerdict.STALE
    assert stale_verify.dirty_scope_keys == (leaf,)


def test_read_only_guard_and_missing_lock_file_zero_writes(tmp_path: Path) -> None:
    layout, project_id, storage, fences = _init_project(tmp_path, name="ro-missing-lock")
    catalog = ScopeKey("ready:catalog")
    leaf = ScopeKey("ready:standalone")
    _bump_and_clean(layout, fences, catalog, "cat-ro", entity_kind="catalog")
    _bump_and_clean(layout, fences, leaf, "leaf-ro")

    verifier = _make_verifier(layout, project_id, storage)
    status, vector, dirty = verifier.capture_vector("ready", (leaf,))
    assert status is CoverageStatus.VERIFIED
    assert vector is not None
    assert dirty == ()

    # Remove the leaf lock file and verify zero creation under read_only_guard().
    missing_lock = layout.scope_lock_file(leaf)
    missing_lock.unlink()
    assert not missing_lock.exists()

    with read_only_guard("test_ro_missing_scope_lock"):
        cap_status, cap_vec, cap_dirty = verifier.capture_vector("ready", (leaf,))
        fin_res = verifier.finalize_proof(vector)

    assert not missing_lock.exists()
    assert cap_status is CoverageStatus.UNVERIFIED
    assert cap_vec is None
    assert cap_dirty == (leaf,)
    assert fin_res.verdict is ProofVerdict.UNVERIFIED
    assert fin_res.envelope.state is CoverageState.UNVERIFIED
    assert fin_res.reason == ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref()
    assert fin_res.dirty_scope_keys == (leaf,)

    # Completely uninitialized directory (no schema.lock) under read_only_guard().
    uninit_root = tmp_path / "uninit"
    uninit_root.mkdir()
    uninit_layout = ProjectLayout(uninit_root)
    uninit_verifier = _make_verifier(uninit_layout, project_id, storage)
    with read_only_guard("test_ro_uninit"):
        u_status, u_vec, u_dirty = uninit_verifier.capture_vector("observation", (ScopeKey("obs:00"),))
        u_fin = uninit_verifier.finalize_proof(vector)

    assert not uninit_layout.schema_lock_file.exists()
    assert not (uninit_layout.locks_dir).exists()
    assert u_status is CoverageStatus.UNVERIFIED
    assert u_vec is None
    assert u_dirty == (ScopeKey("obs:00"),)
    assert u_fin.verdict is ProofVerdict.UNVERIFIED
    assert u_fin.envelope.state is CoverageState.UNVERIFIED
    assert u_fin.reason == ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref()


def test_cow_page_store_limits_two_level_dir_and_corruption(tmp_path: Path) -> None:
    base_dir = tmp_path / "indexes" / "observation" / "shards" / "0a"
    project_id = ProjectId("proj-cow-01")
    scope_key = ScopeKey("obs:0a")
    store = CowPageStore(base_dir, project_id=project_id, domain="observation", scope_key=scope_key)
    inc = "inc-cow-01"

    # Write/read immutable page + overwrite rejection.
    ref0 = store.write_page(
        incarnation=inc,
        page_rev=1,
        page_index=0,
        entries=({"task_id": "000000000001", "phase": "queued"}, {"task_id": "000000000002", "phase": "running"}),
        min_key=("000000000001",),
        max_key=("000000000002",),
    )
    with read_only_guard("test_ro_cow_read"):
        page0 = store.read_page(ref0.page_path, expected_digest=ref0.content_digest)
    assert page0.schema_version == COW_PAGE_SCHEMA_VERSION
    assert page0.entry_count == 2
    assert page0.entries[0]["task_id"] == "000000000001"
    with pytest.raises(AlreadyExistsError):
        store.write_page(
            incarnation=inc,
            page_rev=1,
            page_index=0,
            entries=({"task_id": "000000000003"},),
            min_key=("000000000003",),
            max_key=("000000000003",),
        )

    # 56 KiB page limit enforcement.
    with pytest.raises(RecordSizeError):
        store.write_page(
            incarnation=inc,
            page_rev=2,
            page_index=0,
            entries=({"blob": "x" * COW_PAGE_MAX_BYTES},),
            min_key=("a",),
            max_key=("a",),
        )
    assert not (base_dir / "pages" / "p0000.r0000000002.json").exists()

    # 64 KiB manifest limit enforcement.
    with pytest.raises(RecordSizeError):
        store.write_manifest(
            incarnation=inc,
            rev=2,
            page_refs=(ref0,),
            extra_fields={"oversized": "y" * COW_MANIFEST_MAX_BYTES},
        )
    assert not (base_dir / "manifests").exists()

    # > 128 pages (140) triggers automatic 2-level directory round-trip.
    total_pages = COW_INLINE_PAGE_DIR_LIMIT + 12
    refs: list[CowPageRef] = []
    for idx in range(total_pages):
        key = f"{idx:012d}"
        refs.append(
            store.write_page(
                incarnation=inc,
                page_rev=3,
                page_index=idx,
                entries=({"task_id": key, "idx": idx},),
                min_key=(key,),
                max_key=(key,),
            )
        )
    manifest_rel, manifest_digest = store.write_manifest(
        incarnation=inc,
        rev=3,
        page_refs=refs,
        extra_fields={"phase_counts": {"queued": total_pages}},
    )
    manifest_path = base_dir / manifest_rel
    assert manifest_path.stat().st_size <= COW_MANIFEST_MAX_BYTES

    with read_only_guard("test_ro_cow_two_level"):
        loaded_manifest = store.read_manifest(manifest_rel, expected_digest=manifest_digest)
        assert loaded_manifest["page_index_mode"] == "two_level"
        assert loaded_manifest["page_refs"] == []
        assert len(loaded_manifest["page_dir_refs"]) == 2
        resolved_refs = store.iter_manifest_page_refs(loaded_manifest)
    dir0_rel = loaded_manifest["page_dir_refs"][0]["dir_path"]
    dir1_rel = loaded_manifest["page_dir_refs"][1]["dir_path"]
    assert dir0_rel.startswith("dirs/d0000.r0000000003.") and dir0_rel.endswith(".json")
    assert dir1_rel.startswith("dirs/d0001.r0000000003.") and dir1_rel.endswith(".json")
    assert (base_dir / dir0_rel).is_file()
    assert (base_dir / dir1_rel).is_file()
    assert resolved_refs == tuple(refs)

    # Identical byte-for-byte replay of write_page & write_manifest is idempotent; different bytes still fail.
    ref0_replay = store.write_page(
        incarnation=inc,
        page_rev=1,
        page_index=0,
        entries=({"task_id": "000000000001", "phase": "queued"}, {"task_id": "000000000002", "phase": "running"}),
        min_key=("000000000001",),
        max_key=("000000000002",),
    )
    assert ref0_replay == ref0
    m_rel_replay, m_dig_replay = store.write_manifest(
        incarnation=inc,
        rev=3,
        page_refs=refs,
        extra_fields={"phase_counts": {"queued": total_pages}},
    )
    assert (m_rel_replay, m_dig_replay) == (manifest_rel, manifest_digest)

    # <= 128 pages whose inline manifest exceeds 64 KiB auto-promotes to two_level.
    m_size_rel, m_size_dig = store.write_manifest(
        incarnation=inc,
        rev=5,
        page_refs=refs[:100],
        extra_fields={"padding": "p" * 45_000},
    )
    assert (base_dir / m_size_rel).stat().st_size <= COW_MANIFEST_MAX_BYTES
    m_size_loaded = store.read_manifest(m_size_rel, expected_digest=m_size_dig)
    assert m_size_loaded["page_index_mode"] == "two_level"
    assert store.iter_manifest_page_refs(m_size_loaded) == tuple(refs[:100])

    # Tampered page entry -> rejected fail-closed with DIGEST_MISMATCH.
    page_file = base_dir / ref0.page_path
    tampered_text = page_file.read_text(encoding="utf-8").replace("queued", "failed")
    page_file.write_text(tampered_text, encoding="utf-8")
    with pytest.raises(ProjectionUnavailableError) as exc_info:
        store.read_page(ref0.page_path, expected_digest=ref0.content_digest)
    assert exc_info.value.reason == ProjectionReasonCode.DIGEST_MISMATCH.to_ref()

    # Tampered page with recomputed internal digest -> still rejected when expected_digest supplied.
    raw_payload = {
        "schema_version": COW_PAGE_SCHEMA_VERSION,
        "project_id": project_id.value,
        "domain": "observation",
        "scope_key": scope_key.value,
        "incarnation": inc,
        "page_rev": 1,
        "page_index": 0,
        "min_key": ["000000000001"],
        "max_key": ["000000000002"],
        "entry_count": 2,
        "entries": [{"task_id": "000000000001", "phase": "failed"}, {"task_id": "000000000002", "phase": "running"}],
    }
    forged_digest = canonical_json_digest(raw_payload)
    raw_payload["content_digest"] = forged_digest
    page_file.write_bytes(canonical_json_bytes(raw_payload))
    with pytest.raises(ProjectionUnavailableError) as exc_info2:
        store.read_page(ref0.page_path, expected_digest=ref0.content_digest)
    assert exc_info2.value.reason == ProjectionReasonCode.DIGEST_MISMATCH.to_ref()

    # Oversized manifest with >128 pages rejects before writing orphan dir nodes.
    with pytest.raises(RecordSizeError):
        store.write_manifest(
            incarnation=inc,
            rev=4,
            page_refs=refs,
            extra_fields={"oversized": "z" * COW_MANIFEST_MAX_BYTES},
        )
    assert not list((base_dir / "dirs").glob("d0000.r0000000004.*.json"))

    # Tampered dir node -> rejected fail-closed.
    dir_file = base_dir / dir0_rel
    dir_file.write_text(dir_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ProjectionUnavailableError) as exc_dir:
        store.iter_manifest_page_refs(loaded_manifest)
    assert exc_dir.value.reason == ProjectionReasonCode.DIGEST_MISMATCH.to_ref()

    # Tampered manifest -> rejected intrinsically even when expected_digest=None.
    tampered_manifest_text = manifest_path.read_text(encoding="utf-8").replace(
        f'"queued":{total_pages}', f'"queued":{total_pages + 1}'
    )
    manifest_path.write_text(tampered_manifest_text, encoding="utf-8")
    with pytest.raises(ProjectionUnavailableError) as exc_manifest:
        store.read_manifest(manifest_rel, expected_digest=None)
    assert exc_manifest.value.reason == ProjectionReasonCode.DIGEST_MISMATCH.to_ref()

    # Manifest missing content_digest -> rejected fail-closed as ProjectionUnavailableError (never KeyError).
    no_digest_manifest = dict(loaded_manifest)
    no_digest_manifest.pop("content_digest")
    no_digest_rel = "manifests/m0000000099.nodigest.json"
    (base_dir / no_digest_rel).write_bytes(canonical_json_bytes(no_digest_manifest))
    with pytest.raises(ProjectionUnavailableError) as exc_missing:
        store.read_manifest(no_digest_rel, expected_digest=None)
    assert exc_missing.value.reason == ProjectionReasonCode.DIGEST_MISMATCH.to_ref()

    # Symlinked page path -> rejected fail-closed.
    real_target = tmp_path / "external.json"
    real_target.write_bytes(canonical_json_bytes(raw_payload))
    sym_rel = "pages/sym.json"
    os.symlink(real_target, base_dir / sym_rel)
    with pytest.raises(ProjectionUnavailableError):
        store.read_page(sym_rel)


def test_cow_identical_replay_restores_parent_dir_durability(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fault-inject interruption after link before parent-dir fsync; replay must restore durability."""
    import errno

    from qqtools.plugins.qexp.storage import CellDurabilityError

    base_dir = tmp_path / "indexes" / "observation" / "shards" / "0b"
    store = CowPageStore(
        base_dir,
        project_id=ProjectId("proj-cow-02"),
        domain="observation",
        scope_key=ScopeKey("obs:0b"),
    )
    inc = "inc-cow-dur"
    entries = ({"task_id": "000000000010", "phase": "queued"},)

    # First ensure parent directory exists, then fail the parent-dir fsync right after os.link creates target.
    (base_dir / "pages").mkdir(parents=True, exist_ok=True)
    target = base_dir / "pages" / "p0000.r0000000001.json"
    real_fsync = os.fsync

    def _fail_parent_dir_fsync(fd: int) -> None:
        if target.is_file():
            raise OSError(errno.EIO, "simulated crash before parent dir fsync")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _fail_parent_dir_fsync)
    with pytest.raises(OSError, match="simulated crash before parent dir fsync"):
        store.write_page(
            incarnation=inc,
            page_rev=1,
            page_index=0,
            entries=entries,
            min_key=("000000000010",),
            max_key=("000000000010",),
        )
    assert target.is_file()

    # If parent-dir fsync fails again during replay durability repair, write_page must raise CellDurabilityError.
    import stat

    def _fail_dir_fsync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EIO, "persistent parent dir fsync failure")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _fail_dir_fsync)
    with pytest.raises(CellDurabilityError):
        store.write_page(
            incarnation=inc,
            page_rev=1,
            page_index=0,
            entries=entries,
            min_key=("000000000010",),
            max_key=("000000000010",),
        )

    # Once fsync recovers, identical replay executes ensure_file_and_parent_durable (file + parent dir fsync).
    repaired_paths: list[Path] = []
    real_ensure = store._storage.ensure_file_and_parent_durable

    def _spy_ensure(path: Path, **kwargs: object) -> os.stat_result:
        repaired_paths.append(Path(path))
        return real_ensure(path, **kwargs)  # type: ignore[arg-type]

    synced_modes: list[bool] = []

    def _spy_fsync(fd: int) -> None:
        synced_modes.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _spy_fsync)
    monkeypatch.setattr(store._storage, "ensure_file_and_parent_durable", _spy_ensure)
    ref = store.write_page(
        incarnation=inc,
        page_rev=1,
        page_index=0,
        entries=entries,
        min_key=("000000000010",),
        max_key=("000000000010",),
    )
    assert repaired_paths == [target]
    assert True in synced_modes  # parent directory fsynced during durability replay
    assert False in synced_modes  # file fsynced during durability replay
    assert store.read_page(ref.page_path, expected_digest=ref.content_digest).entry_count == 1
