"""Integration tests for ``qexp_v2.project.submission_pages``."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.kernel import (
    ConflictError,
    Digest,
    Epoch,
    FailClosedError,
    GroupName,
    Incarnation,
    Lane,
    MachineName,
    OperationId,
    PlacementMode,
    PrincipalKind,
    ProjectId,
    Revision,
    RuntimeId,
    TaskId,
    TaskPlacement,
    TxId,
    ValidationError,
    VerifiedActor,
    effective_capabilities,
)
from qqtools.plugins.qexp.project.blobs import ProjectBlobStore, format_blob_ref
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.layout import IDEMPOTENCY_MAX_BYTES, SUBMISSION_MANIFEST_MAX_BYTES, ProjectLayout
from qqtools.plugins.qexp.project.locks import SHARED_LOCK_RANKS, ProjectLockManager
from qqtools.plugins.qexp.project.submission_pages import (
    MAX_SUBMISSION_DIRECT_PAGES,
    MAX_SUBMISSION_PAGE_BYTES,
    MAX_SUBMISSION_PAGE_ITEMS,
    IdempotencyBinding,
    SharedIdempotencyLockRank,
    SubmissionManifest,
    SubmissionPage,
    SubmissionPageIndex,
    SubmissionPageRef,
    SubmissionPagesStore,
    SubmissionTaskPlanItem,
    compute_idempotency_key_digest,
    compute_plan_root_digest,
    submission_page_ref_path,
)
from qqtools.plugins.qexp.project.submission_pages import __all__ as MODULE_ALL
from qqtools.plugins.qexp.project.task_cell import TASK_DEPENDS_ON_MAX_ITEMS, TASK_SPEC_INLINE_MAX_BYTES, TaskSpecRef
from qqtools.plugins.qexp.storage import (
    DurableStore,
    StagingArea,
    canonical_json_bytes,
    canonical_json_digest,
    read_only_guard,
)

_UTC = datetime(2026, 12, 21, 11, 0, 0, tzinfo=timezone.utc)
_PROJECT_ID = ProjectId("proj-sub-pages")
_GROUP = GroupName("exp-pages")
_MACHINE = MachineName("gpu-01")


def _actor() -> VerifiedActor:
    return VerifiedActor(
        principal=PrincipalKind.LIVE_AGENT,
        capabilities=effective_capabilities(PrincipalKind.LIVE_AGENT),
        machine_name=_MACHINE,
        runtime_id=RuntimeId("a" * 64),
        executor_epoch=Epoch(1),
        registration_generation=Incarnation("reg-gen-1"),
    )


def _setup_store(
    tmp_path: Path,
) -> tuple[ProjectLayout, DurableStore, ProjectLockManager, ProjectBlobStore, SubmissionPagesStore]:
    shared_root = tmp_path / ".qexp"
    storage = DurableStore()
    locks = ProjectLockManager(shared_root)
    initialize_shared_root(shared_root, storage=storage, project_id=_PROJECT_ID, created_at=_UTC, locks=locks.hierarchy)
    layout = ProjectLayout(shared_root)
    staging = StagingArea(layout.tmp_dir, "project", "sub-pages-test")
    blobs = ProjectBlobStore(layout, storage=storage, locks=locks)
    store = SubmissionPagesStore(layout, storage=storage, locks=locks, staging=staging, blob_store=blobs)
    return layout, storage, locks, blobs, store


def _make_item(
    idx: int,
    *,
    payload_padding: str = "",
    depends_on: tuple[TaskId, ...] = (),
    group_seq_offset: int | None = None,
) -> SubmissionTaskPlanItem:
    inline: dict[str, Any] = {"command": ["python", "train.py", f"--idx={idx}"]}
    if payload_padding:
        inline["note"] = payload_padding
    spec_ref = TaskSpecRef(
        lane=Lane.GPU,
        requested_gpus=1,
        requested_cpus=None,
        working_directory="/work/exp",
        spec_digest=Digest(canonical_json_digest(inline)),
        inline_spec=inline,
        blob_ref=None,
    )
    return SubmissionTaskPlanItem(
        task_id=TaskId(f"{idx:012d}"),
        name=f"train-{idx:04d}",
        group_seq_offset=idx if group_seq_offset is None else group_seq_offset,
        placement=TaskPlacement(mode=PlacementMode.GROUP, machines=()),
        spec_ref=spec_ref,
        depends_on_task_ids=tuple(sorted(set(depends_on))),
        rank_offset=idx,
    )


def _make_raw_item(
    idx: int,
    *,
    inline_spec: dict[str, Any],
    depends_on: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "task_id": f"a{idx:011d}",
        "name": f"raw-{idx:04d}",
        "group_seq_offset": idx,
        "placement": TaskPlacement(mode=PlacementMode.GROUP, machines=()),
        "spec_ref": {
            "lane": Lane.GPU,
            "requested_gpus": 1,
            "requested_cpus": None,
            "working_directory": "/work/exp",
            "inline_spec": inline_spec,
        },
        "depends_on_task_ids": list(depends_on),
        "rank_offset": idx,
    }


def _tree_snapshot(root: Path) -> dict[str, tuple[int, int, int]]:
    snap: dict[str, tuple[int, int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            st = os.lstat(full)
            snap[os.path.relpath(full, root)] = (st.st_ino, st.st_size, st.st_mtime_ns)
    return snap


def test_exports_and_lock_rank_contract() -> None:
    assert SharedIdempotencyLockRank.IDEMPOTENCY == 20
    assert list(SharedIdempotencyLockRank) == [SharedIdempotencyLockRank.IDEMPOTENCY]
    assert SHARED_LOCK_RANKS["IDEMPOTENCY"] == SharedIdempotencyLockRank.IDEMPOTENCY.value
    assert MAX_SUBMISSION_PAGE_ITEMS == 64
    assert MAX_SUBMISSION_PAGE_BYTES == 16_384
    assert MAX_SUBMISSION_DIRECT_PAGES == 64
    assert all(not name.startswith("_") for name in MODULE_ALL)
    for expected in (
        "IdempotencyBinding",
        "SubmissionManifest",
        "SubmissionPage",
        "SubmissionPageIndex",
        "SubmissionPageRef",
        "SubmissionPagesStore",
        "SubmissionTaskPlanItem",
    ):
        assert expected in MODULE_ALL


def test_dual_limit_item_and_byte_paging_roundtrip_and_corruption(tmp_path: Path) -> None:
    layout, _storage, _locks, _blobs, store = _setup_store(tmp_path)

    # 1) Dual-limit packing: 130 small items respect both <= 64 items and <= 16 KiB per page.
    op_items = OperationId("sub_item_limit")
    small_items = [_make_item(i) for i in range(130)]
    manifest_items = store.prepare_pages_and_manifest(
        operation_id=op_items,
        idempotency_key="idem-item-limit",
        raw_request_digest=Digest("1" * 64),
        items=small_items,
        target_group=_GROUP,
        updated_at=_UTC,
        actor=_actor(),
    )
    assert manifest_items.state == "PREPARED"
    assert manifest_items.total_tasks == 130
    assert manifest_items.page_count >= 3
    assert all(1 <= ref.item_count <= MAX_SUBMISSION_PAGE_ITEMS for ref in manifest_items.pages)
    assert sum(ref.item_count for ref in manifest_items.pages) == 130
    assert manifest_items.pages_index_ref is None
    assert manifest_items.plan_root_digest == compute_plan_root_digest(manifest_items.pages)

    roundtrip = list(store.iter_plan_items(op_items, ensure_durable=True))
    assert roundtrip == small_items

    for ref in manifest_items.pages:
        page_file = layout.submission_dir(op_items) / ref.ref
        assert page_file.stat().st_size <= MAX_SUBMISSION_PAGE_BYTES
        page = store.read_page(op_items, ref, ensure_durable=True)
        assert isinstance(page, SubmissionPage)
        assert page.byte_size is not None and page.byte_size <= MAX_SUBMISSION_PAGE_BYTES
        assert page.digest == ref.digest

    # Explicit 64-item ceiling enforced on SubmissionPage and SubmissionPageRef.
    from qqtools.plugins.qexp.storage import RecordSizeError

    with pytest.raises(RecordSizeError):
        SubmissionPage(op_id=op_items, page_index=0, items=tuple(small_items[: MAX_SUBMISSION_PAGE_ITEMS + 1]))
    with pytest.raises(RecordSizeError):
        SubmissionPageRef(
            page_index=0,
            ref=submission_page_ref_path(0),
            item_count=MAX_SUBMISSION_PAGE_ITEMS + 1,
            digest=Digest("a" * 64),
        )

    # 2) Byte limit: 18 items with ~1.8 KiB inline spec each -> far fewer than 64 per page, <= 16 KiB per page.
    op_bytes = OperationId("sub_byte_limit")
    padded_items = [_make_item(i, payload_padding="z" * 1700) for i in range(18)]
    manifest_bytes = store.prepare_pages_and_manifest(
        operation_id=op_bytes,
        idempotency_key="idem-byte-limit",
        raw_request_digest=Digest("2" * 64),
        items=padded_items,
        target_group=_GROUP,
        updated_at=_UTC,
    )
    assert manifest_bytes.page_count >= 3
    assert all(ref.item_count < MAX_SUBMISSION_PAGE_ITEMS for ref in manifest_bytes.pages)
    for ref in manifest_bytes.pages:
        assert (layout.submission_dir(op_bytes) / ref.ref).stat().st_size <= MAX_SUBMISSION_PAGE_BYTES
    assert list(store.iter_plan_items(manifest_bytes, ensure_durable=True)) == padded_items

    # 3) Corruption detection fails closed on digest mismatch and path traversal.
    victim = layout.submission_dir(op_items) / submission_page_ref_path(0)
    corrupted = victim.read_bytes().replace(b"train-0000", b"train-9999", 1)
    assert corrupted != victim.read_bytes()
    victim.write_bytes(corrupted)
    with pytest.raises(FailClosedError, match="SHA-256 mismatch|corrupt_submission_page"):
        store.read_page(op_items, manifest_items.pages[0], ensure_durable=False)
    with pytest.raises(FailClosedError):
        list(store.iter_plan_items(op_items, ensure_durable=False))
    with pytest.raises(ValidationError):
        store.read_page(op_items, "../manifest/v0000000001.json")


def test_oversized_single_task_overflows_to_blobs(tmp_path: Path) -> None:
    layout, _storage, _locks, blobs, store = _setup_store(tmp_path)
    op_id = OperationId("sub_blob_overflow")

    # Oversized inline_spec (> 2048 bytes) AND oversized depends_on_task_ids (> 64 items).
    big_spec = {
        "command": ["python", "train.py"],
        "args": ["x" * (TASK_SPEC_INLINE_MAX_BYTES + 2000)],
        "env": {f"VAR_{i:03d}": "v" * 20 for i in range(60)},
    }
    big_deps = [f"d{i:011d}" for i in range(TASK_DEPENDS_ON_MAX_ITEMS + 15)]
    raw_item = _make_raw_item(0, inline_spec=big_spec, depends_on=big_deps)

    manifest = store.prepare_pages_and_manifest(
        operation_id=op_id,
        idempotency_key="idem-overflow",
        raw_request_digest=Digest("3" * 64),
        items=[raw_item],
        target_group=_GROUP,
        updated_at=_UTC,
    )
    assert manifest.total_tasks == 1
    assert manifest.page_count == 1
    page_path = layout.submission_dir(op_id) / manifest.pages[0].ref
    assert page_path.stat().st_size <= MAX_SUBMISSION_PAGE_BYTES

    loaded_items = list(store.iter_plan_items(op_id, ensure_durable=True))
    assert len(loaded_items) == 1
    item = loaded_items[0]
    assert item.spec_ref.inline_spec is None
    assert item.spec_ref.blob_ref is not None
    assert item.depends_on_task_ids == ()
    assert item.depends_on_blob_ref is not None

    # Verify blobs exist and match canonical contents.
    decoded_spec = blobs.read_json(item.spec_ref.blob_ref, expected_digest=item.spec_ref.spec_digest)
    assert dict(decoded_spec) == big_spec
    decoded_deps = blobs.read_json(item.depends_on_blob_ref)
    assert decoded_deps["kind"] == "task_depends_on"
    assert decoded_deps["task_id"] == item.task_id.value
    assert decoded_deps["depends_on_task_ids"] == sorted(big_deps)
    assert item.spec_ref.blob_ref == format_blob_ref(item.spec_ref.spec_digest)

    # Also verify a huge page-packing item (big working_directory + inline spec) still fits page <= 16 KiB.
    assert (layout.blobs_dir / Path(item.spec_ref.blob_ref).name).is_file()
    assert (layout.blobs_dir / Path(item.depends_on_blob_ref).name).is_file()


def test_over_64_pages_uses_paginated_secondary_index(tmp_path: Path) -> None:
    layout, _storage, _locks, _blobs, store = _setup_store(tmp_path)
    op_id = OperationId("sub_many_pages")

    # ~1.9 KiB per item -> ~7 items per 16 KiB page. 500 items -> > 70 pages!
    items = [_make_item(i, payload_padding="p" * 1850) for i in range(500)]
    manifest = store.prepare_pages_and_manifest(
        operation_id=op_id,
        idempotency_key="idem-many-pages",
        raw_request_digest=Digest("4" * 64),
        items=items,
        target_group=_GROUP,
        updated_at=_UTC,
    )
    assert manifest.page_count > MAX_SUBMISSION_DIRECT_PAGES
    assert manifest.pages == ()
    assert manifest.pages_index_ref == "pages/index.json"
    assert manifest.pages_index_digest is not None

    manifest_file = layout.submission_manifest_dir(op_id) / "v0000000001.json"
    assert manifest_file.stat().st_size <= SUBMISSION_MANIFEST_MAX_BYTES

    index_file = layout.submission_pages_dir(op_id) / "index.json"
    assert index_file.is_file()
    assert index_file.stat().st_size <= MAX_SUBMISSION_PAGE_BYTES

    index_shards = sorted(layout.submission_pages_dir(op_id).glob("index.l*.json"))
    assert len(index_shards) >= 2
    for shard in index_shards:
        assert shard.stat().st_size <= MAX_SUBMISSION_PAGE_BYTES
    # Level-0 first shard hits the exact 64-item cap before the 16 KiB byte cap.
    from qqtools.plugins.qexp.storage import read_immutable_page

    first_shard = read_immutable_page(index_shards[0], max_bytes=MAX_SUBMISSION_PAGE_BYTES)
    assert first_shard["item_count"] == MAX_SUBMISSION_PAGE_ITEMS

    index = store.read_page_index(
        op_id,
        expected_digest=manifest.pages_index_digest,
        expected_plan_root_digest=manifest.plan_root_digest,
        expected_total_pages=manifest.page_count,
        ensure_durable=True,
    )
    assert isinstance(index, SubmissionPageIndex)
    assert index.total_pages == manifest.page_count
    assert index.shard_count == len(index_shards)
    assert len(index.page_refs) == manifest.page_count
    assert list(store.iter_plan_items(op_id, ensure_durable=True)) == items


def test_idempotency_binding_reuse_and_conflict(tmp_path: Path) -> None:
    layout, _storage, locks, _blobs, store = _setup_store(tmp_path)
    key_digest = compute_idempotency_key_digest("submit-req-key-1")
    sem_a = Digest("a" * 64)
    sem_b = Digest("b" * 64)
    raw_dig = Digest("c" * 64)
    op_a = OperationId("sub_idem_a")
    op_b = OperationId("sub_idem_b")

    # Also verify lock order accepts caller holding SCHEMA(10, SH) -> IDEMPOTENCY(20, EX).
    with (
        locks.shared(locks.schema_key(), create=False),
        locks.exclusive(locks.idempotency_key(key_digest), create=True),
    ):
        created = store.bind_idempotency_key(
            key_digest,
            operation_id=op_a,
            semantic_digest=sem_a,
            raw_request_digest=raw_dig,
            created_at=_UTC,
        )
    assert isinstance(created, IdempotencyBinding)
    assert created.operation_id == op_a
    idem_file = layout.idempotency_file(key_digest)
    assert idem_file.stat().st_size <= IDEMPOTENCY_MAX_BYTES

    # Same (key_digest, semantic_digest) returns existing binding (idempotent reuse).
    reused = store.bind_idempotency_key(
        key_digest,
        operation_id=op_b,
        semantic_digest=sem_a,
        raw_request_digest=raw_dig,
        created_at=_UTC,
    )
    assert reused == created
    assert reused.operation_id == op_a

    # Different semantic_digest for the same key_digest raises ConflictError.
    with pytest.raises(ConflictError) as exc_info:
        store.bind_idempotency_key(
            key_digest,
            operation_id=op_b,
            semantic_digest=sem_b,
            raw_request_digest=raw_dig,
            created_at=_UTC,
        )
    assert exc_info.value.code == "idempotency_key_conflict"

    read_back = store.read_idempotency_binding(key_digest, ensure_durable=True)
    assert read_back == created
    assert store.read_idempotency_binding(compute_idempotency_key_digest("missing-key")) is None


def test_manifest_cas_transitions_and_terminal_immutability(tmp_path: Path) -> None:
    _layout, _storage, _locks, _blobs, store = _setup_store(tmp_path)
    items = [_make_item(0)]

    op_commit = OperationId("sub_cas_commit")
    prepared = store.prepare_pages_and_manifest(
        operation_id=op_commit,
        idempotency_key="idem-cas-commit",
        raw_request_digest=Digest("5" * 64),
        items=items,
        target_group=_GROUP,
        updated_at=_UTC,
    )
    assert prepared.state == "PREPARED"
    assert prepared.rev == Revision(1)

    # Stale expected_rev rejected.
    with pytest.raises(ConflictError) as stale_exc:
        store.transition_manifest_state(
            op_commit,
            expected_rev=Revision(99),
            target_state="COMMITTED",
            tx_id=TxId("tx-stale"),
            updated_at=_UTC,
        )
    assert stale_exc.value.code == "submission_manifest_stale_rev"

    # Regression to PREPARED rejected.
    with pytest.raises(ValidationError):
        store.transition_manifest_state(
            op_commit,
            expected_rev=Revision(1),
            target_state="PREPARED",
            tx_id=TxId("tx-regress"),
            updated_at=_UTC,
        )

    committed = store.transition_manifest_state(
        op_commit,
        expected_rev=Revision(1),
        target_state="COMMITTED",
        tx_id=TxId("tx-commit-1"),
        allocated_rank_range={"start": 10, "end": 10},
        group_seq_range={"seq_start": 1, "seq_end": 1},
        dependency_graph_rev=3,
        updated_at=_UTC,
        actor=_actor(),
    )
    assert isinstance(committed, SubmissionManifest)
    assert committed.state == "COMMITTED"
    assert committed.rev == Revision(2)
    assert committed.committed_at is not None
    assert committed.allocated_rank_range == {"start": 10, "end": 10}
    assert committed.group_seq_range == {"seq_start": 1, "seq_end": 1}
    assert committed.dependency_graph_rev == 3

    # Terminal COMMITTED cannot transition to ABORTED or COMMITTED again.
    for target in ("ABORTED", "COMMITTED"):
        with pytest.raises(ConflictError) as term_exc:
            store.transition_manifest_state(
                op_commit,
                expected_rev=Revision(2),
                target_state=target,  # type: ignore[arg-type]
                tx_id=TxId(f"tx-after-{target.lower()}"),
                updated_at=_UTC,
            )
        assert term_exc.value.code == "submission_manifest_terminal"

    # PREPARED -> ABORTED also immutable afterwards.
    op_abort = OperationId("sub_cas_abort")
    store.prepare_pages_and_manifest(
        operation_id=op_abort,
        idempotency_key="idem-cas-abort",
        raw_request_digest=Digest("6" * 64),
        items=items,
        target_group=_GROUP,
        updated_at=_UTC,
    )
    aborted = store.transition_manifest_state(
        op_abort,
        expected_rev=Revision(1),
        target_state="ABORTED",
        tx_id=TxId("tx-abort-1"),
        aborted_reason="operator_cancelled",
        updated_at=_UTC,
    )
    assert aborted.state == "ABORTED"
    assert aborted.rev == Revision(2)
    assert aborted.aborted_reason == "operator_cancelled"
    assert aborted.committed_at is None
    with pytest.raises(ConflictError) as abort_exc:
        store.transition_manifest_state(
            op_abort,
            expected_rev=Revision(2),
            target_state="COMMITTED",
            tx_id=TxId("tx-abort-then-commit"),
            updated_at=_UTC,
        )
    assert abort_exc.value.code == "submission_manifest_terminal"


def test_read_only_guard_allows_all_read_apis_without_writes(tmp_path: Path) -> None:
    layout, _storage, _locks, _blobs, store = _setup_store(tmp_path)
    op_id = OperationId("sub_ro_paged")
    items = [_make_item(i, payload_padding="r" * 1850) for i in range(500)]
    manifest = store.prepare_pages_and_manifest(
        operation_id=op_id,
        idempotency_key="idem-ro-key",
        raw_request_digest=Digest("7" * 64),
        items=items,
        target_group=_GROUP,
        updated_at=_UTC,
    )
    key_digest = compute_idempotency_key_digest("idem-ro-key")
    binding = store.bind_idempotency_key(
        key_digest,
        operation_id=op_id,
        semantic_digest=manifest.semantic_digest,
        raw_request_digest=manifest.raw_request_digest,
        created_at=_UTC,
    )
    # Remove dynamic idempotency lock file to confirm read-only API never recreates it.
    idem_lock = layout.idempotency_lock_file(key_digest)
    if idem_lock.exists():
        idem_lock.unlink()
    assert not idem_lock.exists()

    before = _tree_snapshot(layout.shared_root)
    with read_only_guard("test_submission_pages_ro"):
        ro_manifest = store.read_manifest(op_id, ensure_durable=False)
        assert ro_manifest is not None
        assert ro_manifest.pages_index_ref == "pages/index.json"
        ro_index = store.read_page_index(
            op_id,
            expected_digest=ro_manifest.pages_index_digest,
            expected_plan_root_digest=ro_manifest.plan_root_digest,
            expected_total_pages=ro_manifest.page_count,
            ensure_durable=False,
        )
        ro_page0 = store.read_page(op_id, ro_index.page_refs[0], ensure_durable=False)
        assert len(ro_page0.items) == ro_index.page_refs[0].item_count
        ro_items = list(store.iter_plan_items(op_id, ensure_durable=False))
        assert ro_items == items
        ro_binding = store.read_idempotency_binding(key_digest, ensure_durable=False)
        assert ro_binding == binding
        assert store.read_manifest(OperationId("sub_missing"), ensure_durable=False) is None
        assert store.read_idempotency_binding(compute_idempotency_key_digest("nope"), ensure_durable=False) is None

    assert not idem_lock.exists()
    assert _tree_snapshot(layout.shared_root) == before
    # Ensure canonical_json_bytes import stays verified on manifest payload budget.
    assert len(canonical_json_bytes(manifest.to_payload())) <= SUBMISSION_MANIFEST_MAX_BYTES
    assert isinstance(SubmissionPageRef.from_dict(ro_index.page_refs[0].to_dict()), SubmissionPageRef)


def test_referenced_blobs_verified_and_refreshed_before_prepare(tmp_path: Path) -> None:
    layout, _storage, locks, blobs, store = _setup_store(tmp_path)
    task_id = TaskId("a00000000001")
    other_task_id = TaskId("b00000000002")
    dep_id = TaskId("c00000000003")

    missing_digest = Digest("d" * 64)
    missing_ref = format_blob_ref(missing_digest)

    # 1) Missing spec blob rejected for typed SubmissionTaskPlanItem and mapping input before any write.
    missing_spec_item = SubmissionTaskPlanItem(
        task_id=task_id,
        name="missing-spec",
        group_seq_offset=0,
        placement=TaskPlacement(mode=PlacementMode.GROUP, machines=()),
        spec_ref=TaskSpecRef(
            lane=Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/work",
            spec_digest=missing_digest,
            inline_spec=None,
            blob_ref=missing_ref,
        ),
        rank_offset=0,
    )
    for idx, candidate in enumerate(
        (
            missing_spec_item,
            {
                "task_id": task_id.value,
                "name": "missing-spec-map",
                "group_seq_offset": 0,
                "placement": TaskPlacement(mode=PlacementMode.GROUP, machines=()),
                "spec_ref": {
                    "lane": Lane.GPU,
                    "requested_gpus": 1,
                    "requested_cpus": None,
                    "working_directory": "/work",
                    "blob_ref": missing_ref,
                },
            },
        )
    ):
        op_id = OperationId(f"sub_missing_spec_{idx}")
        with pytest.raises(FailClosedError) as exc_info:
            store.prepare_pages_and_manifest(
                operation_id=op_id,
                idempotency_key=f"idem-missing-spec-{idx}",
                raw_request_digest=Digest("1" * 64),
                items=[candidate],
                target_group=_GROUP,
                updated_at=_UTC,
            )
        assert exc_info.value.code == "referenced_blob_missing"
        assert not layout.submission_dir(op_id).exists()

    # 2) Missing depends blob rejected for typed SubmissionTaskPlanItem and mapping input.
    valid_inline = {"command": ["python", "ok.py"]}
    valid_spec = TaskSpecRef(
        lane=Lane.GPU,
        requested_gpus=1,
        requested_cpus=None,
        working_directory="/work",
        spec_digest=Digest(canonical_json_digest(valid_inline)),
        inline_spec=valid_inline,
        blob_ref=None,
    )
    missing_dep_item = SubmissionTaskPlanItem(
        task_id=task_id,
        name="missing-dep",
        group_seq_offset=0,
        placement=TaskPlacement(mode=PlacementMode.GROUP, machines=()),
        spec_ref=valid_spec,
        depends_on_task_ids=(),
        depends_on_blob_ref=missing_ref,
        rank_offset=0,
    )
    for idx, candidate in enumerate(
        (
            missing_dep_item,
            {
                "task_id": task_id.value,
                "name": "missing-dep-map",
                "group_seq_offset": 0,
                "placement": TaskPlacement(mode=PlacementMode.GROUP, machines=()),
                "spec_ref": valid_spec,
                "depends_on_blob_ref": missing_ref,
            },
        )
    ):
        op_id = OperationId(f"sub_missing_dep_{idx}")
        with pytest.raises(FailClosedError) as exc_info:
            store.prepare_pages_and_manifest(
                operation_id=op_id,
                idempotency_key=f"idem-missing-dep-{idx}",
                raw_request_digest=Digest("2" * 64),
                items=[candidate],
                target_group=_GROUP,
                updated_at=_UTC,
            )
        assert exc_info.value.code == "referenced_blob_missing"
        assert not layout.submission_dir(op_id).exists()

    # 3) Prepare real blobs for digest-mismatch, task-mismatch, corrupt-dep, and mtime-refresh tests.
    real_spec_payload = {"command": ["python", "train.py"], "args": ["s" * 2500]}
    spec_blob = blobs.put_json(real_spec_payload)
    spec_blob_ref = format_blob_ref(spec_blob.sha256)
    spec_digest = Digest(spec_blob.sha256)

    dep_blob = blobs.put_json(
        {
            "schema_format": 7,
            "kind": "task_depends_on",
            "task_id": task_id.value,
            "depends_on_task_ids": [dep_id.value],
        }
    )
    dep_blob_ref = format_blob_ref(dep_blob.sha256)

    bad_kind_blob = blobs.put_json(
        {
            "schema_format": 7,
            "kind": "wrong_kind",
            "task_id": task_id.value,
            "depends_on_task_ids": [dep_id.value],
        }
    )

    # 3a) spec_ref.spec_digest mismatch against blob_ref rejected.
    bad_digest_item = SubmissionTaskPlanItem(
        task_id=task_id,
        name="bad-spec-digest",
        group_seq_offset=0,
        placement=TaskPlacement(mode=PlacementMode.GROUP, machines=()),
        spec_ref=TaskSpecRef(
            lane=Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/work",
            spec_digest=Digest("e" * 64),
            inline_spec=None,
            blob_ref=spec_blob_ref,
        ),
        rank_offset=0,
    )
    op_bad_digest = OperationId("sub_bad_spec_digest")
    with pytest.raises(FailClosedError) as exc_info:
        store.prepare_pages_and_manifest(
            operation_id=op_bad_digest,
            idempotency_key="idem-bad-spec-digest",
            raw_request_digest=Digest("3" * 64),
            items=[bad_digest_item],
            target_group=_GROUP,
            updated_at=_UTC,
        )
    assert exc_info.value.code == "blob_digest_mismatch"
    assert not layout.submission_dir(op_bad_digest).exists()

    # 3b) depends_on_blob_ref pointing to a different task_id rejected.
    wrong_task_dep_item = SubmissionTaskPlanItem(
        task_id=other_task_id,
        name="wrong-dep-task",
        group_seq_offset=0,
        placement=TaskPlacement(mode=PlacementMode.GROUP, machines=()),
        spec_ref=valid_spec,
        depends_on_blob_ref=dep_blob_ref,
        rank_offset=0,
    )
    op_wrong_task = OperationId("sub_wrong_dep_task")
    with pytest.raises(FailClosedError) as exc_info:
        store.prepare_pages_and_manifest(
            operation_id=op_wrong_task,
            idempotency_key="idem-wrong-dep-task",
            raw_request_digest=Digest("4" * 64),
            items=[wrong_task_dep_item],
            target_group=_GROUP,
            updated_at=_UTC,
        )
    assert exc_info.value.code == "depends_blob_task_mismatch"
    assert not layout.submission_dir(op_wrong_task).exists()

    # 3c) Corrupt depends blob payload rejected.
    corrupt_dep_item = SubmissionTaskPlanItem(
        task_id=task_id,
        name="corrupt-dep",
        group_seq_offset=0,
        placement=TaskPlacement(mode=PlacementMode.GROUP, machines=()),
        spec_ref=valid_spec,
        depends_on_blob_ref=format_blob_ref(bad_kind_blob.sha256),
        rank_offset=0,
    )
    op_corrupt_dep = OperationId("sub_corrupt_dep")
    with pytest.raises(FailClosedError) as exc_info:
        store.prepare_pages_and_manifest(
            operation_id=op_corrupt_dep,
            idempotency_key="idem-corrupt-dep",
            raw_request_digest=Digest("5" * 64),
            items=[corrupt_dep_item],
            target_group=_GROUP,
            updated_at=_UTC,
        )
    assert exc_info.value.code == "corrupt_depends_blob"
    assert not layout.submission_dir(op_corrupt_dep).exists()

    # 4) Reusing existing blobs via typed SubmissionTaskPlanItem refreshes mtime under SCHEMA(10, SH).
    old_ns = 1_700_000_000_000_000_000
    spec_path = layout.blobs_dir / Path(spec_blob_ref).name
    dep_path = layout.blobs_dir / Path(dep_blob_ref).name
    os.utime(spec_path, ns=(old_ns, old_ns))
    os.utime(dep_path, ns=(old_ns, old_ns))
    assert spec_path.stat().st_mtime_ns == old_ns
    assert dep_path.stat().st_mtime_ns == old_ns

    reuse_item = SubmissionTaskPlanItem(
        task_id=task_id,
        name="reuse-typed-blobs",
        group_seq_offset=0,
        placement=TaskPlacement(mode=PlacementMode.GROUP, machines=()),
        spec_ref=TaskSpecRef(
            lane=Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/work",
            spec_digest=spec_digest,
            inline_spec=None,
            blob_ref=spec_blob_ref,
        ),
        depends_on_blob_ref=dep_blob_ref,
        rank_offset=0,
    )
    op_reuse = OperationId("sub_reuse_typed")
    with locks.shared(locks.schema_key(), create=False):
        manifest = store.prepare_pages_and_manifest(
            operation_id=op_reuse,
            idempotency_key="idem-reuse-typed",
            raw_request_digest=Digest("6" * 64),
            items=[reuse_item],
            target_group=_GROUP,
            updated_at=_UTC,
        )
    assert manifest.state == "PREPARED"
    assert spec_path.stat().st_mtime_ns > old_ns
    assert dep_path.stat().st_mtime_ns > old_ns

    # Also verify typed TaskSpecRef inside a mapping input refreshes mtime under SCHEMA(10, SH).
    os.utime(spec_path, ns=(old_ns, old_ns))
    assert spec_path.stat().st_mtime_ns == old_ns
    op_reuse_map = OperationId("sub_reuse_map_spec")
    store.prepare_pages_and_manifest(
        operation_id=op_reuse_map,
        idempotency_key="idem-reuse-map-spec",
        raw_request_digest=Digest("7" * 64),
        items=[
            {
                "task_id": task_id.value,
                "name": "reuse-map-typed-spec",
                "group_seq_offset": 0,
                "placement": TaskPlacement(mode=PlacementMode.GROUP, machines=()),
                "spec_ref": reuse_item.spec_ref,
            }
        ],
        target_group=_GROUP,
        updated_at=_UTC,
    )
    assert spec_path.stat().st_mtime_ns > old_ns


def test_128_char_operation_id_prepare_commit_readback(tmp_path: Path) -> None:
    _layout, _storage, _locks, _blobs, store = _setup_store(tmp_path)
    long_op_id = OperationId("o" * 128)
    assert len(long_op_id.value) == 128
    items = [_make_item(0)]

    prepared = store.prepare_pages_and_manifest(
        operation_id=long_op_id,
        idempotency_key="idem-long-op-id",
        raw_request_digest=Digest("8" * 64),
        items=items,
        target_group=_GROUP,
        updated_at=_UTC,
        actor=_actor(),
    )
    assert prepared.operation_id == long_op_id
    assert prepared.state == "PREPARED"
    assert prepared.rev == Revision(1)

    committed = store.transition_manifest_state(
        long_op_id,
        expected_rev=Revision(1),
        target_state="COMMITTED",
        tx_id=TxId("tx-commit-long-op-id"),
        updated_at=_UTC,
        actor=_actor(),
    )
    assert committed.operation_id == long_op_id
    assert committed.state == "COMMITTED"
    assert committed.rev == Revision(2)

    read_back = store.read_manifest(long_op_id, ensure_durable=True)
    assert read_back == committed
    assert list(store.iter_plan_items(long_op_id, ensure_durable=True)) == items


def test_plan_item_spills_pure_matches_store_normalize(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.project.submission_pages import plan_item_spills

    layout, _storage, _locks, _blobs, store = _setup_store(tmp_path)
    task_id = TaskId.from_entropy(b"\x01\x02\x03\x04\x05\x06\x07\x71")
    deps = tuple(TaskId.from_entropy(i.to_bytes(8, "big")) for i in range(1, 70))
    big_spec = {"command": ["echo", "hi"], "payload": "z" * 3_000}
    raw_spec = {
        "lane": Lane.GPU,
        "requested_gpus": 1,
        "requested_cpus": None,
        "working_directory": "/tmp/work",
        "inline_spec": big_spec,
    }
    placement = TaskPlacement(mode=PlacementMode.GROUP, machines=())

    before = _tree_snapshot(layout.shared_root)
    with read_only_guard():
        planned = plan_item_spills(
            task_id=task_id,
            name="spill-check",
            group_seq_offset=0,
            placement=placement,
            spec_ref=raw_spec,
            depends_on_task_ids=deps,
            rank_offset=0,
        )
    assert _tree_snapshot(layout.shared_root) == before
    assert planned.spill_count == 2
    assert planned.spec_blob_payload is not None
    assert planned.depends_blob_payload is not None
    assert planned.plan_item.spec_ref.inline_spec is None
    assert planned.plan_item.spec_ref.blob_ref is not None
    assert planned.plan_item.depends_on_task_ids == ()
    assert planned.plan_item.depends_on_blob_ref is not None

    # Small item stays inline without max_single_item_bytes, and force-spills when capped.
    small_spec = {
        "lane": Lane.CPU,
        "requested_gpus": 0,
        "requested_cpus": 1,
        "working_directory": "/tmp/work",
        "inline_spec": {"command": ["echo", "ok"]},
    }
    small_dep = TaskId.from_entropy(b"\x00\x00\x00\x00\x00\x00\x00\x99")
    with read_only_guard():
        inline_plan = plan_item_spills(
            task_id=task_id,
            name="small-check",
            group_seq_offset=0,
            placement=placement,
            spec_ref=small_spec,
            depends_on_task_ids=(small_dep,),
            rank_offset=0,
        )
        forced_plan = plan_item_spills(
            task_id=task_id,
            name="small-check",
            group_seq_offset=0,
            placement=placement,
            spec_ref=small_spec,
            depends_on_task_ids=(small_dep,),
            rank_offset=0,
            max_single_item_bytes=16,
        )
    assert inline_plan.spill_count == 0
    assert forced_plan.spill_count == 2
    assert forced_plan.plan_item.spec_ref.inline_spec is None
    assert forced_plan.plan_item.depends_on_task_ids == ()

    # Prepare via store matches pure plan_item_spills item identically.
    op_id = OperationId("sub_spill_parity")
    store.prepare_pages_and_manifest(
        operation_id=op_id,
        idempotency_key="idem-spill-parity",
        raw_request_digest=Digest("9" * 64),
        items=[
            {
                "task_id": task_id,
                "name": "spill-check",
                "group_seq_offset": 0,
                "placement": placement,
                "spec_ref": raw_spec,
                "depends_on_task_ids": list(deps),
                "rank_offset": 0,
            }
        ],
        target_group=_GROUP,
        updated_at=_UTC,
        actor=_actor(),
    )
    assert list(store.iter_plan_items(op_id, ensure_durable=True)) == [planned.plan_item]
