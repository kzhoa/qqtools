"""Integration tests for ``qexp_v2.project.{rank_authority,blobs}``."""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.kernel import (
    Digest,
    FailClosedError,
    MachineName,
    PrincipalKind,
    Revision,
    TxId,
    ValidationError,
    VerifiedActor,
)
from qqtools.plugins.qexp.project.blobs import (
    MAX_BLOB_BYTES,
    ClosedAuditProof,
    ProjectBlobStore,
    format_blob_ref,
    parse_blob_ref,
)
from qqtools.plugins.qexp.project.events import ProjectReasonCode
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.layout import BLOB_MAX_BYTES, ProjectLayout
from qqtools.plugins.qexp.project.locks import ProjectLockManager
from qqtools.plugins.qexp.project.rank_authority import (
    RankAuthorityStore,
    RankBounds,
    RankRange,
    SharedRankAuthorityLockRank,
)
from qqtools.plugins.qexp.storage import (
    DurableStore,
    LockOrderViolationError,
    MutationFence,
    MutationFenceError,
    ReadOnlyViolationError,
    RecordSizeError,
    SymlinkRejectedError,
    canonical_json_digest,
    directory_stamp,
    read_only_guard,
)

_UTC = datetime(2026, 12, 21, 9, 0, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-21T09:00:00Z"


def _cli_actor() -> VerifiedActor:
    return VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=MachineName("gpu-01"))


def _init_project(tmp_path: Path) -> tuple[ProjectLayout, DurableStore, ProjectLockManager]:
    store = DurableStore()
    root = tmp_path / "proj" / ".qexp"
    initialize_shared_root(root, storage=store, created_at=_UTC)
    layout = ProjectLayout(root)
    return layout, store, ProjectLockManager(layout)


def test_rank_authority_lock_rank_enum_and_empty_read_only(tmp_path: Path) -> None:
    assert list(SharedRankAuthorityLockRank) == [SharedRankAuthorityLockRank.RANK_AUTHORITY]
    assert SharedRankAuthorityLockRank.RANK_AUTHORITY.value == 65

    layout, store, locks = _init_project(tmp_path)
    ranks = RankAuthorityStore(layout, storage=store, locks=locks)

    with read_only_guard("rank_ro"):
        bounds = ranks.read_bounds()
        assert bounds.empty is True
        assert bounds.min_rank == 0
        assert bounds.max_rank == 0
        assert bounds.rev == Revision(0)
        locks.assert_stack_empty()
    assert list(layout.rank_authority_dir.iterdir()) == []
    # Confirm read_bounds never creates missing lock files under read_only_guard.
    layout.rank_authority_lock_file.unlink()
    with read_only_guard("rank_ro_no_lock"):
        assert ranks.read_bounds().empty is True
    assert not layout.rank_authority_lock_file.exists()


def test_rank_authority_monotonic_back_and_front_allocations(tmp_path: Path) -> None:
    layout, store, locks = _init_project(tmp_path)
    ranks = RankAuthorityStore(layout, storage=store, locks=locks)
    actor = _cli_actor()

    r1 = ranks.allocate_back(3, tx_id=TxId("tx-back-1"), actor=actor)
    assert r1 == RankRange(start=1, end=3, count=3, rev=Revision(1))

    r2 = ranks.allocate_back(2, tx_id=TxId("tx-back-2"), actor=actor)
    assert r2 == RankRange(start=4, end=5, count=2, rev=Revision(2))

    f1 = ranks.allocate_front(2, tx_id=TxId("tx-front-1"), actor=actor)
    assert f1 == RankRange(start=-1, end=0, count=2, rev=Revision(3))

    f2 = ranks.allocate_front(3, tx_id=TxId("tx-front-2"), actor=actor)
    assert f2 == RankRange(start=-4, end=-2, count=3, rev=Revision(4))

    allocated: list[int] = []
    for rng in (r1, r2, f1, f2):
        allocated.extend(range(rng.start, rng.end + 1))
    assert len(allocated) == len(set(allocated)) == 10

    with read_only_guard("rank_after_alloc"):
        bounds = ranks.read_bounds(ensure_durable=True)
        assert bounds.empty is False
        assert bounds.min_rank == -4
        assert bounds.max_rank == 5
        assert bounds.rev == Revision(4)

    # First allocation from front starts at 0 and decreases monotonically without collision.
    layout2, store2, locks2 = _init_project(tmp_path / "front-first")
    ranks2 = RankAuthorityStore(layout2, storage=store2, locks=locks2)
    ff = ranks2.allocate_front(3, tx_id=TxId("tx-ff-1"))
    assert ff == RankRange(start=-2, end=0, count=3, rev=Revision(1))
    fb = ranks2.allocate_back(2, tx_id=TxId("tx-fb-1"))
    assert fb == RankRange(start=1, end=2, count=2, rev=Revision(2))


def test_rank_authority_repair_requires_exclusive_schema_and_never_shrinks(tmp_path: Path) -> None:
    layout, store, locks = _init_project(tmp_path)
    ranks = RankAuthorityStore(layout, storage=store, locks=locks)
    actor = _cli_actor()

    ranks.allocate_back(5, tx_id=TxId("tx-init"), actor=actor)

    # Calling repair while holding SCHEMA(10, SH) must fail closed (no SH -> EX upgrade).
    with locks.shared(locks.schema_key(), create=False):
        with pytest.raises(LockOrderViolationError):
            ranks.repair_rank_authority([-10, 20], tx_id=TxId("tx-repair-bad"), actor=actor)

    # Repair expands bounds to cover observed ranks.
    repaired = ranks.repair_rank_authority([-10, 20], tx_id=TxId("tx-repair-1"), actor=actor)
    assert isinstance(repaired, RankBounds)
    assert repaired.min_rank == -10
    assert repaired.max_rank == 20
    assert repaired.rev == Revision(2)

    # Narrower observations never shrink existing bounds or bump rev.
    same = ranks.repair_rank_authority([0, 3], tx_id=TxId("tx-repair-2"), actor=actor)
    assert same == repaired

    # Bool rejected as strict int.
    with pytest.raises(ValidationError):
        ranks.repair_rank_authority([True], tx_id=TxId("tx-repair-bool"))  # type: ignore[list-item]

    # Subsequent allocations continue strictly outside repaired bounds.
    nxt_back = ranks.allocate_back(2, tx_id=TxId("tx-after-back"))
    assert (nxt_back.start, nxt_back.end) == (21, 22)
    nxt_front = ranks.allocate_front(2, tx_id=TxId("tx-after-front"))
    assert (nxt_front.start, nxt_front.end) == (-12, -11)


def test_blob_store_dedup_max_bytes_and_read_only_verification(tmp_path: Path) -> None:
    assert MAX_BLOB_BYTES == BLOB_MAX_BYTES == 1_048_576

    layout, store, locks = _init_project(tmp_path)
    blobs = ProjectBlobStore(layout, storage=store, locks=locks)

    payload = {"cmd": ["python", "train.py"], "args": {"lr": 0.001, "epochs": 10}}
    expected_digest = Digest(canonical_json_digest(payload))

    ref1 = blobs.put_json(payload)
    assert ref1.sha256 == expected_digest.value
    ref_str = format_blob_ref(expected_digest)
    assert parse_blob_ref(ref_str) == expected_digest
    assert parse_blob_ref(expected_digest) == expected_digest

    # Deduplication preserves inode and refreshes timestamp on EEXIST.
    st_before = blobs.stat_blob(ref_str)
    assert st_before is not None
    time.sleep(0.015)
    ref2 = blobs.put_json({"args": {"epochs": 10, "lr": 0.001}, "cmd": ["python", "train.py"]})
    assert ref2 == ref1
    st_after = blobs.stat_blob(ref_str)
    assert st_after is not None
    assert (st_after.st_dev, st_after.st_ino) == (st_before.st_dev, st_before.st_ino)
    assert st_after.st_ctime_ns > st_before.st_ctime_ns

    # Enforce explicit 1 MiB cap (NOT L0's 16 MiB default).
    oversized = {"data": "x" * MAX_BLOB_BYTES}
    with pytest.raises(RecordSizeError):
        blobs.put_json(oversized)

    # Read-only access verifies content digest.
    with read_only_guard("blob_ro"):
        loaded = blobs.read_json(ref_str, expected_digest=expected_digest)
        assert loaded == payload
        assert blobs.read_json(expected_digest) == payload
        with pytest.raises(ReadOnlyViolationError):
            blobs.put_json({"should": "fail"})

    # Digest mismatch, path traversal, and invalid refs rejected.
    wrong_digest = Digest("0" * 64)
    with pytest.raises(FailClosedError):
        blobs.read_json(ref_str, expected_digest=wrong_digest)
    for bad_ref in (
        "../blobs/" + expected_digest.value + ".json",
        "blobs/../" + expected_digest.value + ".json",
        "blobs/" + expected_digest.value.upper() + ".json",
        "blobs/not-a-digest.json",
        expected_digest.value,
    ):
        with pytest.raises(ValidationError):
            blobs.read_json(bad_ref)

    # Symlink replacement rejected.
    other = tmp_path / "other.json"
    other.write_text("{}", encoding="utf-8")
    symlink_digest = Digest("a" * 64)
    layout.blob_file(symlink_digest).symlink_to(other)
    with pytest.raises(SymlinkRejectedError):
        blobs.read_json(symlink_digest)

    # Corrupt content rejected with FailClosedError.
    corrupt_digest = Digest("b" * 64)
    layout.blob_file(corrupt_digest).write_text('{"corrupt":true}', encoding="utf-8")
    with pytest.raises(FailClosedError):
        blobs.read_json(corrupt_digest)


def test_blob_gc_ab01_delete_and_refusals(tmp_path: Path) -> None:
    layout, store, locks = _init_project(tmp_path)
    blobs = ProjectBlobStore(layout, storage=store, locks=locks)

    # 1. Happy path: matching proof, stat, and submissions_dir_stamp deletes blob.
    ref_ok = blobs.put_json({"case": "delete-me"})
    dig_ok = Digest(ref_ok.sha256)
    str_ok = format_blob_ref(dig_ok)
    stat_ok = blobs.stat_blob(dig_ok)
    assert stat_ok is not None
    sub_stamp = directory_stamp(layout.submissions_dir)
    proof_ok = ClosedAuditProof(
        audit_id="audit-1",
        captured_at=_UTC_STR,
        submissions_dir_stamp=sub_stamp,
        unreferenced_digests=frozenset({dig_ok}),
    )

    # GC refuses to run while caller holds SCHEMA(10, SH).
    with locks.shared(locks.schema_key(), create=False):
        with pytest.raises(LockOrderViolationError):
            blobs.gc_unreferenced_blob(
                str_ok,
                audit_proof=proof_ok,
                expected_stat=stat_ok,
                expected_submissions_dir_stamp=sub_stamp,
            )

    deleted = blobs.gc_unreferenced_blob(
        str_ok,
        audit_proof=proof_ok,
        expected_stat=(stat_ok.st_dev, stat_ok.st_ino, stat_ok.st_ctime_ns),
        expected_submissions_dir_stamp=sub_stamp,
    )
    assert deleted.status == "deleted"
    assert deleted.blob_ref == str_ok
    assert deleted.reason is None
    assert blobs.stat_blob(dig_ok) is None

    missing = blobs.gc_unreferenced_blob(
        str_ok,
        audit_proof=proof_ok,
        expected_stat=stat_ok,
        expected_submissions_dir_stamp=sub_stamp,
    )
    assert missing.status == "already_missing"

    # 2. Refuse deletion when concurrent put_json (EEXIST) refreshes ctime_ns.
    payload_race = {"case": "keep-me-utime"}
    ref_race = blobs.put_json(payload_race)
    dig_race = Digest(ref_race.sha256)
    str_race = format_blob_ref(dig_race)
    stat_race = blobs.stat_blob(dig_race)
    assert stat_race is not None
    proof_race = ClosedAuditProof(
        audit_id="audit-2",
        captured_at=_UTC_STR,
        submissions_dir_stamp=sub_stamp,
        unreferenced_digests=frozenset({dig_race}),
    )
    time.sleep(0.015)
    blobs.put_json(payload_race)  # EEXIST refresh bumps ctime_ns.

    refused_ctime = blobs.gc_unreferenced_blob(
        str_race,
        audit_proof=proof_race,
        expected_stat=stat_race,
        expected_submissions_dir_stamp=sub_stamp,
    )
    assert refused_ctime.status == "refused"
    assert refused_ctime.reason is not None
    assert refused_ctime.reason.code == ProjectReasonCode.BLOB_GC_REFUSED.value
    assert blobs.stat_blob(dig_race) is not None

    # 3. Refuse deletion when submissions_dir_stamp changed concurrently.
    payload_sub = {"case": "keep-me-sub-stamp"}
    ref_sub = blobs.put_json(payload_sub)
    dig_sub = Digest(ref_sub.sha256)
    str_sub = format_blob_ref(dig_sub)
    stat_sub = blobs.stat_blob(dig_sub)
    assert stat_sub is not None
    old_sub_stamp = directory_stamp(layout.submissions_dir)
    proof_sub = ClosedAuditProof(
        audit_id="audit-3",
        captured_at=_UTC_STR,
        submissions_dir_stamp=old_sub_stamp,
        unreferenced_digests=frozenset({dig_sub}),
    )
    time.sleep(0.015)
    os.mkdir(layout.submissions_dir / "sub-concurrent-1")

    refused_stamp = blobs.gc_unreferenced_blob(
        str_sub,
        audit_proof=proof_sub,
        expected_stat=stat_sub,
        expected_submissions_dir_stamp=old_sub_stamp,
    )
    assert refused_stamp.status == "refused"
    assert refused_stamp.reason is not None
    assert refused_stamp.reason.code == ProjectReasonCode.BLOB_GC_REFUSED.value
    assert blobs.stat_blob(dig_sub) is not None


def test_rank_authority_preheld_rank_without_schema_and_denying_fence(tmp_path: Path) -> None:
    """P1-2 & P1-6: pre-held Rank 65 without SCHEMA(10) fails; denying fence blocks before lock creation."""
    layout, store, locks = _init_project(tmp_path)
    ranks = RankAuthorityStore(layout, storage=store, locks=locks)

    # Holding only RANK_AUTHORITY(65) without SCHEMA(10) must be rejected.
    with locks.exclusive(locks.rank_authority_key(), create=True):
        with pytest.raises(LockOrderViolationError):
            ranks.allocate_back(1, tx_id=TxId("tx-no-schema"))

    def _deny() -> None:
        raise MutationFenceError("fenced_test")

    # Denying fence must fail before creating missing rank-authority.lock or writing cell versions.
    layout.rank_authority_lock_file.unlink()
    denying_fence = MutationFence(root=layout.shared_root, before_write=_deny)
    with pytest.raises(MutationFenceError):
        ranks.allocate_back(1, tx_id=TxId("tx-fenced"), mutation_fence=denying_fence)
    assert not layout.rank_authority_lock_file.exists()
    assert list(layout.rank_authority_dir.iterdir()) == []

    # Blobs put_json with denying fence creates zero blobs.
    blobs = ProjectBlobStore(layout, storage=store, locks=locks)
    with pytest.raises(MutationFenceError):
        blobs.put_json({"blocked": True}, mutation_fence=denying_fence)
    assert list(layout.blobs_dir.iterdir()) == []
