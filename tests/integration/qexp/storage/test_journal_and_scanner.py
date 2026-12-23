"""Integration tests for ``qexp_v2.storage.journal`` (ST-11)."""

from __future__ import annotations

import os
import zlib
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.storage.blobs import BlobStore
from qqtools.plugins.qexp.storage.codec import canonical_json_bytes
from qqtools.plugins.qexp.storage.errors import (
    BlobCorruptionError,
    IoBoundaryViolationError,
    JournalCorruptionError,
    LockOrderViolationError,
    MutationFenceError,
    ReadOnlyViolationError,
    RecordSizeError,
    SymlinkRejectedError,
)
from qqtools.plugins.qexp.storage.journal import (
    DirectoryScanner,
    FramedJournal,
    JournalPosition,
    PageBudget,
    decode_frames,
    directory_stamp,
    encode_frame,
    is_path_present,
    pack_pages,
    read_immutable_page,
    scan_directory_lex_page,
    validate_regular_within_root,
    write_immutable_page,
)
from qqtools.plugins.qexp.storage.locks import LockHierarchy, LockKey, ensure_lock_file
from qqtools.plugins.qexp.storage.store import (
    DirectorySyncBatch,
    MutationFence,
    fenced_mutations,
    forbid_root_io_guard,
    read_only_guard,
    sha256_bytes,
)


class TestImmutablePaging:
    def test_pack_pages_respects_dual_item_and_byte_limits(self) -> None:
        items = [{"id": i, "payload": "x" * 200} for i in range(150)]
        budget = PageBudget(max_items=64, max_bytes=16_384)
        slices = pack_pages(items, budget=budget, header_overhead_bytes=256)

        assert len(slices) >= 3
        repacked: list[dict[str, Any]] = []
        for idx, page in enumerate(slices):
            assert page.page_index == idx
            assert 1 <= len(page.items) <= budget.max_items
            assert page.estimated_bytes <= budget.max_bytes
            exact = 256 + sum(len(canonical_json_bytes(item)) for item in page.items) + (len(page.items) - 1)
            assert page.estimated_bytes == exact
            repacked.extend(dict(item) for item in page.items)
        assert repacked == items

        tight_budget = PageBudget(max_items=64, max_bytes=1_024)
        tight_slices = pack_pages(items[:20], budget=tight_budget, header_overhead_bytes=256)
        assert len(tight_slices) > 1
        assert all(
            len(s.items) <= tight_budget.max_items and s.estimated_bytes <= tight_budget.max_bytes for s in tight_slices
        )

    def test_pack_pages_empty_returns_empty_tuple(self) -> None:
        assert pack_pages(()) == ()

    def test_pack_pages_spills_oversized_item_to_blob_store(self, tmp_path: Path) -> None:
        blob_store = BlobStore(tmp_path / "blobs")
        budget = PageBudget(max_items=16, max_bytes=1_024)
        oversized = {"id": "big", "blob": "a" * 2_500}
        normal = {"id": "small", "blob": "b" * 10}

        spilled_refs: list[str] = []

        def _spill(item: Any) -> dict[str, Any]:
            ref = blob_store.put_json(item)
            spilled_refs.append(ref.sha256)
            return {"spilled_sha256": ref.sha256, "size_bytes": ref.size_bytes}

        slices = pack_pages([normal, oversized], budget=budget, blob_spiller=_spill)
        assert len(spilled_refs) == 1
        assert blob_store.get_json(spilled_refs[0]) == oversized
        assert len(slices) == 1
        assert slices[0].items[0] == normal
        assert slices[0].items[1]["spilled_sha256"] == spilled_refs[0]
        assert slices[0].estimated_bytes <= budget.max_bytes

    def test_pack_pages_oversized_without_spiller_or_still_too_large_raises(self) -> None:
        budget = PageBudget(max_items=8, max_bytes=512)
        huge = {"data": "z" * 1_000}

        with pytest.raises(RecordSizeError):
            pack_pages([huge], budget=budget)

        with pytest.raises(RecordSizeError):
            pack_pages([huge], budget=budget, blob_spiller=lambda item: {"still_big": "q" * 800})

    def test_write_and_read_immutable_page_round_trip_and_tamper(self, tmp_path: Path) -> None:
        page_path = tmp_path / "pages" / "page-0001.json"
        budget = PageBudget(max_items=4, max_bytes=4_096)
        envelope = {"schema": 1, "items": [{"k": 1}, {"k": 2}]}

        with DirectorySyncBatch() as batch:
            ref = write_immutable_page(page_path, envelope, budget=budget, dir_sync_batch=batch)

        assert ref.path == page_path
        assert ref.item_count == 2
        assert ref.byte_size == len(canonical_json_bytes(envelope))
        assert ref.sha256 == sha256_bytes(page_path.read_bytes())

        loaded = read_immutable_page(
            page_path,
            max_bytes=budget.max_bytes,
            expected_sha256=ref.sha256,
            ensure_durable=True,
        )
        assert loaded == envelope

        tampered = page_path.read_bytes().replace(b"1", b"9", 1)
        page_path.write_bytes(tampered)
        with pytest.raises(BlobCorruptionError):
            read_immutable_page(page_path, max_bytes=budget.max_bytes, expected_sha256=ref.sha256)

    def test_write_immutable_page_enforces_max_items_before_creation(self, tmp_path: Path) -> None:
        page_path = tmp_path / "pages" / "too-many.json"
        budget = PageBudget(max_items=1, max_bytes=4_096)
        with pytest.raises(RecordSizeError):
            write_immutable_page(page_path, {"items": [{}, {}]}, budget=budget)
        assert not page_path.exists()


class TestFramedJournal:
    def test_encode_decode_round_trip_and_segment_rolling(self, tmp_path: Path) -> None:
        frame = encode_frame({"seq": 1, "msg": "héllo"})
        parsed = decode_frames(frame)
        assert not parsed.truncated_eof
        assert parsed.next_offset == len(frame)
        assert len(parsed.frames) == 1
        assert parsed.frames[0].payload == {"seq": 1, "msg": "héllo"}
        assert parsed.frames[0].end_offset == len(frame)

        stream_dir = tmp_path / "journal"
        # Each frame is ~65 bytes; max_segment_bytes=120 rolls after 1 frame per segment.
        journal = FramedJournal(stream_dir, max_segment_bytes=120, max_frame_bytes=4_096)
        assert journal.list_segments() == ()
        empty = journal.read_from(JournalPosition(1, 0))
        assert empty.frames == ()
        assert empty.next_offset == 0
        assert empty.truncated_eof is False

        p1 = journal.append([{"event": "a", "pad": "x" * 40}])
        p2 = journal.append([{"event": "b", "pad": "y" * 40}])
        p3 = journal.append([{"event": "c", "pad": "z" * 40}])
        assert p1.segment_seq == 1
        assert p2.segment_seq == 2
        assert p3.segment_seq == 3
        assert journal.list_segments() == (1, 2, 3)

        r1 = journal.read_from(JournalPosition(1, 0))
        assert [f.payload["event"] for f in r1.frames] == ["a"]
        assert r1.next_offset == p1.byte_offset

        # max_bytes cutting mid-frame must NOT falsely raise or report truncated_eof.
        capped = journal.read_from(JournalPosition(1, 0), max_bytes=12)
        assert capped.frames == ()
        assert capped.next_offset == 0
        assert capped.truncated_eof is False

    def test_torn_eof_header_and_payload_auto_truncated_on_append(self, tmp_path: Path) -> None:
        stream_dir = tmp_path / "journal"
        journal = FramedJournal(stream_dir, max_segment_bytes=64_000, max_frame_bytes=4_096)
        pos1 = journal.append([{"n": 1}, {"n": 2}])
        seg_path = stream_dir / "00000001.jsonl"
        original_bytes = seg_path.read_bytes()

        # Torn length header at EOF
        seg_path.write_bytes(original_bytes + b"42")
        torn_header = journal.read_from(JournalPosition(1, 0))
        assert torn_header.truncated_eof is True
        assert torn_header.next_offset == pos1.byte_offset
        assert [f.payload for f in torn_header.frames] == [{"n": 1}, {"n": 2}]

        pos2 = journal.append([{"n": 3}])
        assert pos2.segment_seq == 1
        after_header_fix = journal.read_from(JournalPosition(1, 0))
        assert after_header_fix.truncated_eof is False
        assert [f.payload for f in after_header_fix.frames] == [{"n": 1}, {"n": 2}, {"n": 3}]

        # Torn CRC header at EOF
        good_bytes = seg_path.read_bytes()
        seg_path.write_bytes(good_bytes + b"10 abc1")
        torn_crc = journal.read_from(JournalPosition(1, 0))
        assert torn_crc.truncated_eof is True
        assert torn_crc.next_offset == pos2.byte_offset

        # Torn payload at EOF
        third_frame = encode_frame({"n": 4, "data": "abcdef"})
        seg_path.write_bytes(good_bytes + third_frame[:-4])
        torn_payload = journal.read_from(JournalPosition(1, 0))
        assert torn_payload.truncated_eof is True
        assert torn_payload.next_offset == pos2.byte_offset

        pos3 = journal.append([{"n": 5}])
        assert pos3.segment_seq == 1
        final_res = journal.read_from(JournalPosition(1, 0))
        assert final_res.truncated_eof is False
        assert [f.payload for f in final_res.frames] == [{"n": 1}, {"n": 2}, {"n": 3}, {"n": 5}]

    def test_min_committed_floor_protects_against_truncating_published_data(self, tmp_path: Path) -> None:
        stream_dir = tmp_path / "journal"
        journal = FramedJournal(stream_dir, max_segment_bytes=64_000, max_frame_bytes=4_096)
        pos = journal.append([{"n": 1}])
        seg_path = stream_dir / "00000001.jsonl"
        seg_path.write_bytes(seg_path.read_bytes()[:-3])

        with pytest.raises(JournalCorruptionError):
            journal.append([{"n": 2}], min_committed_floor=pos)

    def test_min_committed_floor_rejects_missing_later_segments_and_empty_appends(self, tmp_path: Path) -> None:
        # (a) Only 00000001.jsonl with torn tail b"12 ab" + floor (2, 5) + [{}]
        torn_dir = tmp_path / "torn_floor"
        torn_dir.mkdir()
        seg1_torn = torn_dir / "00000001.jsonl"
        seg1_torn.write_bytes(b"12 ab")
        journal_torn = FramedJournal(torn_dir, max_segment_bytes=64_000, max_frame_bytes=4_096)
        with pytest.raises(JournalCorruptionError):
            journal_torn.append([{}], min_committed_floor=JournalPosition(2, 5))
        assert seg1_torn.read_bytes() == b"12 ab"
        assert journal_torn.list_segments() == (1,)

        # (b) Intact 00000001.jsonl + floor (2, 5)
        intact_dir = tmp_path / "intact_floor"
        journal_intact = FramedJournal(intact_dir, max_segment_bytes=64_000, max_frame_bytes=4_096)
        journal_intact.append([{"ok": 1}])
        seg1_intact = intact_dir / "00000001.jsonl"
        before_bytes = seg1_intact.read_bytes()
        with pytest.raises(JournalCorruptionError):
            journal_intact.append([{"ok": 2}], min_committed_floor=JournalPosition(2, 5))
        assert seg1_intact.read_bytes() == before_bytes
        assert journal_intact.list_segments() == (1,)

        # (c) Missing / empty stream dir + floor (1, 1)
        missing_dir = tmp_path / "missing_stream"
        journal_missing = FramedJournal(missing_dir)
        with pytest.raises(JournalCorruptionError):
            journal_missing.append([{"ok": 1}], min_committed_floor=JournalPosition(1, 1))
        assert not missing_dir.exists()

        empty_dir = tmp_path / "empty_stream"
        empty_dir.mkdir()
        journal_empty = FramedJournal(empty_dir)
        with pytest.raises(JournalCorruptionError):
            journal_empty.append([{"ok": 1}], min_committed_floor=JournalPosition(1, 1))
        assert journal_empty.list_segments() == ()

        # (d) Empty payloads=[] + violated floor leaves bytes untouched
        with pytest.raises(JournalCorruptionError):
            journal_intact.append([], min_committed_floor=JournalPosition(2, 5))
        assert seg1_intact.read_bytes() == before_bytes
        with pytest.raises(JournalCorruptionError):
            journal_torn.append([], min_committed_floor=JournalPosition(2, 5))
        assert seg1_torn.read_bytes() == b"12 ab"
        with pytest.raises(JournalCorruptionError):
            journal_empty.append([], min_committed_floor=JournalPosition(1, 1))
        assert journal_empty.list_segments() == ()

    def test_append_rolls_per_frame_and_rejects_oversized_single_frame(self, tmp_path: Path) -> None:
        stream_dir = tmp_path / "batch_roll"
        # Use exact 19-byte frames: {"a":1} -> len 7 -> "7 <8hex> {\"a\":1}\n" = 19 bytes.
        f_a = encode_frame({"a": 1})
        f_b = encode_frame({"a": 2})
        f_c = encode_frame({"a": 3})
        assert len(f_a) == len(f_b) == len(f_c) == 19

        journal = FramedJournal(stream_dir, max_segment_bytes=25, max_frame_bytes=4_096)
        end_pos = journal.append([{"a": 1}, {"a": 2}, {"a": 3}])
        assert end_pos == JournalPosition(3, 19)
        assert journal.list_segments() == (1, 2, 3)

        all_payloads: list[dict[str, Any]] = []
        for seq in (1, 2, 3):
            seg_file = stream_dir / f"{seq:08d}.jsonl"
            assert seg_file.stat().st_size == 19
            res = journal.read_from(JournalPosition(seq, 0))
            assert not res.truncated_eof
            all_payloads.extend(f.payload for f in res.frames)
        assert all_payloads == [{"a": 1}, {"a": 2}, {"a": 3}]

        # Single frame exceeding max_segment_bytes rejected with zero mutation.
        seg3_before = (stream_dir / "00000003.jsonl").read_bytes()
        with pytest.raises(RecordSizeError):
            journal.append([{"too_big": "x" * 40}])
        assert journal.list_segments() == (1, 2, 3)
        assert (stream_dir / "00000003.jsonl").read_bytes() == seg3_before

    def test_decode_frames_bounds_oversized_decimal_header(self) -> None:
        huge_header = b"9" * 5000 + b" 00000000 {}\n"
        with pytest.raises(JournalCorruptionError):
            decode_frames(huge_header, max_frame_bytes=4_096)
        with pytest.raises(JournalCorruptionError):
            decode_frames(b"9" * 5000, max_frame_bytes=4_096)

    def test_mid_stream_bit_flip_in_payload_and_crc_raises_corruption(self, tmp_path: Path) -> None:
        f1 = bytearray(encode_frame({"i": 1, "msg": "alpha"}))
        f2 = encode_frame({"i": 2, "msg": "beta"})

        # Flip 1 bit in mid-stream payload
        corrupt_payload = bytearray(f1 + f2)
        payload_idx = bytes(f1).index(b"alpha")
        corrupt_payload[payload_idx] ^= 0x01
        with pytest.raises(JournalCorruptionError):
            decode_frames(bytes(corrupt_payload))

        # Flip 1 bit in CRC32 hex field (replace valid hex char with different valid hex char)
        corrupt_crc = bytearray(f1 + f2)
        crc_start = bytes(f1).index(b" ") + 1
        corrupt_crc[crc_start] = ord("0") if corrupt_crc[crc_start] != ord("0") else ord("1")
        with pytest.raises(JournalCorruptionError):
            decode_frames(bytes(corrupt_crc))

        # Flip 1 bit in trailing newline/complete frame
        corrupt_frame = bytearray(f1)
        crc = f"{zlib.crc32(b'{}') & 0xFFFFFFFF:08x}"
        bad_len = f"9999999 {crc} {{}}\n".encode("ascii")
        with pytest.raises(JournalCorruptionError):
            decode_frames(bad_len, max_frame_bytes=128)
        corrupt_frame[-1] = ord("X")
        with pytest.raises(JournalCorruptionError):
            decode_frames(bytes(corrupt_frame))

        # Mid-stream truncated line followed by valid frame
        with pytest.raises(JournalCorruptionError):
            decode_frames(bytes(f1[:-4]) + f2)

    def test_required_lock_prune_and_guards(self, tmp_path: Path) -> None:
        stream_dir = tmp_path / "journal"
        lock_path = ensure_lock_file(tmp_path / "locks" / "journal.lock")
        key = LockKey("shared", 95, lock_path)
        hierarchy = LockHierarchy()
        journal = FramedJournal(stream_dir, max_segment_bytes=120, max_frame_bytes=4_096)

        with pytest.raises(LockOrderViolationError):
            journal.append([{"x": "a" * 40}], required_lock=key)

        with hierarchy.exclusive(key):
            journal.append([{"x": "a" * 40}], required_lock=key)
            journal.append([{"x": "b" * 40}], required_lock=key)
            journal.append([{"x": "c" * 40}], required_lock=key)

        assert journal.list_segments() == (1, 2, 3)

        with pytest.raises(LockOrderViolationError):
            journal.prune_segments_below(3, required_lock=key)

        with hierarchy.exclusive(key):
            deleted = journal.prune_segments_below(3, required_lock=key)
        assert deleted == 2
        assert journal.list_segments() == (3,)

        with read_only_guard("test_ro"):
            with pytest.raises(ReadOnlyViolationError):
                journal.append([{"x": "ro"}])

        with fenced_mutations(
            MutationFence(stream_dir, before_write=lambda: (_ for _ in ()).throw(MutationFenceError("fenced")))
        ):
            with pytest.raises(MutationFenceError):
                journal.append([{"x": "fenced"}])

        with forbid_root_io_guard([stream_dir], reason="blocked_journal"):
            with pytest.raises(IoBoundaryViolationError):
                journal.list_segments()
            with pytest.raises(IoBoundaryViolationError):
                journal.read_from(JournalPosition(3, 0))
            with pytest.raises(IoBoundaryViolationError):
                journal.append([{"x": "blocked"}])

    def test_list_segments_rejects_symlink_segment(self, tmp_path: Path) -> None:
        stream_dir = tmp_path / "journal"
        stream_dir.mkdir()
        target = tmp_path / "outside.jsonl"
        target.write_bytes(encode_frame({"k": "v"}))
        os.symlink(target, stream_dir / "00000001.jsonl")

        journal = FramedJournal(stream_dir)
        with pytest.raises(SymlinkRejectedError):
            journal.list_segments()


class TestDirectoryScannerAndPathHelpers:
    def test_directory_scanner_multipage_and_lex_page(self, tmp_path: Path) -> None:
        scan_dir = tmp_path / "entries"
        scan_dir.mkdir()
        for name in ["e.json", "a.json", "c.json", "b.json", "d.json", "ignore.txt"]:
            (scan_dir / name).write_text("{}", encoding="utf-8")

        stamp = directory_stamp(scan_dir)
        st = os.stat(scan_dir)
        assert (stamp.dev, stamp.ino, stamp.ctime_ns) == (st.st_dev, st.st_ino, st.st_ctime_ns)

        collected: list[str] = []
        with DirectoryScanner(scan_dir, suffix=".json") as scanner:
            while True:
                page = scanner.take(2)
                collected.extend(p.name for p in page.paths)
                if page.is_complete:
                    break
        assert sorted(collected) == ["a.json", "b.json", "c.json", "d.json", "e.json"]

        p1 = scan_directory_lex_page(scan_dir, limit=2, suffix=".json")
        assert p1.names == ("a.json", "b.json")
        assert p1.has_more is True
        assert p1.next_cursor == "b.json"
        assert p1.stamp == stamp

        p2 = scan_directory_lex_page(scan_dir, after_name=p1.next_cursor, limit=2, suffix=".json")
        assert p2.names == ("c.json", "d.json")
        assert p2.has_more is True
        assert p2.next_cursor == "d.json"

        p3 = scan_directory_lex_page(scan_dir, after_name=p2.next_cursor, limit=2, suffix=".json")
        assert p3.names == ("e.json",)
        assert p3.has_more is False
        assert p3.next_cursor is None

    def test_scanner_and_lex_page_reject_symlink_entries(self, tmp_path: Path) -> None:
        scan_dir = tmp_path / "with_link"
        scan_dir.mkdir()
        outside = tmp_path / "outside.json"
        outside.write_text("{}", encoding="utf-8")
        os.symlink(outside, scan_dir / "bad.json")

        with DirectoryScanner(scan_dir, suffix=".json") as scanner:
            with pytest.raises(SymlinkRejectedError):
                scanner.take(10)

        with pytest.raises(SymlinkRejectedError):
            scan_directory_lex_page(scan_dir, limit=10, suffix=".json")

    def test_forbid_root_io_guard_blocks_scanner_with_zero_syscalls_on_root(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        forbidden = tmp_path / "forbidden_mount"
        forbidden.mkdir()
        (forbidden / "a.json").write_text("{}", encoding="utf-8")

        stat_calls: list[Any] = []
        real_lstat = os.lstat
        real_stat = os.stat

        def spy_lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
            stat_calls.append(("lstat", os.fspath(path)))
            return real_lstat(path, *args, **kwargs)

        def spy_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
            stat_calls.append(("stat", os.fspath(path)))
            return real_stat(path, *args, **kwargs)

        monkeypatch.setattr(os, "lstat", spy_lstat)
        monkeypatch.setattr(os, "stat", spy_stat)

        with forbid_root_io_guard([forbidden], reason="no_shared_io"):
            with pytest.raises(IoBoundaryViolationError):
                DirectoryScanner(forbidden)
            with pytest.raises(IoBoundaryViolationError):
                scan_directory_lex_page(forbidden, limit=10)
            with pytest.raises(IoBoundaryViolationError):
                directory_stamp(forbidden)
            with pytest.raises(IoBoundaryViolationError):
                is_path_present(forbidden / "a.json")
            with pytest.raises(IoBoundaryViolationError):
                validate_regular_within_root(forbidden / "a.json", forbidden)

        forbidden_prefix = os.fspath(forbidden)
        assert not any(
            isinstance(p, str) and (p == forbidden_prefix or p.startswith(forbidden_prefix + "/"))
            for _, p in stat_calls
        )

    def test_is_path_present_and_validate_regular_within_root(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        sub = root / "sub"
        sub.mkdir(parents=True)
        reg = sub / "item.json"
        reg.write_text("{}", encoding="utf-8")
        outside = tmp_path / "outside.json"
        outside.write_text("{}", encoding="utf-8")
        link_file = sub / "link.json"
        os.symlink(outside, link_file)
        link_dir = root / "link_dir"
        os.symlink(tmp_path, link_dir)

        assert is_path_present(reg) is True
        assert is_path_present(sub) is True
        assert is_path_present(sub / "missing.json") is False
        assert is_path_present(reg / "child") is False
        with pytest.raises(SymlinkRejectedError):
            is_path_present(link_file)

        assert validate_regular_within_root(reg, root) is True
        assert validate_regular_within_root(sub, root) is False
        assert validate_regular_within_root(root, root) is False
        assert validate_regular_within_root(sub / "missing.json", root) is False
        assert validate_regular_within_root(outside, root) is False
        assert validate_regular_within_root(root / ".." / "outside.json", root) is False
        assert validate_regular_within_root(link_file, root) is False
        assert validate_regular_within_root(link_dir / "outside.json", root) is False

    def test_validate_regular_within_root_rejects_dotdot_symlink_and_handles_ancestor_symlink(
        self,
        tmp_path: Path,
    ) -> None:
        # Astra P0 #5 exact probe: root/f, other/root/f, alias -> other/sub
        root = tmp_path / "root"
        root.mkdir()
        (root / "f").write_text("{}", encoding="utf-8")

        other_sub = tmp_path / "other" / "sub"
        other_sub.mkdir(parents=True)
        other_root = tmp_path / "other" / "root"
        other_root.mkdir()
        (other_root / "f").write_text("{}", encoding="utf-8")

        alias = tmp_path / "alias"
        os.symlink(other_sub, alias)

        assert validate_regular_within_root(tmp_path / "alias" / ".." / "root" / "f", root) is False
        assert validate_regular_within_root(root / ".." / "root" / "f", root) is False

        # Symlinked ancestor above root: same raw spelling passes, mismatched spelling fails.
        real_parent = tmp_path / "real_parent"
        real_root = real_parent / "root"
        real_root.mkdir(parents=True)
        (real_root / "f").write_text("{}", encoding="utf-8")
        link_parent = tmp_path / "link_parent"
        os.symlink(real_parent, link_parent)

        assert validate_regular_within_root(link_parent / "root" / "f", link_parent / "root") is True
        assert validate_regular_within_root(link_parent / "root" / "f", real_root) is False
        assert validate_regular_within_root(real_root / "f", link_parent / "root") is False
