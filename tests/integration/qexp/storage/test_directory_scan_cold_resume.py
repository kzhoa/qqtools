"""Integration tests for ``storage.scan_directory_resumable_page`` (N06 cold-resume gate)."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from qqtools.plugins.qexp.storage import (
    DirectoryScanner,
    DirectoryStamp,
    IoBoundaryViolationError,
    ResumableDirectoryPage,
    SymlinkRejectedError,
    forbid_root_io_guard,
    scan_directory_lex_page,
    scan_directory_resumable_page,
)
from qqtools.plugins.qexp.storage import journal as journal_mod

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"


def _available_bases() -> list[tuple[str, Path]]:
    bases: list[tuple[str, Path]] = [("tmp", Path("/tmp"))]
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK | os.X_OK):
        bases.append(("dev_shm", shm))
    return bases


@pytest.fixture(params=_available_bases(), ids=lambda item: item[0])
def fs_base(request: pytest.FixtureRequest) -> Iterator[Path]:
    label, base = request.param
    with tempfile.TemporaryDirectory(prefix=f"qexp-n06-{label}-", dir=base) as td:
        yield Path(td)


def _populate_json_files(directory: Path, count: int) -> set[str]:
    names: set[str] = set()
    for i in range(count):
        name = f"task_{i:05d}.json"
        (directory / name).write_bytes(b"{}")
        names.add(name)
    return names


def _drain_resumable(
    directory: Path,
    *,
    limit: int,
    suffix: str = ".json",
    select_dirs: bool = False,
    max_entries_inspected: int | None = None,
    buffer_bytes: int = 16_384,
    max_pages: int = 5000,
) -> tuple[list[str], list[ResumableDirectoryPage]]:
    collected: list[str] = []
    pages: list[ResumableDirectoryPage] = []
    cookie: int | None = None
    seen_cookies: set[int] = set()
    stamp: DirectoryStamp | None = None

    for _step in range(max_pages):
        page = scan_directory_resumable_page(
            directory,
            limit=limit,
            resume_cookie=cookie,
            expected_stamp=stamp,
            suffix=suffix,
            select_dirs=select_dirs,
            max_entries_inspected=max_entries_inspected,
            buffer_bytes=buffer_bytes,
        )
        assert page.stamp_changed is False
        pages.append(page)
        collected.extend(p.name for p in page.paths)
        stamp = page.stamp
        if page.is_complete:
            assert page.next_cookie is None
            return collected, pages
        assert page.next_cookie is not None
        assert page.next_cookie not in seen_cookies, f"repeated continuation cookie: {page.next_cookie!r}"
        seen_cookies.add(page.next_cookie)
        cookie = page.next_cookie
    raise AssertionError(f"resumable scan exceeded max_pages={max_pages}")


@pytest.mark.parametrize("count", [0, 1, 32, 33, 2048, 2049])
def test_resumable_scan_exact_coverage_matrix(fs_base: Path, count: int) -> None:
    target = fs_base / f"dir_{count}"
    target.mkdir()
    expected = _populate_json_files(target, count)

    limit = 1 if count <= 33 else 64
    buffer_bytes = 16_384
    max_entries = max(limit, 64)
    # Worst case: every entry read consumes a full buffer_bytes syscall before hitting max_entries.
    max_bytes_per_page = buffer_bytes * max_entries
    collected, pages = _drain_resumable(
        target,
        limit=limit,
        max_entries_inspected=max_entries,
        buffer_bytes=buffer_bytes,
    )
    assert len(collected) == len(expected), f"duplicate or missing entries: got {len(collected)} vs {len(expected)}"
    assert set(collected) == expected
    assert all(p.entries_visited <= max_entries for p in pages)
    assert all(p.bytes_read <= max_bytes_per_page for p in pages)
    assert pages[-1].is_complete is True
    assert pages[-1].next_cookie is None


def test_resumable_scan_10000_entries_o1_bounded_cold_resume(fs_base: Path) -> None:
    target = fs_base / "dir_10000"
    target.mkdir()
    expected = _populate_json_files(target, 10_000)

    # Pass 1: limit=64 full coverage, verify every page is strictly bounded.
    collected_64, pages_64 = _drain_resumable(
        target,
        limit=64,
        max_entries_inspected=128,
        buffer_bytes=16_384,
    )
    assert len(collected_64) == 10_000
    assert set(collected_64) == expected
    assert all(p.entries_visited <= 128 for p in pages_64)
    assert all(p.bytes_read <= 16_384 * 2 for p in pages_64)

    # Pass 2: sample single-item cold resume (limit=1, max_entries_inspected=1) from start,
    # and advance all the way to the end using limit=64 then switch to limit=1 near entry #9,999.
    prefix_pages = pages_64[:-2]
    assert prefix_pages
    late_cookie = prefix_pages[-1].next_cookie
    late_stamp = prefix_pages[-1].stamp
    assert late_cookie is not None

    late_single = scan_directory_resumable_page(
        target,
        limit=1,
        resume_cookie=late_cookie,
        expected_stamp=late_stamp,
        max_entries_inspected=1,
        buffer_bytes=4096,
    )
    assert late_single.stamp_changed is False
    assert late_single.entries_visited <= 1
    assert late_single.bytes_read <= 4096

    # Confirm the tail resumes cleanly with zero gaps or duplicates to EOF.
    tail_names: list[str] = [p.name for p in late_single.paths]
    cookie = late_single.next_cookie
    seen_tail_cookies: set[int] = set()
    tail_steps = 0
    while not late_single.is_complete:
        tail_steps += 1
        assert tail_steps <= 500, "tail resume exceeded finite step guard"
        assert cookie is not None
        assert cookie not in seen_tail_cookies, f"repeated tail cookie: {cookie!r}"
        seen_tail_cookies.add(cookie)
        late_single = scan_directory_resumable_page(
            target,
            limit=1,
            resume_cookie=cookie,
            expected_stamp=late_stamp,
            max_entries_inspected=1,
            buffer_bytes=4096,
        )
        assert late_single.stamp_changed is False
        assert late_single.entries_visited <= 1
        assert late_single.bytes_read <= 4096
        tail_names.extend(p.name for p in late_single.paths)
        cookie = late_single.next_cookie

    prefix_names = [p.name for page in prefix_pages for p in page.paths]
    combined = prefix_names + tail_names
    assert len(combined) == 10_000
    assert set(combined) == expected


def test_resumable_scan_cross_process_cold_resume(fs_base: Path) -> None:
    target = fs_base / "dir_subprocess"
    target.mkdir()
    expected = _populate_json_files(target, 150)

    worker_code = (
        f"import json, sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(SRC_ROOT)!r}); "
        "from qqtools.plugins.qexp.storage import DirectoryStamp, scan_directory_resumable_page; "
        "state = json.loads(sys.argv[1]); "
        "stamp = DirectoryStamp(**state['stamp']) if state['stamp'] is not None else None; "
        "page = scan_directory_resumable_page("
        "    Path(state['dir']), limit=state['limit'], resume_cookie=state['cookie'], "
        "    expected_stamp=stamp, max_entries_inspected=state['max_entries'], buffer_bytes=4096"
        "); "
        "print(json.dumps({"
        "    'names': [p.name for p in page.paths],"
        "    'entries_visited': page.entries_visited,"
        "    'bytes_read': page.bytes_read,"
        "    'is_complete': page.is_complete,"
        "    'next_cookie': page.next_cookie,"
        "    'stamp': {'dev': page.stamp.dev, 'ino': page.stamp.ino, 'ctime_ns': page.stamp.ctime_ns},"
        "    'stamp_changed': page.stamp_changed,"
        "}))"
    )

    collected: list[str] = []
    cookie: int | None = None
    stamp: dict[str, int] | None = None
    steps = 0
    while True:
        steps += 1
        assert steps <= 200, "too many subprocess resume steps"
        payload = json.dumps(
            {
                "dir": str(target),
                "limit": 1 if steps <= 15 else 32,
                "cookie": cookie,
                "stamp": stamp,
                "max_entries": 1 if steps <= 15 else 64,
            }
        )
        completed = subprocess.run(
            [sys.executable, "-I", "-c", worker_code, payload],
            check=False,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stderr or completed.stdout
        result = json.loads(completed.stdout)
        assert result["stamp_changed"] is False
        assert result["bytes_read"] <= 4096 * 2
        collected.extend(result["names"])
        stamp = result["stamp"]
        if result["is_complete"]:
            assert result["next_cookie"] is None
            break
        cookie = result["next_cookie"]
        assert type(cookie) is int

    assert len(collected) == 150
    assert set(collected) == expected


def test_resumable_scan_bounds_non_matching_junk_entries(fs_base: Path) -> None:
    target = fs_base / "dir_junk"
    target.mkdir()
    for i in range(200):
        (target / f"junk_{i:04d}.tmp").write_bytes(b"x")
    expected = _populate_json_files(target, 5)

    collected, pages = _drain_resumable(
        target,
        limit=1,
        max_entries_inspected=16,
        buffer_bytes=4096,
    )
    assert len(collected) == 5
    assert set(collected) == expected
    assert all(p.entries_visited <= 16 for p in pages)
    assert len(pages) >= 13  # 207 raw entries / 16 per call


@pytest.mark.parametrize("mutation", ["create", "delete", "rename"])
def test_resumable_scan_detects_directory_mutation_via_stamp(fs_base: Path, mutation: str) -> None:
    target = fs_base / f"dir_mut_{mutation}"
    target.mkdir()
    _populate_json_files(target, 20)

    first = scan_directory_resumable_page(target, limit=1, max_entries_inspected=4, buffer_bytes=4096)
    assert first.stamp_changed is False
    assert first.is_complete is False
    assert first.next_cookie is not None

    # Ensure filesystem ctime_ns advances on coarse-granularity clocks if needed.
    time.sleep(0.005)
    if mutation == "create":
        (target / "new_entry.json").write_bytes(b"{}")
    elif mutation == "delete":
        (target / "task_00000.json").unlink()
    elif mutation == "rename":
        (target / "task_00000.json").rename(target / "renamed_00000.json")

    resumed = scan_directory_resumable_page(
        target,
        limit=1,
        resume_cookie=first.next_cookie,
        expected_stamp=first.stamp,
        max_entries_inspected=4,
        buffer_bytes=4096,
    )
    assert resumed.stamp_changed is True
    assert resumed.is_complete is False
    assert resumed.next_cookie is None
    assert resumed.paths == ()
    assert resumed.entries_visited == 0
    assert resumed.bytes_read == 0


def test_resumable_scan_rejects_symlinks_and_enforces_io_boundary(fs_base: Path) -> None:
    target = fs_base / "dir_sym"
    target.mkdir()
    outside = fs_base / "outside.json"
    outside.write_bytes(b"{}")
    os.symlink(outside, target / "bad_link.json")

    with pytest.raises(SymlinkRejectedError):
        scan_directory_resumable_page(target, limit=10)

    clean = fs_base / "dir_clean"
    clean.mkdir()
    _populate_json_files(clean, 2)
    with forbid_root_io_guard((clean,)):
        with pytest.raises(IoBoundaryViolationError):
            scan_directory_resumable_page(clean, limit=10)


def test_resumable_scan_select_dirs_and_suffix_modes(fs_base: Path) -> None:
    target = fs_base / "dir_modes"
    target.mkdir()
    (target / "sub_a.dir").mkdir()
    (target / "sub_b.dir").mkdir()
    (target / "sub_c").mkdir()
    (target / "file_a.json").write_bytes(b"{}")
    (target / "file_b.txt").write_bytes(b"hi")

    dirs_suffixed, _ = _drain_resumable(target, limit=1, select_dirs=True, suffix=".dir")
    assert set(dirs_suffixed) == {"sub_a.dir", "sub_b.dir"}

    dirs_all, _ = _drain_resumable(target, limit=1, select_dirs=True, suffix="")
    assert set(dirs_all) == {"sub_a.dir", "sub_b.dir", "sub_c"}

    files_all, _ = _drain_resumable(target, limit=1, select_dirs=False, suffix="")
    assert set(files_all) == {"file_a.json", "file_b.txt"}


def test_resumable_scan_validation_and_existing_scanners_intact(fs_base: Path) -> None:
    target = fs_base / "dir_compat"
    target.mkdir()
    expected = _populate_json_files(target, 5)

    for bad_kwargs in (
        {"limit": 0},
        {"limit": True},
        {"limit": 1, "resume_cookie": True},
        {"limit": 1, "resume_cookie": "1"},
        {"limit": 1, "max_entries_inspected": 0},
        {"limit": 1, "buffer_bytes": 100},
    ):
        with pytest.raises(ValueError):
            scan_directory_resumable_page(target, **bad_kwargs)  # type: ignore[arg-type]

    with DirectoryScanner(target, suffix=".json") as scanner:
        page = scanner.take(10)
    assert {p.name for p in page.paths} == expected

    lex_page = scan_directory_lex_page(target, limit=10, suffix=".json")
    assert set(lex_page.names) == expected


def _pack_fake_dirent(d_ino: int, d_off: int, name: bytes, *, d_reclen: int | None = None) -> bytes:
    raw_len = 19 + len(name) + 1
    aligned_len = (raw_len + 7) & ~7
    reclen = aligned_len if d_reclen is None else d_reclen
    header = struct.pack("<QqHB", d_ino, d_off, reclen, 0)
    payload = header + name + b"\x00"
    if len(payload) < reclen:
        payload += b"\x00" * (reclen - len(payload))
    return payload[: max(len(payload), reclen)] if d_reclen is None else payload


def test_resumable_scan_mid_enumeration_mutation_invalidates_terminal_page(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "dir_mid_mut"
    target.mkdir()
    (target / "task_00000.json").write_bytes(b"{}")

    orig_read = journal_mod._getdents64_read
    mutated = False

    def _mutate_before_eof(dir_fd: int, buf: ctypes.Array[ctypes.c_char], buf_size: int, path: Path) -> int:
        nonlocal mutated
        n = orig_read(dir_fd, buf, buf_size, path)
        if n == 0 and not mutated:
            mutated = True
            time.sleep(0.005)
            (target / "concurrent.json").write_bytes(b"{}")
        return n

    monkeypatch.setattr(journal_mod, "_getdents64_read", _mutate_before_eof)
    page = scan_directory_resumable_page(target, limit=10)
    assert mutated is True
    assert page.stamp_changed is True
    assert page.is_complete is False
    assert page.next_cookie is None
    assert page.paths == ()
    assert page.entries_visited >= 1
    assert page.bytes_read > 0


def test_resumable_scan_cookie_bounds_and_lseek_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "dir_cookies"
    target.mkdir()
    (target / "task_00000.json").write_bytes(b"{}")

    # Out-of-range signed 64-bit cookies fail with ValueError before opening/lseek.
    for bad_cookie in (1 << 63, -(1 << 63) - 1):
        with pytest.raises(ValueError, match="signed 64-bit"):
            scan_directory_resumable_page(target, limit=1, resume_cookie=bad_cookie)

    # Signed 64-bit boundaries pass validation and are passed explicitly to os.lseek.
    lseek_calls: list[tuple[int, int]] = []
    real_lseek = os.lseek

    def _spy_lseek(fd: int, offset: int, whence: int) -> int:
        lseek_calls.append((offset, whence))
        return 0

    monkeypatch.setattr(journal_mod.os, "lseek", _spy_lseek)
    page_zero = scan_directory_resumable_page(target, limit=10, resume_cookie=0)
    assert page_zero.is_complete is True
    assert (0, os.SEEK_SET) in lseek_calls

    lseek_calls.clear()
    scan_directory_resumable_page(target, limit=10, resume_cookie=(1 << 63) - 1)
    assert ((1 << 63) - 1, os.SEEK_SET) in lseek_calls

    lseek_calls.clear()
    scan_directory_resumable_page(target, limit=10, resume_cookie=-(1 << 63))
    assert (-(1 << 63), os.SEEK_SET) in lseek_calls

    monkeypatch.setattr(journal_mod.os, "lseek", real_lseek)

    # Zero or non-progressing continuation cookie on a non-EOF page raises EIO.
    def _fake_zero_cookie(dir_fd: int, buf: ctypes.Array[ctypes.c_char], buf_size: int, path: Path) -> int:
        rec = _pack_fake_dirent(1, 0, b"task_00000.json")
        buf.value = rec
        ctypes.memmove(buf, rec, len(rec))
        return len(rec)

    monkeypatch.setattr(journal_mod, "_getdents64_read", _fake_zero_cookie)
    with pytest.raises(OSError) as exc_zero:
        scan_directory_resumable_page(target, limit=1, max_entries_inspected=1)
    assert exc_zero.value.errno == errno.EIO

    def _fake_same_cookie(dir_fd: int, buf: ctypes.Array[ctypes.c_char], buf_size: int, path: Path) -> int:
        rec = _pack_fake_dirent(1, 42, b"task_00000.json")
        ctypes.memmove(buf, rec, len(rec))
        return len(rec)

    monkeypatch.setattr(journal_mod, "_getdents64_read", _fake_same_cookie)
    monkeypatch.setattr(journal_mod.os, "lseek", _spy_lseek)
    with pytest.raises(OSError) as exc_same:
        scan_directory_resumable_page(target, limit=1, resume_cookie=42, max_entries_inspected=1)
    assert exc_same.value.errno == errno.EIO


@pytest.mark.parametrize("bad_reclen", [0, 19, 31, 1024])
def test_resumable_scan_rejects_malformed_d_reclen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_reclen: int,
) -> None:
    target = tmp_path / "dir_bad_reclen"
    target.mkdir()

    def _fake_bad_reclen(dir_fd: int, buf: ctypes.Array[ctypes.c_char], buf_size: int, path: Path) -> int:
        rec = _pack_fake_dirent(1, 7, b"a.json", d_reclen=bad_reclen)
        ctypes.memmove(buf, rec, min(len(rec), buf_size))
        return bad_reclen if bad_reclen == 31 else len(_pack_fake_dirent(1, 7, b"a.json"))

    monkeypatch.setattr(journal_mod, "_getdents64_read", _fake_bad_reclen)
    with pytest.raises(OSError) as exc_info:
        scan_directory_resumable_page(target, limit=1, max_entries_inspected=1)
    assert exc_info.value.errno == errno.EIO


def test_resumable_scan_retries_eintr_and_checks_platform_early(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "dir_eintr"
    target.mkdir()
    (target / "task_00000.json").write_bytes(b"{}")

    # EINTR retries cleanly in _getdents64_read.
    real_loader = journal_mod._load_getdents64_syscall
    sysno, real_syscall = real_loader()
    calls = 0

    def _eintr_once_syscall(num: int, fd: int, buf: object, size: int) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            ctypes.set_errno(errno.EINTR)
            return -1
        return int(real_syscall(num, fd, buf, size))

    monkeypatch.setattr(journal_mod, "_load_getdents64_syscall", lambda: (sysno, _eintr_once_syscall))
    page = scan_directory_resumable_page(target, limit=10)
    assert calls >= 2
    assert {p.name for p in page.paths} == {"task_00000.json"}

    # Unsupported platform fails cleanly with ENOSYS before opening the directory.
    missing_dir = tmp_path / "does_not_exist"
    monkeypatch.setattr(journal_mod, "_CACHED_GETDENTS64_SYSCALL", None)
    monkeypatch.setattr(journal_mod, "_load_getdents64_syscall", real_loader)
    monkeypatch.setattr(journal_mod.sys, "platform", "darwin")
    with pytest.raises(OSError) as exc_info:
        scan_directory_resumable_page(missing_dir, limit=1)
    assert exc_info.value.errno == errno.ENOSYS
