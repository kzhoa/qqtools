"""Integration tests for ``storage.store`` durable file primitives (ST-10)."""

from __future__ import annotations

import errno
import hashlib
import inspect
import os
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp.storage import (
    AlreadyExistsError,
    AtomicReplaceError,
    CellDurabilityError,
    InvalidFileTypeError,
    RecordSizeError,
    StorageConfigurationError,
    StrictJsonCodec,
    StrictJsonError,
    SymlinkRejectedError,
)
from qqtools.plugins.qexp.storage import store as store_mod
from qqtools.plugins.qexp.storage.store import (
    DirectorySyncBatch,
    DurableStore,
    atomic_replace_advisory,
    atomic_replace_bytes,
    atomic_replace_json,
    create_if_absent_bytes,
    create_if_absent_json,
    ensure_directory,
    ensure_file_and_parent_durable,
    fsync_directory,
    observe_storage_io,
    open_directory_nofollow,
    read_bytes_limited,
    read_bytes_limited_at,
    read_json_limited,
    read_json_limited_at,
    sha256_bytes,
    unlink_if_same_inode,
)


def _assert_dir_clean(directory: Path) -> None:
    tmp_files = [entry.name for entry in directory.iterdir() if entry.name.endswith(".tmp")]
    assert tmp_files == []


def _make_private_dir(path: Path) -> Path:
    path.mkdir(mode=0o700, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def _inode_key(path: Path) -> tuple[int, int]:
    st = os.lstat(path)
    return (st.st_dev, st.st_ino)


class TestTelemetryAndDigest:
    def test_sha256_bytes(self) -> None:
        payload = b"qexp-v2-store-test"
        assert sha256_bytes(payload) == hashlib.sha256(payload).hexdigest()

    def test_observe_storage_io_nested_and_scoped(self, tmp_path: Path) -> None:
        outer_spans: list[tuple[str, int]] = []
        outer_counts: list[tuple[str, int]] = []
        inner_spans: list[tuple[str, int]] = []
        inner_counts: list[tuple[str, int]] = []

        target = tmp_path / "telemetry.bin"
        with observe_storage_io(
            on_span=lambda name, ns: outer_spans.append((name, ns)),
            on_count=lambda name, count: outer_counts.append((name, count)),
        ):
            with observe_storage_io(
                on_span=lambda name, ns: inner_spans.append((name, ns)),
                on_count=lambda name, count: inner_counts.append((name, count)),
            ):
                create_if_absent_bytes(target, b"hello")
                assert read_bytes_limited(target, max_bytes=32) == b"hello"
            after_inner_count = len(inner_counts)
            assert read_bytes_limited(target, max_bytes=32) == b"hello"
            assert len(inner_counts) == after_inner_count

        assert any(name == "store.create_if_absent" and ns >= 0 for name, ns in outer_spans)
        assert any(name == "store.read_bytes" and ns >= 0 for name, ns in inner_spans)
        assert ("store.write_bytes", 5) in inner_counts
        assert ("store.read_bytes", 5) in outer_counts
        assert len(outer_counts) > len(inner_counts)

        after_outer_spans = len(outer_spans)
        assert read_bytes_limited(target, max_bytes=32) == b"hello"
        assert len(outer_spans) == after_outer_spans


class TestDirectoryPrimitives:
    def test_open_directory_nofollow_closes_fd(self, tmp_path: Path) -> None:
        with open_directory_nofollow(tmp_path) as dir_fd:
            assert stat.S_ISDIR(os.fstat(dir_fd).st_mode)
        with pytest.raises(OSError) as exc_info:
            os.fstat(dir_fd)
        assert exc_info.value.errno == errno.EBADF

    def test_open_directory_nofollow_rejects_symlink_and_file(self, tmp_path: Path) -> None:
        real_dir = tmp_path / "real"
        real_dir.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real_dir)
        reg = tmp_path / "reg.txt"
        reg.write_bytes(b"abc")

        with pytest.raises(SymlinkRejectedError):
            with open_directory_nofollow(link):
                pass

        with pytest.raises(InvalidFileTypeError):
            with open_directory_nofollow(reg):
                pass

    def test_open_directory_nofollow_require_private(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        secret_dir = tmp_path / "secret"
        secret_dir.mkdir(mode=0o700)
        os.chmod(secret_dir, 0o700)

        with open_directory_nofollow(secret_dir, require_private=True) as dir_fd:
            assert stat.S_IMODE(os.fstat(dir_fd).st_mode) == 0o700

        os.chmod(secret_dir, 0o755)
        with pytest.raises(InvalidFileTypeError):
            with open_directory_nofollow(secret_dir, require_private=True):
                pass

        os.chmod(secret_dir, 0o700)
        monkeypatch.setattr(os, "geteuid", lambda: os.getuid() + 1000)
        with pytest.raises(InvalidFileTypeError):
            with open_directory_nofollow(secret_dir, require_private=True):
                pass

    def test_ensure_directory_modes_and_sync_parent(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        old_umask = os.umask(0o077)
        try:
            pub = ensure_directory(tmp_path / "a" / "b", mode=0o755, private=False, sync_parent=True)
            assert stat.S_IMODE(os.lstat(pub).st_mode) == 0o755
            assert stat.S_IMODE(os.lstat(pub.parent).st_mode) == 0o755
        finally:
            os.umask(old_umask)

        old_umask = os.umask(0o000)
        try:
            priv = ensure_directory(tmp_path / "priv" / "nested", private=True, sync_parent=True)
            assert stat.S_IMODE(os.lstat(priv).st_mode) == 0o700
            assert stat.S_IMODE(os.lstat(priv.parent).st_mode) == 0o700
        finally:
            os.umask(old_umask)

        os.chmod(priv, 0o755)
        with pytest.raises(InvalidFileTypeError):
            ensure_directory(priv, private=True)

        fsync_calls: list[int] = []
        real_fsync = os.fsync
        monkeypatch.setattr(os, "fsync", lambda fd: (fsync_calls.append(fd), real_fsync(fd))[1])
        ensure_directory(tmp_path / "no_sync" / "leaf", sync_parent=False)
        assert fsync_calls == []

    def test_ensure_directory_rejects_symlink_and_file_components(self, tmp_path: Path) -> None:
        real_dir = tmp_path / "real"
        real_dir.mkdir()
        link = tmp_path / "sym"
        link.symlink_to(real_dir)
        reg = tmp_path / "file"
        reg.write_bytes(b"x")

        with pytest.raises(SymlinkRejectedError):
            ensure_directory(link)
        with pytest.raises(SymlinkRejectedError):
            ensure_directory(link / "child")
        with pytest.raises(InvalidFileTypeError):
            ensure_directory(reg)
        with pytest.raises(InvalidFileTypeError):
            ensure_directory(reg / "child")

    def test_fsync_directory_callback_and_symlink_rejection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []
        real_fsync = os.fsync

        def _spy_fsync(fd: int) -> None:
            events.append("os.fsync")
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", _spy_fsync)
        fsync_directory(tmp_path, before_fsync=lambda: events.append("before"))
        assert events == ["before", "os.fsync"]

        link = tmp_path / "sym"
        link.symlink_to(tmp_path)
        with pytest.raises(SymlinkRejectedError):
            fsync_directory(link)

    def test_directory_sync_batch_dedup_exception_and_error_wrapping(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d1 = tmp_path / "d1"
        d1_sub = d1 / "sub"
        d2 = tmp_path / "d2"
        d1_sub.mkdir(parents=True)
        d2.mkdir()
        synced_inodes: list[tuple[int, int]] = []
        real_fsync = os.fsync

        def _spy_fsync(fd: int) -> None:
            st = os.fstat(fd)
            synced_inodes.append((st.st_dev, st.st_ino))
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", _spy_fsync)

        with DirectorySyncBatch() as batch:
            batch.add(d1)
            batch.add(d1 / ".")
            batch.add(d1 / "sub" / "..")
            batch.add(d2)
        assert sorted(synced_inodes) == sorted([_inode_key(d1), _inode_key(d2)])
        assert batch.flush() == 0

        synced_inodes.clear()
        with pytest.raises(RuntimeError, match="abort"):
            with DirectorySyncBatch() as batch:
                batch.add(d1)
                raise RuntimeError("abort")
        assert synced_inodes == []

        def _fail_fsync(fd: int) -> None:
            raise OSError(errno.EIO, "disk fault")

        monkeypatch.setattr(os, "fsync", _fail_fsync)
        batch = DirectorySyncBatch()
        batch.add(d1)
        with pytest.raises(AtomicReplaceError) as exc_info:
            batch.flush()
        assert exc_info.value.stage == "post_replace"
        assert exc_info.value.outcome == "durability_unknown"

    def test_ensure_directory_and_batch_do_not_collapse_across_symlinks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = tmp_path / "base"
        shared = base / "shared"
        shared_sub = shared / "sub"
        shared_sub.mkdir(parents=True)
        local_link = base / "local"
        local_link.symlink_to(shared_sub)

        with pytest.raises(SymlinkRejectedError):
            ensure_directory(local_link / ".." / "new")
        assert not (base / "new").exists()
        assert not (shared / "new").exists()

        with pytest.raises(InvalidFileTypeError):
            ensure_directory(base / "missing" / ".." / "new")
        assert not (base / "new").exists()

        synced_inodes: list[tuple[int, int]] = []
        real_fsync = os.fsync

        def _spy_fsync(fd: int) -> None:
            st = os.fstat(fd)
            synced_inodes.append((st.st_dev, st.st_ino))
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", _spy_fsync)
        with DirectorySyncBatch() as batch:
            batch.add(local_link / "..")
            batch.add(base)
        assert sorted(synced_inodes) == sorted([_inode_key(shared), _inode_key(base)])

    def test_directory_sync_batch_retains_publishing_inode_across_rename_and_reuse(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dir_a = tmp_path / "A"
        dir_old = tmp_path / "old"
        dir_a.mkdir()
        orig_inode = _inode_key(dir_a)

        synced_inodes: list[tuple[int, int]] = []
        real_fsync = os.fsync

        def _spy_fsync(fd: int) -> None:
            st = os.fstat(fd)
            if stat.S_ISDIR(st.st_mode):
                synced_inodes.append((st.st_dev, st.st_ino))
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", _spy_fsync)

        batch = DirectorySyncBatch()
        atomic_replace_bytes(dir_a / "f", b"one", dir_sync_batch=batch)
        os.rename(dir_a, dir_old)
        dir_a.mkdir()
        new_inode = _inode_key(dir_a)
        assert new_inode != orig_inode
        assert batch.flush() == 1
        assert synced_inodes == [orig_inode]

        # Two publications to two successive directories at pathname A sync BOTH distinct inodes.
        synced_inodes.clear()
        batch2 = DirectorySyncBatch()
        create_if_absent_bytes(dir_a / "g", b"first", dir_sync_batch=batch2)
        os.rename(dir_a, tmp_path / "old2")
        dir_a.mkdir()
        second_inode = _inode_key(dir_a)
        assert second_inode != new_inode
        create_if_absent_bytes(dir_a / "h", b"second", dir_sync_batch=batch2)
        assert batch2.flush() == 2
        assert sorted(synced_inodes) == sorted([new_inode, second_inode])

        # Retained descriptors are closed on exception exit.
        saved_fds: list[int] = []
        with pytest.raises(RuntimeError, match="boom"):
            with DirectorySyncBatch() as batch3:
                batch3.add(dir_a)
                saved_fds = [fd for fd, _ in batch3._entries.values()]
                assert len(saved_fds) == 1
                raise RuntimeError("boom")
        for fd in saved_fds:
            with pytest.raises(OSError) as exc_info:
                os.fstat(fd)
            assert exc_info.value.errno == errno.EBADF


class TestReadPrimitives:
    def test_read_bytes_limited_and_at_boundaries(self, tmp_path: Path) -> None:
        target = tmp_path / "data.bin"
        target.write_bytes(b"12345")
        assert read_bytes_limited(target, max_bytes=5, record_type="rec") == b"12345"

        with pytest.raises(RecordSizeError) as exc_info:
            read_bytes_limited(target, max_bytes=4, record_type="rec")
        assert exc_info.value.record_type == "rec"
        assert exc_info.value.actual_bytes == 5
        assert exc_info.value.limit_bytes == 4

        with open_directory_nofollow(tmp_path) as dir_fd:
            assert read_bytes_limited_at(dir_fd, "data.bin", max_bytes=5) == b"12345"
            for bad_name in ("", ".", "..", "sub/data.bin", "bad\x00name"):
                with pytest.raises(ValueError):
                    read_bytes_limited_at(dir_fd, bad_name, max_bytes=5)

    def test_read_rejects_symlink_fifo_dir_and_growing_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = tmp_path / "real.bin"
        real.write_bytes(b"ok")
        link = tmp_path / "link.bin"
        link.symlink_to(real)
        dangling = tmp_path / "dangling.bin"
        dangling.symlink_to(tmp_path / "missing.bin")
        fifo = tmp_path / "pipe.fifo"
        os.mkfifo(fifo)
        subdir = tmp_path / "subdir"
        subdir.mkdir()

        with pytest.raises(SymlinkRejectedError):
            read_bytes_limited(link, max_bytes=16)
        with pytest.raises(SymlinkRejectedError):
            read_bytes_limited(dangling, max_bytes=16)
        with pytest.raises(InvalidFileTypeError):
            read_bytes_limited(fifo, max_bytes=16)
        with pytest.raises(InvalidFileTypeError):
            read_bytes_limited(subdir, max_bytes=16)

        with open_directory_nofollow(tmp_path) as dir_fd:
            with pytest.raises(SymlinkRejectedError):
                read_bytes_limited_at(dir_fd, "link.bin", max_bytes=16)
            with pytest.raises(InvalidFileTypeError):
                read_bytes_limited_at(dir_fd, "pipe.fifo", max_bytes=16)
            with pytest.raises(InvalidFileTypeError):
                read_bytes_limited_at(dir_fd, "subdir", max_bytes=16)

        # Simulate file growing after fstat while reading.
        real_fstat = os.fstat
        real.write_bytes(b"1234567890")

        def _small_fstat(fd: int) -> os.stat_result:
            st = real_fstat(fd)
            return os.stat_result(
                (
                    st.st_mode,
                    st.st_ino,
                    st.st_dev,
                    st.st_nlink,
                    st.st_uid,
                    st.st_gid,
                    4,
                    st.st_atime,
                    st.st_mtime,
                    st.st_ctime,
                )
            )

        monkeypatch.setattr(os, "fstat", _small_fstat)
        with pytest.raises(RecordSizeError) as exc_info:
            read_bytes_limited(real, max_bytes=5, record_type="growing")
        assert exc_info.value.actual_bytes == 6
        assert exc_info.value.limit_bytes == 5

    def test_read_require_private_checks_mode_nlink_and_uid(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        secret = tmp_path / "secret.bin"
        secret.write_bytes(b"token")
        os.chmod(secret, 0o600)
        assert read_bytes_limited(secret, max_bytes=16, require_private=True) == b"token"

        os.chmod(secret, 0o644)
        with pytest.raises(InvalidFileTypeError):
            read_bytes_limited(secret, max_bytes=16, require_private=True)

        os.chmod(secret, 0o600)
        hardlink = tmp_path / "secret_hl.bin"
        os.link(secret, hardlink)
        with pytest.raises(InvalidFileTypeError):
            read_bytes_limited(secret, max_bytes=16, require_private=True)
        os.unlink(hardlink)

        monkeypatch.setattr(os, "geteuid", lambda: os.getuid() + 1000)
        with pytest.raises(InvalidFileTypeError):
            read_bytes_limited(secret, max_bytes=16, require_private=True)

    def test_read_json_limited_and_at(self, tmp_path: Path) -> None:
        obj_file = tmp_path / "obj.json"
        obj_file.write_bytes(b'{"flag":true,"n":1}')
        assert read_json_limited(obj_file, max_bytes=64) == {"flag": True, "n": 1}

        with open_directory_nofollow(tmp_path) as dir_fd:
            assert read_json_limited_at(dir_fd, "obj.json", max_bytes=64) == {"flag": True, "n": 1}

        dup = tmp_path / "dup.json"
        dup.write_bytes(b'{"a":1,"a":2}')
        with pytest.raises(StrictJsonError) as exc_info:
            read_json_limited(dup, max_bytes=64)
        assert exc_info.value.reason == "duplicate_key"

        arr = tmp_path / "arr.json"
        arr.write_bytes(b"[1,2,3]")
        with pytest.raises(StrictJsonError) as exc_info:
            read_json_limited(arr, max_bytes=64)
        assert exc_info.value.reason == "not_json_object"


class TestCreateIfAbsent:
    def test_zero_half_written_visibility_and_temp_cleanup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "created.bin"

        def _abort_before_link(*args, **kwargs) -> None:
            assert not target.exists()
            raise RuntimeError("simulated crash before link")

        monkeypatch.setattr(os, "link", _abort_before_link)
        with pytest.raises(RuntimeError, match="simulated crash before link"):
            create_if_absent_bytes(target, b"important-data")

        assert not target.exists()
        _assert_dir_clean(tmp_path)

    @pytest.mark.parametrize("kind", ["bytes", "json"])
    def test_create_if_absent_sigkill_before_link_zero_visibility(self, tmp_path: Path, kind: str) -> None:
        target = tmp_path / f"sigkill_{kind}.dat"
        child_code = (
            "import os, sys, time\n"
            "from pathlib import Path\n"
            "from qqtools.plugins.qexp.storage.store import create_if_absent_bytes, create_if_absent_json\n"
            "target = Path(sys.argv[1])\n"
            "kind = sys.argv[2]\n"
            "def barrier_link(*args, **kwargs):\n"
            "    assert not target.exists()\n"
            "    tmps = [p.name for p in target.parent.iterdir() if p.name.endswith('.tmp')]\n"
            "    assert len(tmps) == 1\n"
            "    sys.stdout.write('READY\\n')\n"
            "    sys.stdout.flush()\n"
            "    time.sleep(30)\n"
            "os.link = barrier_link\n"
            "if kind == 'bytes':\n"
            "    create_if_absent_bytes(target, b'important-payload')\n"
            "else:\n"
            "    create_if_absent_json(target, {'k': 'important-payload'}, max_bytes=128)\n"
        )
        env = os.environ.copy()
        src_root = str(Path(__file__).resolve().parents[4] / "src")
        env["PYTHONPATH"] = f"{src_root}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_root
        proc = subprocess.Popen(
            [sys.executable, "-c", child_code, os.fspath(target), kind],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            assert proc.stdout is not None
            ready = proc.stdout.readline().strip()
            assert ready == "READY", proc.stderr.read() if proc.stderr else ""
            proc.kill()
            proc.wait(timeout=5.0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)
        assert proc.returncode == -signal.SIGKILL
        assert not target.exists()
        assert len([p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]) == 1

    def test_handles_short_writes_and_private_mode(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        real_write = os.write
        write_calls = 0

        def _short_write(fd: int, data) -> int:
            nonlocal write_calls
            write_calls += 1
            return real_write(fd, data[:5])

        monkeypatch.setattr(os, "write", _short_write)
        payload = b"abcdefghijklmnopqrstuvwxyz"
        priv_dir = _make_private_dir(tmp_path / "priv")
        target = priv_dir / "private.bin"

        old_umask = os.umask(0o000)
        try:
            st = create_if_absent_bytes(target, payload, private=True)
        finally:
            os.umask(old_umask)

        assert write_calls > 1
        assert stat.S_IMODE(st.st_mode) == 0o600
        assert st.st_nlink == 1
        assert read_bytes_limited(target, max_bytes=128, require_private=True) == payload
        _assert_dir_clean(priv_dir)

    def test_private_publication_validates_staging_owner_nlink_and_inode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        priv_dir = _make_private_dir(tmp_path / "priv")
        bad_stage = tmp_path / "bad_stage"
        bad_stage.mkdir(mode=0o755)
        os.chmod(bad_stage, 0o755)
        bad_parent = tmp_path / "bad_parent"
        bad_parent.mkdir(mode=0o755)
        os.chmod(bad_parent, 0o755)
        sticky_stage = tmp_path / "sticky_stage"
        sticky_stage.mkdir(mode=0o700)
        os.chmod(sticky_stage, 0o1700)

        with pytest.raises(InvalidFileTypeError):
            create_if_absent_bytes(priv_dir / "sticky.bin", b"secret", staging_dir=sticky_stage, private=True)
        _assert_dir_clean(sticky_stage)
        with pytest.raises(InvalidFileTypeError):
            create_if_absent_bytes(priv_dir / "a.bin", b"secret", staging_dir=bad_stage, private=True)
        _assert_dir_clean(bad_stage)
        with pytest.raises(InvalidFileTypeError):
            create_if_absent_json(priv_dir / "a.json", {"s": 1}, max_bytes=64, staging_dir=bad_stage, private=True)
        _assert_dir_clean(bad_stage)
        with pytest.raises(InvalidFileTypeError):
            create_if_absent_bytes(bad_parent / "a.bin", b"secret", private=True)
        _assert_dir_clean(bad_parent)
        with pytest.raises(InvalidFileTypeError):
            atomic_replace_bytes(bad_parent / "a.bin", b"secret", private=True)
        _assert_dir_clean(bad_parent)

        # Missing nested parents are created private (0o700).
        nested_secret = tmp_path / "missing_priv" / "nested" / "secret.bin"
        old_umask = os.umask(0o000)
        try:
            st_nested = create_if_absent_bytes(nested_secret, b"secret", private=True)
        finally:
            os.umask(old_umask)
        assert stat.S_IMODE(os.lstat(nested_secret.parent).st_mode) == 0o700
        assert stat.S_IMODE(os.lstat(nested_secret.parent.parent).st_mode) == 0o700
        assert stat.S_IMODE(st_nested.st_mode) == 0o600
        assert st_nested.st_nlink == 1

        # Wrong-owner staging directory rejected before writing.
        good_stage = _make_private_dir(tmp_path / "good_stage")
        real_geteuid = os.geteuid
        monkeypatch.setattr(os, "geteuid", lambda: real_geteuid() + 1000)
        with pytest.raises(InvalidFileTypeError):
            create_if_absent_bytes(priv_dir / "owner.bin", b"secret", staging_dir=good_stage, private=True)
        _assert_dir_clean(good_stage)
        monkeypatch.setattr(os, "geteuid", real_geteuid)

        # Extra hard link surviving temp cleanup causes InvalidFileTypeError on create_if_absent_bytes.
        real_link = os.link
        hl_target = priv_dir / "hl_create.bin"
        extra_hl = priv_dir / "hl_extra.bin"

        def _link_and_add_extra(*args, **kwargs):
            res = real_link(*args, **kwargs)
            real_link(hl_target, extra_hl)
            return res

        monkeypatch.setattr(os, "link", _link_and_add_extra)
        with pytest.raises(InvalidFileTypeError, match="st_nlink"):
            create_if_absent_bytes(hl_target, b"secret", private=True)
        monkeypatch.setattr(os, "link", real_link)
        assert os.lstat(hl_target).st_nlink == 2
        extra_hl.unlink()

        # Substituted entry after temp unlink causes InvalidFileTypeError on create_if_absent_bytes.
        real_unlink = os.unlink
        sub_target = priv_dir / "sub_create.bin"

        def _unlink_and_substitute(*args, **kwargs):
            res = real_unlink(*args, **kwargs)
            fake = priv_dir / "fake.tmp"
            fake.write_bytes(b"impostor")
            os.chmod(fake, 0o600)
            os.replace(fake, sub_target)
            return res

        monkeypatch.setattr(os, "unlink", _unlink_and_substitute)
        with pytest.raises(InvalidFileTypeError, match="inode"):
            create_if_absent_bytes(sub_target, b"secret", private=True)
        monkeypatch.setattr(os, "unlink", real_unlink)

        # Extra hard link and substituted entry fail private atomic_replace_bytes (even verify_inode=False).
        rep_target = priv_dir / "rep_priv.bin"
        rep_hl = priv_dir / "rep_extra.bin"

        def _add_hl_after_replace(step: str) -> None:
            if step == "after_replace":
                real_link(rep_target, rep_hl)

        with pytest.raises(InvalidFileTypeError, match="st_nlink"):
            atomic_replace_bytes(
                rep_target, b"secret", private=True, verify_inode=False, io_step_observer=_add_hl_after_replace
            )
        rep_hl.unlink()

        def _substitute_after_replace(step: str) -> None:
            if step == "after_replace":
                fake = priv_dir / "fake_rep.tmp"
                fake.write_bytes(b"impostor")
                os.chmod(fake, 0o600)
                os.replace(fake, rep_target)

        with pytest.raises(InvalidFileTypeError, match="inode"):
            atomic_replace_bytes(rep_target, b"secret", private=True, io_step_observer=_substitute_after_replace)

    def test_eexist_exdev_and_eloop_mapping(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        target = tmp_path / "existing.bin"
        create_if_absent_bytes(target, b"first")
        with pytest.raises(AlreadyExistsError):
            create_if_absent_bytes(target, b"second")
        assert target.read_bytes() == b"first"
        _assert_dir_clean(tmp_path)

        exdev_target = tmp_path / "exdev.bin"

        def _raise_exdev(*args, **kwargs) -> None:
            raise OSError(errno.EXDEV, "cross-device link")

        monkeypatch.setattr(os, "link", _raise_exdev)
        with pytest.raises(StorageConfigurationError):
            create_if_absent_bytes(exdev_target, b"payload")
        assert not exdev_target.exists()
        _assert_dir_clean(tmp_path)

        eloop_target = tmp_path / "eloop.bin"

        def _raise_eloop(*args, **kwargs) -> None:
            raise OSError(errno.ELOOP, "too many symlinks")

        monkeypatch.setattr(os, "link", _raise_eloop)
        with pytest.raises(SymlinkRejectedError):
            create_if_absent_bytes(eloop_target, b"payload")
        assert not eloop_target.exists()
        _assert_dir_clean(tmp_path)

    def test_create_if_absent_json_and_staging_dir_and_batch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stage = tmp_path / "stage"
        stage.mkdir()
        target = tmp_path / "nested" / "record.json"
        target.parent.mkdir()
        fsync_dir_inodes: list[tuple[int, int]] = []
        real_fsync = os.fsync

        def _spy_fsync(fd: int) -> None:
            st = os.fstat(fd)
            if stat.S_ISDIR(st.st_mode):
                fsync_dir_inodes.append((st.st_dev, st.st_ino))
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", _spy_fsync)

        with DirectorySyncBatch() as batch:
            st = create_if_absent_json(
                target,
                {"z": 1, "a": "café"},
                max_bytes=128,
                staging_dir=stage,
                dir_sync_batch=batch,
            )
            assert fsync_dir_inodes == []
        assert fsync_dir_inodes == [_inode_key(target.parent)]
        assert stat.S_ISREG(st.st_mode)
        assert target.read_bytes() == '{"a":"café","z":1}'.encode("utf-8")
        _assert_dir_clean(stage)
        _assert_dir_clean(target.parent)

        with pytest.raises(RecordSizeError):
            create_if_absent_json(tmp_path / "too_big.json", {"a": "x" * 100}, max_bytes=32)


class TestAtomicReplace:
    def test_three_stage_atomic_replace_error_classification(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "state.json"
        atomic_replace_json(target, {"v": 1})
        original = target.read_bytes()

        # Stage 1: before_replace raises OSError -> pre_replace / not_replaced
        with pytest.raises(AtomicReplaceError) as exc_info:
            atomic_replace_json(
                target,
                {"v": 2},
                before_replace=lambda _st: (_ for _ in ()).throw(OSError(errno.EACCES, "denied")),
            )
        assert exc_info.value.stage == "pre_replace"
        assert exc_info.value.outcome == "not_replaced"
        assert target.read_bytes() == original
        _assert_dir_clean(tmp_path)

        # Stage 1: observer("before_replace") raises OSError -> pre_replace / not_replaced
        def _fail_before(step: str) -> None:
            if step == "before_replace":
                raise OSError(errno.EIO, "pre-replace io")

        with pytest.raises(AtomicReplaceError) as exc_info:
            atomic_replace_bytes(target, b'{"v":2}', io_step_observer=_fail_before)
        assert exc_info.value.stage == "pre_replace"
        assert exc_info.value.outcome == "not_replaced"
        assert target.read_bytes() == original
        _assert_dir_clean(tmp_path)

        # Stage 1: non-OSError propagates raw and cleans temp
        with pytest.raises(RuntimeError, match="fence tripped"):
            atomic_replace_bytes(
                target,
                b'{"v":2}',
                before_replace=lambda _st: (_ for _ in ()).throw(RuntimeError("fence tripped")),
            )
        assert target.read_bytes() == original
        _assert_dir_clean(tmp_path)

        # Stage 2: os.replace raises OSError -> replace_unknown / replacement_unknown
        real_replace = os.replace

        def _fail_replace(*args, **kwargs) -> None:
            raise OSError(errno.ESTALE, "stale during replace")

        monkeypatch.setattr(os, "replace", _fail_replace)
        with pytest.raises(AtomicReplaceError) as exc_info:
            atomic_replace_json(target, {"v": 3})
        assert exc_info.value.stage == "replace_unknown"
        assert exc_info.value.outcome == "replacement_unknown"
        assert target.read_bytes() == original
        _assert_dir_clean(tmp_path)
        monkeypatch.setattr(os, "replace", real_replace)

        # Stage 3: observer("after_replace") raises OSError -> post_replace / durability_unknown
        def _fail_after(step: str) -> None:
            if step == "after_replace":
                raise OSError(errno.EIO, "after replace fault")

        with pytest.raises(AtomicReplaceError) as exc_info:
            atomic_replace_bytes(target, b'{"v":4}', io_step_observer=_fail_after)
        assert exc_info.value.stage == "post_replace"
        assert exc_info.value.outcome == "durability_unknown"
        assert target.read_bytes() == b'{"v":4}'

        # Stage 3: directory os.fsync raises OSError -> post_replace / durability_unknown
        real_fsync = os.fsync

        def _fail_dir_fsync(fd: int) -> None:
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError(errno.EIO, "dir fsync failed")
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", _fail_dir_fsync)
        with pytest.raises(AtomicReplaceError) as exc_info:
            atomic_replace_json(target, {"v": 5})
        assert exc_info.value.stage == "post_replace"
        assert exc_info.value.outcome == "durability_unknown"
        assert target.read_bytes() == b'{"v":5}'

    def test_atomic_replace_symlink_parent_and_observer_exception_isolation(self, tmp_path: Path) -> None:
        real_dir = tmp_path / "real_dir"
        real_dir.mkdir()
        real_file = real_dir / "state.json"
        real_file.write_bytes(b'{"v":1}')
        alias = tmp_path / "alias_dir"
        alias.symlink_to(real_dir)

        with pytest.raises(SymlinkRejectedError):
            atomic_replace_bytes(alias / "state.json", b'{"v":2}')
        assert real_file.read_bytes() == b'{"v":1}'
        _assert_dir_clean(real_dir)

        def _boom_span(name: str, ns: int) -> None:
            raise OSError(errno.EIO, f"span observer fault: {name}")

        def _boom_count(name: str, count: int) -> None:
            raise OSError(errno.EIO, f"count observer fault: {name}")

        with observe_storage_io(on_span=_boom_span, on_count=_boom_count):
            st = atomic_replace_bytes(real_file, b'{"v":2}')
            assert st is not None
            assert real_file.read_bytes() == b'{"v":2}'

            with pytest.raises(AtomicReplaceError) as exc_info:
                atomic_replace_bytes(
                    real_file,
                    b'{"v":3}',
                    io_step_observer=lambda step: (
                        (_ for _ in ()).throw(OSError(errno.EIO, "after")) if step == "after_replace" else None
                    ),
                )
            assert exc_info.value.stage == "post_replace"
            assert real_file.read_bytes() == b'{"v":3}'

    def test_parent_close_failures_classified_and_preserve_primary(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        parent_dir = tmp_path / "parent"
        parent_dir.mkdir()
        parent_inode = _inode_key(parent_dir)
        target = parent_dir / "state.bin"
        target.write_bytes(b"v0")

        real_close = os.close
        real_fstat = os.fstat
        real_replace = os.replace
        armed = True

        def _fail_final_parent_close(fd: int) -> None:
            nonlocal armed
            should_fail = False
            if armed:
                try:
                    st = real_fstat(fd)
                except OSError:
                    st = None
                if st is not None and (st.st_dev, st.st_ino) == parent_inode:
                    armed = False
                    should_fail = True
            real_close(fd)
            if should_fail:
                raise OSError(errno.EIO, "parent close fault")

        # (a) Close-only failure after publication in atomic_replace_bytes -> post_replace.
        monkeypatch.setattr(os, "close", _fail_final_parent_close)
        with pytest.raises(AtomicReplaceError) as exc_info:
            atomic_replace_bytes(
                target,
                b"v1",
                io_step_observer=lambda step: None,
            )
        assert exc_info.value.stage == "post_replace"
        assert target.read_bytes() == b"v1"

        # (b) Simultaneous os.replace EIO + parent close EIO preserves replace_unknown with note.
        def _fail_replace(*args, **kwargs) -> None:
            raise OSError(errno.EIO, "replace fault")

        armed = True
        monkeypatch.setattr(os, "replace", _fail_replace)
        with pytest.raises(AtomicReplaceError) as exc_info:
            atomic_replace_bytes(target, b"v2")
        assert exc_info.value.stage == "replace_unknown"
        assert any("parent close failed" in note for note in getattr(exc_info.value, "__notes__", ()))
        monkeypatch.setattr(os, "replace", real_replace)

        # (c) Close-only failure in ensure_file_and_parent_durable -> CellDurabilityError.
        armed = True
        with pytest.raises(CellDurabilityError, match="closing parent"):
            ensure_file_and_parent_durable(target, expected_sha256=sha256_bytes(b"v1"), max_bytes=64)
        monkeypatch.setattr(os, "close", real_close)

    def test_pretty_private_verify_inode_and_symlink_target(self, tmp_path: Path) -> None:
        priv_dir = _make_private_dir(tmp_path / "priv")
        pretty_file = priv_dir / "pretty.json"
        st = atomic_replace_json(pretty_file, {"b": 2, "a": 1}, pretty=True, private=True)
        assert st is not None
        assert stat.S_IMODE(st.st_mode) == 0o600
        assert pretty_file.read_bytes() == b'{\n  "a": 1,\n  "b": 2\n}\n'

        assert atomic_replace_bytes(pretty_file, b"raw", verify_inode=False) is None

        # Simulate concurrent replacement before post-replace lstat.
        def _concurrent_replace(step: str) -> None:
            if step == "after_replace":
                other = priv_dir / "concurrent.tmp"
                other.write_bytes(b"winner")
                os.replace(other, pretty_file)

        assert (
            atomic_replace_bytes(pretty_file, b"raw2", io_step_observer=_concurrent_replace, verify_inode=True) is None
        )
        assert pretty_file.read_bytes() == b"winner"

        # Reject symlink target without altering link or target.
        real_target = tmp_path / "real.json"
        real_target.write_bytes(b"safe")
        sym_target = tmp_path / "sym.json"
        sym_target.symlink_to(real_target)
        with pytest.raises(SymlinkRejectedError):
            atomic_replace_bytes(sym_target, b"overwrite")
        assert sym_target.is_symlink()
        assert real_target.read_bytes() == b"safe"
        _assert_dir_clean(tmp_path)
        _assert_dir_clean(priv_dir)

    def test_atomic_replace_advisory_skips_fsync(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        fsync_calls: list[int] = []
        monkeypatch.setattr(os, "fsync", lambda fd: fsync_calls.append(fd))

        target = tmp_path / "adv" / "health.json"
        atomic_replace_advisory(target, b'{"ok":true}')
        assert target.read_bytes() == b'{"ok":true}'
        assert fsync_calls == []

        link = tmp_path / "adv_link.json"
        link.symlink_to(target)
        with pytest.raises(SymlinkRejectedError):
            atomic_replace_advisory(link, b"{}")


class TestDurabilityAndUnlink:
    def test_ensure_file_and_parent_durable(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        target = tmp_path / "durable.bin"
        payload = b"durable-content"
        target.write_bytes(payload)
        digest = sha256_bytes(payload)

        fsync_dir_inodes: list[tuple[int, int]] = []
        real_fsync = os.fsync

        def _spy_fsync(fd: int) -> None:
            st = os.fstat(fd)
            if stat.S_ISDIR(st.st_mode):
                fsync_dir_inodes.append((st.st_dev, st.st_ino))
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", _spy_fsync)

        st = ensure_file_and_parent_durable(target, expected_sha256=digest, max_bytes=64)
        assert st.st_ino == os.lstat(target).st_ino
        assert fsync_dir_inodes == [_inode_key(tmp_path)]

        fsync_dir_inodes.clear()
        ensure_file_and_parent_durable(target, expected_sha256=digest, max_bytes=64, link_is_server_durable=True)
        assert fsync_dir_inodes == []

        with pytest.raises(CellDurabilityError):
            ensure_file_and_parent_durable(target, expected_sha256="0" * 64, max_bytes=64)

        with pytest.raises(CellDurabilityError):
            ensure_file_and_parent_durable(target, max_bytes=4)

        with pytest.raises(CellDurabilityError):
            ensure_file_and_parent_durable(tmp_path / "missing.bin", max_bytes=64)

        link = tmp_path / "link.bin"
        link.symlink_to(target)
        with pytest.raises(CellDurabilityError):
            ensure_file_and_parent_durable(link, max_bytes=64)

        def _fail_dir_fsync(fd: int) -> None:
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError(errno.EIO, "parent sync failed")
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", _fail_dir_fsync)
        with pytest.raises(CellDurabilityError):
            ensure_file_and_parent_durable(target, expected_sha256=digest, max_bytes=64)

    @pytest.mark.parametrize("link_is_server_durable", [False, True])
    def test_ensure_file_and_parent_durable_revalidates_after_fsync(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link_is_server_durable: bool
    ) -> None:
        target = tmp_path / "durable_swap.bin"
        payload = b"durable-content"
        target.write_bytes(payload)
        digest = sha256_bytes(payload)
        real_fsync = os.fsync

        def _swap_after_file_fsync(fd: int) -> None:
            real_fsync(fd)
            if stat.S_ISREG(os.fstat(fd).st_mode):
                replacement = tmp_path / "replacement.tmp"
                replacement.write_bytes(b"different-bytes")
                os.replace(replacement, target)

        monkeypatch.setattr(os, "fsync", _swap_after_file_fsync)
        with pytest.raises(CellDurabilityError, match="inode changed"):
            ensure_file_and_parent_durable(
                target,
                expected_sha256=digest,
                max_bytes=64,
                link_is_server_durable=link_is_server_durable,
            )

        def _unlink_after_file_fsync(fd: int) -> None:
            real_fsync(fd)
            if stat.S_ISREG(os.fstat(fd).st_mode):
                target.unlink()

        monkeypatch.setattr(os, "fsync", _unlink_after_file_fsync)
        with pytest.raises(CellDurabilityError):
            ensure_file_and_parent_durable(
                target,
                expected_sha256=digest,
                max_bytes=64,
                link_is_server_durable=link_is_server_durable,
            )

    def test_unlink_if_same_inode(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        target = tmp_path / "victim.bin"
        target.write_bytes(b"v1")
        st1 = os.lstat(target)

        replacement = tmp_path / "replacement.bin"
        replacement.write_bytes(b"v2")
        os.replace(replacement, target)
        st2 = os.lstat(target)
        assert st1.st_ino != st2.st_ino

        assert unlink_if_same_inode(target, st1.st_dev, st1.st_ino) is False
        assert target.read_bytes() == b"v2"

        fsync_calls: list[int] = []
        real_fsync = os.fsync
        monkeypatch.setattr(os, "fsync", lambda fd: (fsync_calls.append(fd), real_fsync(fd))[1])

        assert unlink_if_same_inode(target, st2.st_dev, st2.st_ino, sync_parent=True) is True
        assert not target.exists()
        assert len(fsync_calls) == 1

        target.write_bytes(b"v3")
        st3 = os.lstat(target)
        fsync_calls.clear()
        assert unlink_if_same_inode(target, st3.st_dev, st3.st_ino, sync_parent=False) is True
        assert fsync_calls == []

        assert unlink_if_same_inode(target, st3.st_dev, st3.st_ino) is False
        assert unlink_if_same_inode(tmp_path / "no_parent" / "file.bin", 1, 2) is False

    def test_unlink_if_same_inode_serializes_with_in_process_publisher(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "contested.bin"
        target.write_bytes(b"v1")
        st1 = os.lstat(target)

        entered_unlink_lstat = threading.Event()
        release_unlink_lstat = threading.Event()
        publisher_finished = threading.Event()
        real_lstat = os.lstat
        hook_active = True

        def _paused_lstat(path, *args, **kwargs):
            nonlocal hook_active
            res = real_lstat(path, *args, **kwargs)
            if hook_active and kwargs.get("dir_fd") is not None and os.fsencode(path) == b"contested.bin":
                hook_active = False
                entered_unlink_lstat.set()
                release_unlink_lstat.wait(timeout=5.0)
            return res

        monkeypatch.setattr(os, "lstat", _paused_lstat)

        unlink_result: list[bool] = []

        def _unlinker() -> None:
            unlink_result.append(unlink_if_same_inode(target, st1.st_dev, st1.st_ino))

        def _publisher() -> None:
            atomic_replace_bytes(target, b"winner")
            publisher_finished.set()

        t_unlink = threading.Thread(target=_unlinker)
        t_pub = threading.Thread(target=_publisher)
        t_unlink.start()
        assert entered_unlink_lstat.wait(timeout=5.0)
        t_pub.start()
        # Publisher must block on the per-(parent_dev, parent_ino, name) namespace lock until unlink finishes.
        time.sleep(0.05)
        assert not publisher_finished.is_set()
        release_unlink_lstat.set()
        t_unlink.join(timeout=5.0)
        t_pub.join(timeout=5.0)
        assert not t_unlink.is_alive() and not t_pub.is_alive()
        assert unlink_result == [True]
        assert publisher_finished.is_set()
        assert target.read_bytes() == b"winner"
        assert store_mod._NAMESPACE_LOCKS == {}


class TestDurableStoreFacade:
    def test_all_13_methods_and_custom_codec_depth(self, tmp_path: Path) -> None:
        store = DurableStore(codec=StrictJsonCodec(max_depth=4))
        sub = store.ensure_directory(tmp_path / "facade")
        store.fsync_directory(sub)

        raw_path = sub / "raw.bin"
        store.create_if_absent_bytes(raw_path, b"abc")
        assert store.read_bytes_limited(raw_path, max_bytes=16) == b"abc"
        with open_directory_nofollow(sub) as dir_fd:
            assert store.read_bytes_limited_at(dir_fd, "raw.bin", max_bytes=16) == b"abc"

        depth4 = {"a": {"b": {"c": {"d": 1}}}}
        depth5 = {"a": {"b": {"c": {"d": {"e": 1}}}}}
        json_path = sub / "doc.json"

        with pytest.raises(StrictJsonError) as exc_info:
            store.create_if_absent_json(json_path, depth5, max_bytes=256)
        assert exc_info.value.reason == "max_depth_exceeded"

        store.create_if_absent_json(json_path, depth4, max_bytes=256)
        assert store.read_json_limited(json_path, max_bytes=256) == depth4
        with open_directory_nofollow(sub) as dir_fd:
            assert store.read_json_limited_at(dir_fd, "doc.json", max_bytes=256) == depth4

        with pytest.raises(StrictJsonError) as exc_info:
            store.atomic_replace_json(json_path, depth5, max_bytes=256)
        assert exc_info.value.reason == "max_depth_exceeded"

        deep_file = sub / "deep.json"
        deep_file.write_bytes(b'{"a":{"b":{"c":{"d":{"e":1}}}}}')
        with pytest.raises(StrictJsonError) as exc_info:
            store.read_json_limited(deep_file, max_bytes=256)
        assert exc_info.value.reason == "max_depth_exceeded"
        with open_directory_nofollow(sub) as dir_fd:
            with pytest.raises(StrictJsonError) as exc_info:
                store.read_json_limited_at(dir_fd, "deep.json", max_bytes=256)
            assert exc_info.value.reason == "max_depth_exceeded"

        st = store.atomic_replace_bytes(raw_path, b"xyz")
        assert st is not None
        store.atomic_replace_json(json_path, depth4, max_bytes=256, pretty=True)
        store.ensure_file_and_parent_durable(raw_path, expected_sha256=sha256_bytes(b"xyz"), max_bytes=64)
        adv_path = sub / "adv.bin"
        store.atomic_replace_advisory(adv_path, b"adv")
        assert adv_path.read_bytes() == b"adv"
        assert store.unlink_if_same_inode(raw_path, st.st_dev, st.st_ino) is True

    def test_durable_store_exact_signature_parity_all_13_methods(self) -> None:
        method_names = (
            "read_bytes_limited",
            "read_bytes_limited_at",
            "read_json_limited",
            "read_json_limited_at",
            "create_if_absent_bytes",
            "create_if_absent_json",
            "atomic_replace_bytes",
            "atomic_replace_json",
            "atomic_replace_advisory",
            "unlink_if_same_inode",
            "fsync_directory",
            "ensure_directory",
            "ensure_file_and_parent_durable",
        )
        for name in method_names:
            func_sig = inspect.signature(getattr(store_mod, name))
            meth_sig = inspect.signature(getattr(DurableStore, name))
            meth_params = list(meth_sig.parameters.values())[1:]
            assert meth_sig.replace(parameters=meth_params) == func_sig, f"signature mismatch for {name}"
        assert "io_step_observer" not in inspect.signature(create_if_absent_bytes).parameters
