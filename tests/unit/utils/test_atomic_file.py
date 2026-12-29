"""Unit tests for qqtools.utils.atomic_file."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from qqtools.utils.atomic_file import atomic_output_file


def test_atomic_output_file_creates_and_overwrites_preserving_mode(tmp_path: Path) -> None:
    target = tmp_path / "payload.bin"
    with atomic_output_file(target) as staged, staged.open("wb") as fh:
        fh.write(b"v1")
    assert target.read_bytes() == b"v1"
    assert list(tmp_path.iterdir()) == [target]

    target.chmod(0o640)
    with atomic_output_file(target) as staged, staged.open("wb") as fh:
        fh.write(b"v2")
    assert target.read_bytes() == b"v2"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert list(tmp_path.iterdir()) == [target]


def test_atomic_output_file_follows_symlinks_and_supports_no_overwrite(tmp_path: Path) -> None:
    target = tmp_path / "real.bin"
    link = tmp_path / "current.bin"
    link.symlink_to(target)

    with atomic_output_file(link, overwrite=False) as staged, staged.open("wb") as fh:
        fh.write(b"first")
    assert link.is_symlink()
    assert target.read_bytes() == b"first"

    with pytest.raises(FileExistsError):
        with atomic_output_file(link, overwrite=False) as staged:
            staged.write_bytes(b"second")
    assert target.read_bytes() == b"first"

    target2 = tmp_path / "raced.bin"
    with pytest.raises(FileExistsError):
        with atomic_output_file(target2, overwrite=False) as staged:
            staged.write_bytes(b"loser")
            target2.write_bytes(b"winner")
    assert target2.read_bytes() == b"winner"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["current.bin", "raced.bin", "real.bin"]


def test_atomic_output_file_validates_destination_and_staged_output(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        with atomic_output_file(tmp_path / "missing_dir" / "file.bin") as staged:
            staged.write_bytes(b"should not run")
    assert not (tmp_path / "missing_dir").exists()

    directory = tmp_path / "subdir"
    directory.mkdir()
    with pytest.raises(OSError, match="Expected a regular file"):
        with atomic_output_file(directory):
            pass

    target = tmp_path / "empty.bin"
    with pytest.raises(FileNotFoundError, match="not a regular file"):
        with atomic_output_file(target):
            pass
    assert not target.exists()

    with pytest.raises(FileNotFoundError, match="not a regular file"):
        with atomic_output_file(target) as staged:
            staged.mkdir()
    assert not target.exists()

    other = tmp_path / "other.bin"
    other.write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="not a regular file"):
        with atomic_output_file(target) as staged:
            staged.symlink_to(other)
    assert not target.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["other.bin", "subdir"]


def test_atomic_output_file_rejects_unwritable_destination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "readonly.bin"
    target.write_bytes(b"keep")
    monkeypatch.setattr(os, "access", lambda path, mode: False)

    with pytest.raises(PermissionError, match="not writable"):
        with atomic_output_file(target) as staged:
            staged.write_bytes(b"new")
    assert target.read_bytes() == b"keep"


def test_atomic_output_file_preserves_destination_and_primary_error_on_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "state.bin"
    target.write_bytes(b"good")

    with pytest.raises(RuntimeError, match="partial write"):
        with atomic_output_file(target) as staged, staged.open("wb") as fh:
            fh.write(b"partial")
            raise RuntimeError("partial write")
    assert target.read_bytes() == b"good"
    assert list(tmp_path.iterdir()) == [target]

    def fail_chmod(self: Path, mode: int) -> None:
        if self.name == "payload":
            raise PermissionError("chmod boom")

    monkeypatch.setattr(Path, "chmod", fail_chmod)
    with pytest.raises(PermissionError, match="chmod boom"):
        with atomic_output_file(target) as staged:
            staged.write_bytes(b"bad")
    assert target.read_bytes() == b"good"
    assert list(tmp_path.iterdir()) == [target]


def test_atomic_output_file_cleanup_error_handling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "state.bin"
    target.write_bytes(b"good")
    real_cleanup = TemporaryDirectory.cleanup
    created_dirs: list[TemporaryDirectory[str]] = []

    def fail_cleanup(self: TemporaryDirectory[str]) -> None:
        created_dirs.append(self)
        raise OSError("cleanup boom")

    monkeypatch.setattr(TemporaryDirectory, "cleanup", fail_cleanup)
    try:
        with pytest.raises(RuntimeError, match="writer boom") as exc_info:
            with atomic_output_file(target) as staged:
                staged.write_bytes(b"partial")
                raise RuntimeError("writer boom")
        assert any("cleanup boom" in note for note in getattr(exc_info.value, "__notes__", []))
        assert target.read_bytes() == b"good"

        # Cleanup failure after successful publication does not fail the caller.
        with atomic_output_file(target) as staged:
            staged.write_bytes(b"published")
        assert target.read_bytes() == b"published"
    finally:
        monkeypatch.setattr(TemporaryDirectory, "cleanup", real_cleanup)
        for temp_dir in created_dirs:
            real_cleanup(temp_dir)
