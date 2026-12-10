import errno
import os
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.project_io.supervision.process_watch import (
    _AuthorityQuiescenceCensus,
    _DirectoryMutationWatch,
    _InotifyMux,
)
from qqtools.plugins.qexp.agent.working_set import BindingTurn


def test_authority_censuses_share_one_inotify_instance(tmp_path: Path) -> None:
    mux = _InotifyMux()
    censuses = []
    fd = mux._fd
    assert fd is not None
    fdinfo = Path(f"/proc/self/fdinfo/{fd}")
    try:
        for index in range(150):
            directory = tmp_path / str(index)
            directory.mkdir()
            turn = BindingTurn("runtime", str(index), "generation", directory, "authority", None)
            census = _AuthorityQuiescenceCensus(turn, "epoch", mutation_watch=_DirectoryMutationWatch(mux))
            censuses.append(census)
            census.track_directory(directory)

        assert all(census.has_unchanged_directories() for census in censuses)
        assert fdinfo.read_text().count("inotify wd:") == len(censuses)

        # Draining for an unaffected census must preserve the other census's event.
        (tmp_path / "0" / "evidence.json").write_text("{}")
        assert all(census.has_unchanged_directories() for census in censuses[1:])
        assert not censuses[0].has_unchanged_directories()

        for census in censuses:
            census.close()
        assert not mux._active_watches
        assert not mux._subscribers
        assert "inotify wd:" not in fdinfo.read_text()
    finally:
        mux.close()

    with pytest.raises(OSError) as exc_info:
        os.fstat(fd)
    assert exc_info.value.errno == errno.EBADF


def test_shared_directory_watch_preserves_each_filename_filter(tmp_path: Path) -> None:
    mux = _InotifyMux()
    try:
        first = _DirectoryMutationWatch(mux)
        second = _DirectoryMutationWatch(mux)
        first.watch(tmp_path / "first")
        second.watch(tmp_path / "second")
        assert first.unchanged()
        assert second.unchanged()
        assert len(mux._subscribers) == 1

        (tmp_path / "first").mkdir()
        assert second.unchanged()
        assert not first.unchanged()
        first.close()
        assert len(mux._subscribers) == 1

        (tmp_path / "second").mkdir()
        assert not second.unchanged()
        second.close()
        assert not mux._subscribers
    finally:
        mux.close()
