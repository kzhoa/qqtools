"""Publish a completed regular file on the destination filesystem."""

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def atomic_output_file(destination: str | Path, *, overwrite: bool = True) -> Iterator[Path]:
    # Follow existing symlinks just as opening the destination for writing would.
    destination = Path(destination).resolve()
    try:
        mode = destination.stat().st_mode
    except FileNotFoundError:
        mode = None
    else:
        if not overwrite:
            raise FileExistsError(destination)
        if not stat.S_ISREG(mode):
            raise OSError(f"Expected a regular file at {destination}")
        if not os.access(destination, os.W_OK):
            raise PermissionError(f"Destination is not writable: {destination}")

    if not destination.parent.is_dir():
        raise FileNotFoundError(destination.parent)

    temp_dir = TemporaryDirectory(dir=destination.parent)
    staged = Path(temp_dir.name) / "payload"
    primary_error: BaseException | None = None
    try:
        yield staged
        if staged.is_symlink() or not staged.is_file():
            raise FileNotFoundError(f"Staged output is not a regular file: {staged}")
        if mode is not None:
            staged.chmod(stat.S_IMODE(mode) & 0o777)
        if overwrite:
            staged.replace(destination)
        else:
            # If another writer published first, leave its completed file in place.
            os.link(staged, destination)
    except BaseException as error:
        primary_error = error
        raise
    finally:
        try:
            temp_dir.cleanup()
        except Exception as cleanup_error:
            if primary_error is not None:
                primary_error.add_note(f"Temporary staging cleanup failed: {cleanup_error}")
