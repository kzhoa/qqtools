"""Physical Project directory selection for CLI inputs, including lightweight qexp use."""

from __future__ import annotations

import os
import stat
from pathlib import Path


def resolve_project_path(path: Path, *, allow_parent: bool = False) -> Path:
    """Follow directory aliases while keeping .qexp under strict storage validation."""
    from ..storage import assert_lock_stack_empty

    assert_lock_stack_empty()
    current = Path("/")
    if not allow_parent and ".." in path.parts:
        raise ValueError(f"Parent traversal '..' rejected before symlink resolution: {path}")
    for part in path.absolute().parts[1:]:
        if part == "..":
            current = current.parent
            continue
        current /= part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            # init and use allow a missing suffix, but never create the target of a dangling link.
            continue
        if stat.S_ISLNK(mode):
            if part == ".qexp":
                raise ValueError(f"Symlink rejected at Project control directory: {current}")
            current = current.resolve(strict=True)
            mode = current.stat().st_mode
        if not stat.S_ISDIR(mode):
            raise ValueError(f"Project path component is not a directory: {current}")
    if current.name != ".qexp":
        control = current / ".qexp"
        try:
            mode = control.lstat().st_mode
        except FileNotFoundError:
            return current
        if not stat.S_ISDIR(mode):
            raise ValueError(f"Expected a real Project control directory: {control}")
    return current
