"""Current Group service readiness, certified by the identity-bound locator layout."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..group_namespace import group_directory
from . import locator


def is_group_service_active(root: Path, *, storage: Any | None = None) -> bool:
    try:
        locator.read_group_service_layout_marker(root, storage=storage)
        return True
    except (OSError, RuntimeError, TypeError, ValueError, KeyError):
        return False


def _require_empty_group_namespace(root: Path) -> None:
    with os.scandir(group_directory(root)) as entries:
        if any(entry.name != ".authority-identity" for entry in entries):
            raise RuntimeError("Group service requires an empty Group namespace for initialization.")


def validate_group_service_readiness(root: Path) -> None:
    try:
        locator.read_group_service_layout_marker(root)
    except FileNotFoundError as exc:
        raise RuntimeError("Group service activation evidence is unavailable") from exc


def initialize_empty_group_service(cfg: object) -> None:
    _require_empty_group_namespace(cfg.shared_root)
    locator.ensure_group_service_layout(cfg)
