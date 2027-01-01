"""Lazy exports for ``qqtools.torch``."""

from __future__ import annotations

import importlib
import sys
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "qLmdbDataset": (".qdataset", "qLmdbDataset"),
    "qLmdbDatasetBase": (".qdataset", "qLmdbDatasetBase"),
    "qSubView": (".qdataset", "qSubView"),
}

__all__ = ["qLmdbDataset", "qLmdbDatasetBase", "qSubView"]


def __getattr__(name: str) -> Any:
    export = _LAZY_EXPORTS.get(name)
    if export is not None:
        module_name, object_name = export
        value = getattr(importlib.import_module(module_name, __name__), object_name)
        setattr(sys.modules[__name__], name, value)
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
