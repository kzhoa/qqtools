"""Lazy facade unifying qqtools' 3D geometric deep learning modules (o3, neighbor, scatter)."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType

_LAZY_SUBMODULES: dict[str, str] = {
    "o3": "qqtools.o3",
    "neighbor": "qqtools.plugins.qneighbor",
    "scatter": "qqtools.torch.qscatter",
}

__all__ = ["o3", "neighbor", "scatter"]


def __getattr__(name: str) -> ModuleType:
    try:
        target = _LAZY_SUBMODULES[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None

    module = importlib.import_module(target)
    setattr(sys.modules[__name__], name, module)
    return module


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
