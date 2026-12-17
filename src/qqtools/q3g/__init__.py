"""Lazy facade unifying qqtools' 3D geometric deep learning modules and sparse graph primitives."""

from __future__ import annotations

import importlib
import sys
from typing import Any

_LAZY_SUBMODULES: dict[str, str] = {
    "o3": "qqtools.o3",
    "neighbor": "qqtools.plugins.qneighbor",
}

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "RowLayout": ("qqtools.plugins.qgraph", "RowLayout"),
    "SoftmaxLayout": ("qqtools.torch.qscatter", "SoftmaxLayout"),
    "Topology": ("qqtools.plugins.qgraph", "Topology"),
    "edge_node_dot": ("qqtools.plugins.qgraph", "edge_node_dot"),
    "padded_softmax": ("qqtools.torch.qscatter", "padded_softmax"),
    "scatter": ("qqtools.torch.qscatter", "scatter"),
    "scatter_add": ("qqtools.torch.qscatter", "scatter_add"),
    "scatter_max": ("qqtools.torch.qscatter", "scatter_max"),
    "scatter_mean": ("qqtools.torch.qscatter", "scatter_mean"),
    "scatter_min": ("qqtools.torch.qscatter", "scatter_min"),
    "scatter_prod": ("qqtools.torch.qscatter", "scatter_prod"),
    "scatter_softmax": ("qqtools.torch.qscatter", "scatter_softmax"),
    "scatter_sum": ("qqtools.torch.qscatter", "scatter_sum"),
    "sddmm": ("qqtools.plugins.qgraph", "sddmm"),
    "segment_softmax": ("qqtools.plugins.qgraph", "segment_softmax"),
    "segment_sum": ("qqtools.plugins.qgraph", "segment_sum"),
    "spmm": ("qqtools.plugins.qgraph", "spmm"),
}

__all__ = [
    "o3",
    "neighbor",
    "RowLayout",
    "SoftmaxLayout",
    "Topology",
    "edge_node_dot",
    "padded_softmax",
    "scatter",
    "scatter_add",
    "scatter_max",
    "scatter_mean",
    "scatter_min",
    "scatter_prod",
    "scatter_softmax",
    "scatter_sum",
    "sddmm",
    "segment_softmax",
    "segment_sum",
    "spmm",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_SUBMODULES.get(name)
    if target is not None:
        value = importlib.import_module(target)
        setattr(sys.modules[__name__], name, value)
        return value

    export = _LAZY_EXPORTS.get(name)
    if export is not None:
        module_name, object_name = export
        value = getattr(importlib.import_module(module_name), object_name)
        setattr(sys.modules[__name__], name, value)
        return value

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
