from __future__ import annotations

__all__ = ["edge_node_dot", "sddmm", "segment_softmax", "segment_sum", "spmm"]

_EXPORT_MAP = {
    "spmm": "spmm_fallback",
    "sddmm": "sddmm_fallback",
    "segment_sum": "segment_sum_fallback",
    "segment_softmax": "segment_softmax_fallback",
    "edge_node_dot": "edge_node_dot_fallback",
}


def __getattr__(name: str):
    target = _EXPORT_MAP.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from .. import _ops

    fn = getattr(_ops, target)
    globals()[name] = fn
    return fn
