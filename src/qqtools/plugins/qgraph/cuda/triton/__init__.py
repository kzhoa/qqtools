from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor

__all__ = ["edge_node_dot", "sddmm", "segment_softmax", "segment_sum", "spmm"]


def _require_triton_fp32(*tensors: Tensor) -> None:
    from ..._ops import has_triton

    if not has_triton():
        raise RuntimeError("qgraph.cuda.triton requires Triton to be installed")
    if not torch.cuda.is_available():
        raise RuntimeError("qgraph.cuda.triton requires CUDA")
    for tensor in tensors:
        if not tensor.is_cuda:
            raise ValueError(f"qgraph.cuda.triton requires CUDA tensors, got {tensor.device}")
        if tensor.dtype is not torch.float32:
            raise ValueError(f"qgraph.cuda.triton requires torch.float32 tensors, got {tensor.dtype}")


def spmm(weight: Tensor, x: Tensor, topo) -> Tensor:
    """Strict CUDA FP32 Triton ``spmm`` (never silently falls back)."""
    from ..._ops import DEFAULT_OPS, _spmm_wrapper

    _require_triton_fp32(weight, x)
    return _spmm_wrapper(DEFAULT_OPS, weight, x, topo)


def sddmm(
    a: Tensor,
    b: Tensor,
    topo,
    *,
    num_heads: int | None = None,
) -> Tensor:
    """Strict CUDA FP32 Triton ``sddmm`` (never silently falls back)."""
    from ..._ops import DEFAULT_OPS, _sddmm_wrapper

    _require_triton_fp32(a, b)
    return _sddmm_wrapper(DEFAULT_OPS, a, b, topo, num_heads=num_heads)


def segment_sum(
    edge_feat: Tensor,
    topo=None,
    *,
    dst: Tensor | None = None,
    row_ptr: Tensor | None = None,
    num_dst: int | None = None,
) -> Tensor:
    """Strict CUDA FP32 Triton ``segment_sum`` (never silently falls back)."""
    from ..._ops import DEFAULT_OPS, _segment_sum_wrapper

    _require_triton_fp32(edge_feat)
    return _segment_sum_wrapper(DEFAULT_OPS, edge_feat, topo, dst=dst, row_ptr=row_ptr, num_dst=num_dst)


def segment_softmax(
    logits: Tensor,
    topo=None,
    *,
    dst: Tensor | None = None,
    row_ptr: Tensor | None = None,
    num_dst: int | None = None,
    edge_weight: Tensor | None = None,
    sink_logit: float | int | Tensor | None = None,
) -> Tensor:
    """Strict CUDA FP32 Triton ``segment_softmax`` (never silently falls back)."""
    from ..._ops import DEFAULT_OPS, _softmax_wrapper

    to_check: list[Tensor] = [logits]
    if isinstance(edge_weight, Tensor):
        to_check.append(edge_weight)
    if isinstance(sink_logit, Tensor):
        to_check.append(sink_logit)
    _require_triton_fp32(*to_check)
    return _softmax_wrapper(
        DEFAULT_OPS,
        logits,
        topo,
        dst=dst,
        row_ptr=row_ptr,
        num_dst=num_dst,
        edge_weight=edge_weight,
        sink_logit=sink_logit,
    )


def edge_node_dot(
    edge_basis: Tensor,
    node_feat: Tensor,
    topo,
    *,
    groups: Sequence[int],
    side: Literal["src", "dst"] = "src",
) -> Tensor:
    """Strict CUDA FP32 Triton ``edge_node_dot`` (never silently falls back)."""
    from ..._ops import DEFAULT_OPS, _edge_node_dot_wrapper

    _require_triton_fp32(edge_basis, node_feat)
    return _edge_node_dot_wrapper(DEFAULT_OPS, edge_basis, node_feat, topo, groups=groups, side=side)
