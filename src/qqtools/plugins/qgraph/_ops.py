from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Callable, Literal

import torch
from torch import Tensor

from .fallback._edge_node import edge_basis_grad_forward_impl, edge_node_dot_forward_impl, node_aggregate_forward_impl
from .fallback._softmax import (
    _expand_sink_logit,
    softmax_std_backward_impl,
    softmax_std_forward_impl,
    softmax_weighted_forward_impl,
)
from .fallback.bilinear import sddmm_forward_impl, spmm_forward_impl, spmm_transpose_forward_impl
from .fallback.segment import segment_gather_forward_impl, segment_sum_forward_impl
from .topology import (
    RowLayout,
    Topology,
    _build_csr_ptr,
    _expand_csr_row_ids,
    _invert_permutation,
    _prepare_index_1d,
    _validate_non_negative_int,
)

try:
    from .cuda.triton._edge_node import (
        edge_basis_grad_triton_forward,
        edge_node_dot_triton_forward,
        node_aggregate_triton_forward,
    )
    from .cuda.triton._sddmm import sddmm_triton_forward
    from .cuda.triton._segment import segment_gather_triton_forward, segment_sum_triton_forward
    from .cuda.triton._softmax import (
        softmax_std_triton_backward,
        softmax_std_triton_forward,
        softmax_weighted_triton_forward,
    )
    from .cuda.triton._spmm import spmm_transpose_triton_forward, spmm_triton_forward

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False
    spmm_triton_forward = None
    spmm_transpose_triton_forward = None
    sddmm_triton_forward = None
    segment_sum_triton_forward = None
    segment_gather_triton_forward = None
    softmax_std_triton_forward = None
    softmax_std_triton_backward = None
    softmax_weighted_triton_forward = None
    edge_node_dot_triton_forward = None
    edge_basis_grad_triton_forward = None
    node_aggregate_triton_forward = None


_MAX_GROUP_CACHE_SIZE = 128
_GROUP_TILE_BLOCK_M = 8
_GROUP_TABLE_CACHE: OrderedDict[
    tuple[tuple[int, ...], torch.device],
    tuple[Tensor, Tensor, Tensor, Tensor, Tensor, torch.cuda.Event | None],
] = OrderedDict()


def _get_group_tables(groups: tuple[int, ...], device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    key = (groups, device)
    cached = _GROUP_TABLE_CACHE.get(key)
    if cached is not None:
        m_to_group, group_offsets, tile_starts, tile_ends, tile_g, init_event = cached
        _GROUP_TABLE_CACHE.move_to_end(key)
        if device.type == "cuda":
            with torch.cuda.device(device):
                cur_stream = torch.cuda.current_stream(device)
                if init_event is not None:
                    cur_stream.wait_event(init_event)
                for tbl in (m_to_group, group_offsets, tile_starts, tile_ends, tile_g):
                    tbl.record_stream(cur_stream)
        return m_to_group, group_offsets, tile_starts, tile_ends, tile_g

    m_to_group_list: list[int] = []
    offsets_list: list[int] = [0]
    tile_starts_list: list[int] = []
    tile_ends_list: list[int] = []
    tile_g_list: list[int] = []
    acc = 0
    for g_idx, g_len in enumerate(groups):
        m_to_group_list.extend([g_idx] * g_len)
        m0 = acc
        acc += g_len
        offsets_list.append(acc)
        for s in range(m0, acc, _GROUP_TILE_BLOCK_M):
            tile_starts_list.append(s)
            tile_ends_list.append(min(s + _GROUP_TILE_BLOCK_M, acc))
            tile_g_list.append(g_idx)

    init_event: torch.cuda.Event | None = None
    with torch.inference_mode(False), torch.no_grad():
        if device.type == "cuda":
            with torch.cuda.device(device):
                cur_stream = torch.cuda.current_stream(device)
                m_to_group = torch.tensor(m_to_group_list, dtype=torch.int64, device=device)
                group_offsets = torch.tensor(offsets_list, dtype=torch.int64, device=device)
                tile_starts = torch.tensor(tile_starts_list, dtype=torch.int64, device=device)
                tile_ends = torch.tensor(tile_ends_list, dtype=torch.int64, device=device)
                tile_g = torch.tensor(tile_g_list, dtype=torch.int64, device=device)
                init_event = torch.cuda.Event()
                init_event.record(cur_stream)
                for tbl in (m_to_group, group_offsets, tile_starts, tile_ends, tile_g):
                    tbl.record_stream(cur_stream)
        else:
            m_to_group = torch.tensor(m_to_group_list, dtype=torch.int64, device=device)
            group_offsets = torch.tensor(offsets_list, dtype=torch.int64, device=device)
            tile_starts = torch.tensor(tile_starts_list, dtype=torch.int64, device=device)
            tile_ends = torch.tensor(tile_ends_list, dtype=torch.int64, device=device)
            tile_g = torch.tensor(tile_g_list, dtype=torch.int64, device=device)

    _GROUP_TABLE_CACHE[key] = (
        m_to_group,
        group_offsets,
        tile_starts,
        tile_ends,
        tile_g,
        init_event,
    )
    if len(_GROUP_TABLE_CACHE) > _MAX_GROUP_CACHE_SIZE:
        _GROUP_TABLE_CACHE.popitem(last=False)
    return m_to_group, group_offsets, tile_starts, tile_ends, tile_g


@torch.library.custom_op("qgraph::group_tables", mutates_args=())
def _group_tables_op(groups: Sequence[int], device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    return _get_group_tables(tuple(int(g) for g in groups), device)


@_group_tables_op.register_fake
def _group_tables_fake(groups: Sequence[int], device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    m_sum = sum(groups)
    n_tiles = sum((g + _GROUP_TILE_BLOCK_M - 1) // _GROUP_TILE_BLOCK_M for g in groups)
    return (
        torch.empty((m_sum,), dtype=torch.int64, device=device),
        torch.empty((len(groups) + 1,), dtype=torch.int64, device=device),
        torch.empty((n_tiles,), dtype=torch.int64, device=device),
        torch.empty((n_tiles,), dtype=torch.int64, device=device),
        torch.empty((n_tiles,), dtype=torch.int64, device=device),
    )


def has_triton() -> bool:
    return _HAS_TRITON


def _require_transpose_in_backward(op_name: str, col_ptr: Tensor | None) -> None:
    if col_ptr is None:
        raise RuntimeError(f"{op_name} backward requires transpose CSR (Topology(..., build_transpose=True))")


@dataclass(frozen=True)
class _OpFamily:
    spmm: Callable[..., Tensor]
    spmm_transpose: Callable[..., Tensor]
    sddmm: Callable[..., Tensor]
    segment_sum: Callable[..., Tensor]
    segment_gather: Callable[..., Tensor]
    softmax_std: Callable[..., Tensor]
    softmax_std_bwd: Callable[..., Tensor]
    softmax_weighted: Callable[..., tuple[Tensor, Tensor, Tensor, Tensor]]
    edge_node_dot: Callable[..., Tensor]
    edge_basis_grad: Callable[..., Tensor]
    node_aggregate: Callable[..., Tensor]


def _register_op_family(namespace: str, *, allow_triton_cuda: bool) -> _OpFamily:
    # ------------------------------------------------------------------
    # 1. spmm
    # ------------------------------------------------------------------
    @torch.library.custom_op(f"{namespace}::spmm", mutates_args=())
    def _spmm(
        weight: Tensor,
        x: Tensor,
        edge_dst: Tensor,
        edge_src: Tensor,
        row_ptr: Tensor,
        col_dst: Tensor | None,
        col_edge: Tensor | None,
        col_ptr: Tensor | None,
    ) -> Tensor:
        return spmm_forward_impl(weight, x, edge_src, row_ptr)

    @_spmm.register_kernel("cuda")
    def _spmm_cuda(
        weight: Tensor,
        x: Tensor,
        edge_dst: Tensor,
        edge_src: Tensor,
        row_ptr: Tensor,
        col_dst: Tensor | None,
        col_edge: Tensor | None,
        col_ptr: Tensor | None,
    ) -> Tensor:
        if allow_triton_cuda and _HAS_TRITON and x.dtype is torch.float32:
            return spmm_triton_forward(weight, x, edge_src, row_ptr)
        return spmm_forward_impl(weight, x, edge_src, row_ptr)

    @_spmm.register_fake
    def _spmm_fake(
        weight: Tensor,
        x: Tensor,
        edge_dst: Tensor,
        edge_src: Tensor,
        row_ptr: Tensor,
        col_dst: Tensor | None,
        col_edge: Tensor | None,
        col_ptr: Tensor | None,
    ) -> Tensor:
        num_dst = row_ptr.shape[0] - 1
        return torch.empty((num_dst, *x.shape[1:]), dtype=x.dtype, device=x.device)

    # ------------------------------------------------------------------
    # 2. spmm_transpose
    # ------------------------------------------------------------------
    @torch.library.custom_op(f"{namespace}::spmm_transpose", mutates_args=())
    def _spmm_transpose(
        weight: Tensor,
        x: Tensor,
        edge_dst: Tensor,
        edge_src: Tensor,
        row_ptr: Tensor,
        col_dst: Tensor,
        col_edge: Tensor,
        col_ptr: Tensor,
    ) -> Tensor:
        return spmm_transpose_forward_impl(weight, x, col_dst, col_edge, col_ptr)

    @_spmm_transpose.register_kernel("cuda")
    def _spmm_transpose_cuda(
        weight: Tensor,
        x: Tensor,
        edge_dst: Tensor,
        edge_src: Tensor,
        row_ptr: Tensor,
        col_dst: Tensor,
        col_edge: Tensor,
        col_ptr: Tensor,
    ) -> Tensor:
        if allow_triton_cuda and _HAS_TRITON and x.dtype is torch.float32:
            return spmm_transpose_triton_forward(weight, x, col_dst, col_edge, col_ptr)
        return spmm_transpose_forward_impl(weight, x, col_dst, col_edge, col_ptr)

    @_spmm_transpose.register_fake
    def _spmm_transpose_fake(
        weight: Tensor,
        x: Tensor,
        edge_dst: Tensor,
        edge_src: Tensor,
        row_ptr: Tensor,
        col_dst: Tensor,
        col_edge: Tensor,
        col_ptr: Tensor,
    ) -> Tensor:
        num_src = col_ptr.shape[0] - 1
        return torch.empty((num_src, *x.shape[1:]), dtype=x.dtype, device=x.device)

    # ------------------------------------------------------------------
    # 3. sddmm
    # ------------------------------------------------------------------
    @torch.library.custom_op(f"{namespace}::sddmm", mutates_args=())
    def _sddmm(
        a: Tensor,
        b: Tensor,
        edge_dst: Tensor,
        edge_src: Tensor,
        row_ptr: Tensor,
        col_dst: Tensor | None,
        col_edge: Tensor | None,
        col_ptr: Tensor | None,
        num_heads: int,
    ) -> Tensor:
        return sddmm_forward_impl(a, b, edge_dst, edge_src, num_heads)

    @_sddmm.register_kernel("cuda")
    def _sddmm_cuda(
        a: Tensor,
        b: Tensor,
        edge_dst: Tensor,
        edge_src: Tensor,
        row_ptr: Tensor,
        col_dst: Tensor | None,
        col_edge: Tensor | None,
        col_ptr: Tensor | None,
        num_heads: int,
    ) -> Tensor:
        if allow_triton_cuda and _HAS_TRITON and a.dtype is torch.float32:
            return sddmm_triton_forward(a, b, edge_dst, edge_src, row_ptr, num_heads)
        return sddmm_forward_impl(a, b, edge_dst, edge_src, num_heads)

    @_sddmm.register_fake
    def _sddmm_fake(
        a: Tensor,
        b: Tensor,
        edge_dst: Tensor,
        edge_src: Tensor,
        row_ptr: Tensor,
        col_dst: Tensor | None,
        col_edge: Tensor | None,
        col_ptr: Tensor | None,
        num_heads: int,
    ) -> Tensor:
        num_edges = edge_dst.shape[0]
        return torch.empty((num_edges, num_heads), dtype=a.dtype, device=a.device)

    # ------------------------------------------------------------------
    # 4. segment_sum
    # ------------------------------------------------------------------
    @torch.library.custom_op(f"{namespace}::segment_sum", mutates_args=())
    def _segment_sum(
        edge_feat: Tensor,
        edge_dst: Tensor,
        row_ptr: Tensor,
    ) -> Tensor:
        return segment_sum_forward_impl(edge_feat, row_ptr)

    @_segment_sum.register_kernel("cuda")
    def _segment_sum_cuda(
        edge_feat: Tensor,
        edge_dst: Tensor,
        row_ptr: Tensor,
    ) -> Tensor:
        if allow_triton_cuda and _HAS_TRITON and edge_feat.dtype is torch.float32:
            return segment_sum_triton_forward(edge_feat, row_ptr)
        return segment_sum_forward_impl(edge_feat, row_ptr)

    @_segment_sum.register_fake
    def _segment_sum_fake(
        edge_feat: Tensor,
        edge_dst: Tensor,
        row_ptr: Tensor,
    ) -> Tensor:
        num_dst = row_ptr.shape[0] - 1
        return torch.empty((num_dst, *edge_feat.shape[1:]), dtype=edge_feat.dtype, device=edge_feat.device)

    # ------------------------------------------------------------------
    # 5. segment_gather
    # ------------------------------------------------------------------
    @torch.library.custom_op(f"{namespace}::segment_gather", mutates_args=())
    def _segment_gather(
        node_feat: Tensor,
        edge_dst: Tensor,
        row_ptr: Tensor,
    ) -> Tensor:
        return segment_gather_forward_impl(node_feat, edge_dst)

    @_segment_gather.register_kernel("cuda")
    def _segment_gather_cuda(
        node_feat: Tensor,
        edge_dst: Tensor,
        row_ptr: Tensor,
    ) -> Tensor:
        if allow_triton_cuda and _HAS_TRITON and node_feat.dtype is torch.float32:
            return segment_gather_triton_forward(node_feat, edge_dst)
        return segment_gather_forward_impl(node_feat, edge_dst)

    @_segment_gather.register_fake
    def _segment_gather_fake(
        node_feat: Tensor,
        edge_dst: Tensor,
        row_ptr: Tensor,
    ) -> Tensor:
        num_edges = edge_dst.shape[0]
        return torch.empty(
            (num_edges, *node_feat.shape[1:]),
            dtype=node_feat.dtype,
            device=node_feat.device,
        )

    # ------------------------------------------------------------------
    # 6. softmax_std & softmax_std_bwd
    # ------------------------------------------------------------------
    @torch.library.custom_op(f"{namespace}::softmax_std", mutates_args=())
    def _softmax_std(
        logits: Tensor,
        edge_dst: Tensor,
        row_ptr: Tensor,
    ) -> Tensor:
        return softmax_std_forward_impl(logits, row_ptr)

    @_softmax_std.register_kernel("cuda")
    def _softmax_std_cuda(
        logits: Tensor,
        edge_dst: Tensor,
        row_ptr: Tensor,
    ) -> Tensor:
        if allow_triton_cuda and _HAS_TRITON and logits.dtype is torch.float32:
            return softmax_std_triton_forward(logits, row_ptr)
        return softmax_std_forward_impl(logits, row_ptr)

    @_softmax_std.register_fake
    def _softmax_std_fake(
        logits: Tensor,
        edge_dst: Tensor,
        row_ptr: Tensor,
    ) -> Tensor:
        return torch.empty(logits.shape, dtype=logits.dtype, device=logits.device)

    @torch.library.custom_op(f"{namespace}::softmax_std_bwd", mutates_args=())
    def _softmax_std_bwd(
        p: Tensor,
        grad_out: Tensor,
        edge_dst: Tensor,
        row_ptr: Tensor,
    ) -> Tensor:
        return softmax_std_backward_impl(p, grad_out, row_ptr)

    @_softmax_std_bwd.register_kernel("cuda")
    def _softmax_std_bwd_cuda(
        p: Tensor,
        grad_out: Tensor,
        edge_dst: Tensor,
        row_ptr: Tensor,
    ) -> Tensor:
        if allow_triton_cuda and _HAS_TRITON and p.dtype is torch.float32:
            return softmax_std_triton_backward(p, grad_out, row_ptr)
        return softmax_std_backward_impl(p, grad_out, row_ptr)

    @_softmax_std_bwd.register_fake
    def _softmax_std_bwd_fake(
        p: Tensor,
        grad_out: Tensor,
        edge_dst: Tensor,
        row_ptr: Tensor,
    ) -> Tensor:
        return torch.empty(p.shape, dtype=p.dtype, device=p.device)

    # ------------------------------------------------------------------
    # 7. softmax_weighted (unified edge_weight / sink_logit)
    # ------------------------------------------------------------------
    @torch.library.custom_op(f"{namespace}::softmax_weighted", mutates_args=())
    def _softmax_weighted(
        logits: Tensor,
        edge_weight: Tensor | None,
        sink_logit: Tensor | None,
        edge_dst: Tensor,
        row_ptr: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return softmax_weighted_forward_impl(logits, edge_weight, sink_logit, row_ptr)

    @_softmax_weighted.register_kernel("cuda")
    def _softmax_weighted_cuda(
        logits: Tensor,
        edge_weight: Tensor | None,
        sink_logit: Tensor | None,
        edge_dst: Tensor,
        row_ptr: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if allow_triton_cuda and _HAS_TRITON and logits.dtype is torch.float32:
            return softmax_weighted_triton_forward(logits, edge_weight, sink_logit, row_ptr)
        return softmax_weighted_forward_impl(logits, edge_weight, sink_logit, row_ptr)

    @_softmax_weighted.register_fake
    def _softmax_weighted_fake(
        logits: Tensor,
        edge_weight: Tensor | None,
        sink_logit: Tensor | None,
        edge_dst: Tensor,
        row_ptr: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        num_dst = row_ptr.shape[0] - 1
        num_heads = logits.shape[1]
        p = torch.empty(logits.shape, dtype=logits.dtype, device=logits.device)
        tilde_lse = torch.empty((num_dst, num_heads), dtype=logits.dtype, device=logits.device)
        row_shift = torch.empty((num_dst, num_heads), dtype=logits.dtype, device=logits.device)
        valid_row = torch.empty((num_dst, num_heads), dtype=torch.bool, device=logits.device)
        return p, tilde_lse, row_shift, valid_row

    # ------------------------------------------------------------------
    # 8. edge_node_dot / edge_basis_grad / node_aggregate (closed 3-op)
    # ------------------------------------------------------------------
    @torch.library.custom_op(f"{namespace}::edge_node_dot", mutates_args=())
    def _edge_node_dot(
        edge_basis: Tensor,
        node_feat: Tensor,
        side_idx: Tensor,
        agg_ptr: Tensor | None,
        agg_edge: Tensor | None,
        m_to_group: Tensor,
        group_offsets: Tensor,
        tile_starts: Tensor,
        tile_ends: Tensor,
        tile_g: Tensor,
        max_group: int,
    ) -> Tensor:
        return edge_node_dot_forward_impl(edge_basis, node_feat, side_idx, group_offsets)

    @_edge_node_dot.register_kernel("cuda")
    def _edge_node_dot_cuda(
        edge_basis: Tensor,
        node_feat: Tensor,
        side_idx: Tensor,
        agg_ptr: Tensor | None,
        agg_edge: Tensor | None,
        m_to_group: Tensor,
        group_offsets: Tensor,
        tile_starts: Tensor,
        tile_ends: Tensor,
        tile_g: Tensor,
        max_group: int,
    ) -> Tensor:
        if allow_triton_cuda and _HAS_TRITON and node_feat.dtype is torch.float32:
            return edge_node_dot_triton_forward(
                edge_basis, node_feat, side_idx, agg_ptr, agg_edge, group_offsets, max_group
            )
        return edge_node_dot_forward_impl(edge_basis, node_feat, side_idx, group_offsets)

    @_edge_node_dot.register_fake
    def _edge_node_dot_fake(
        edge_basis: Tensor,
        node_feat: Tensor,
        side_idx: Tensor,
        agg_ptr: Tensor | None,
        agg_edge: Tensor | None,
        m_to_group: Tensor,
        group_offsets: Tensor,
        tile_starts: Tensor,
        tile_ends: Tensor,
        tile_g: Tensor,
        max_group: int,
    ) -> Tensor:
        num_edges = edge_basis.shape[0]
        num_groups = group_offsets.shape[0] - 1
        c_dim = node_feat.shape[2]
        return torch.empty((num_edges, num_groups, c_dim), dtype=node_feat.dtype, device=node_feat.device)

    @torch.library.custom_op(f"{namespace}::edge_basis_grad", mutates_args=())
    def _edge_basis_grad(
        grad_out: Tensor,
        node_feat: Tensor,
        side_idx: Tensor,
        agg_ptr: Tensor | None,
        agg_edge: Tensor | None,
        m_to_group: Tensor,
        group_offsets: Tensor,
        tile_starts: Tensor,
        tile_ends: Tensor,
        tile_g: Tensor,
        max_group: int,
    ) -> Tensor:
        return edge_basis_grad_forward_impl(grad_out, node_feat, side_idx, m_to_group)

    @_edge_basis_grad.register_kernel("cuda")
    def _edge_basis_grad_cuda(
        grad_out: Tensor,
        node_feat: Tensor,
        side_idx: Tensor,
        agg_ptr: Tensor | None,
        agg_edge: Tensor | None,
        m_to_group: Tensor,
        group_offsets: Tensor,
        tile_starts: Tensor,
        tile_ends: Tensor,
        tile_g: Tensor,
        max_group: int,
    ) -> Tensor:
        if allow_triton_cuda and _HAS_TRITON and node_feat.dtype is torch.float32:
            return edge_basis_grad_triton_forward(grad_out, node_feat, side_idx, m_to_group)
        return edge_basis_grad_forward_impl(grad_out, node_feat, side_idx, m_to_group)

    @_edge_basis_grad.register_fake
    def _edge_basis_grad_fake(
        grad_out: Tensor,
        node_feat: Tensor,
        side_idx: Tensor,
        agg_ptr: Tensor | None,
        agg_edge: Tensor | None,
        m_to_group: Tensor,
        group_offsets: Tensor,
        tile_starts: Tensor,
        tile_ends: Tensor,
        tile_g: Tensor,
        max_group: int,
    ) -> Tensor:
        return torch.empty(
            (grad_out.shape[0], m_to_group.shape[0]),
            dtype=node_feat.dtype,
            device=node_feat.device,
        )

    @torch.library.custom_op(f"{namespace}::node_aggregate", mutates_args=())
    def _node_aggregate(
        edge_basis: Tensor,
        grad_out: Tensor,
        side_idx: Tensor,
        agg_ptr: Tensor,
        agg_edge: Tensor | None,
        m_to_group: Tensor,
        group_offsets: Tensor,
        tile_starts: Tensor,
        tile_ends: Tensor,
        tile_g: Tensor,
        max_group: int,
    ) -> Tensor:
        return node_aggregate_forward_impl(edge_basis, grad_out, agg_ptr, agg_edge, m_to_group)

    @_node_aggregate.register_kernel("cuda")
    def _node_aggregate_cuda(
        edge_basis: Tensor,
        grad_out: Tensor,
        side_idx: Tensor,
        agg_ptr: Tensor,
        agg_edge: Tensor | None,
        m_to_group: Tensor,
        group_offsets: Tensor,
        tile_starts: Tensor,
        tile_ends: Tensor,
        tile_g: Tensor,
        max_group: int,
    ) -> Tensor:
        if allow_triton_cuda and _HAS_TRITON and grad_out.dtype is torch.float32:
            return node_aggregate_triton_forward(
                edge_basis,
                grad_out,
                agg_ptr,
                agg_edge,
                m_to_group,
                tile_starts,
                tile_ends,
                tile_g,
                max_group,
            )
        return node_aggregate_forward_impl(edge_basis, grad_out, agg_ptr, agg_edge, m_to_group)

    @_node_aggregate.register_fake
    def _node_aggregate_fake(
        edge_basis: Tensor,
        grad_out: Tensor,
        side_idx: Tensor,
        agg_ptr: Tensor,
        agg_edge: Tensor | None,
        m_to_group: Tensor,
        group_offsets: Tensor,
        tile_starts: Tensor,
        tile_ends: Tensor,
        tile_g: Tensor,
        max_group: int,
    ) -> Tensor:
        num_nodes = agg_ptr.shape[0] - 1
        return torch.empty(
            (num_nodes, m_to_group.shape[0], grad_out.shape[2]),
            dtype=grad_out.dtype,
            device=grad_out.device,
        )

    # ------------------------------------------------------------------
    # Shared closed adjoint registrations
    # Rule: unpack ctx.saved_tensors EXACTLY ONCE per backward invocation
    # (required by torch.utils.checkpoint(..., use_reentrant=False)).
    # ------------------------------------------------------------------
    def _spmm_setup(ctx, inputs, output):
        weight, x, edge_dst, edge_src, row_ptr, col_dst, col_edge, col_ptr = inputs
        ctx.save_for_backward(weight, x, edge_dst, edge_src, row_ptr, col_dst, col_edge, col_ptr)

    def _spmm_bwd(ctx, grad_out: Tensor):
        weight, x, edge_dst, edge_src, row_ptr, col_dst, col_edge, col_ptr = ctx.saved_tensors
        grad_w: Tensor | None = None
        grad_x: Tensor | None = None
        if ctx.needs_input_grad[0]:
            grad_w = _sddmm(
                grad_out,
                x,
                edge_dst,
                edge_src,
                row_ptr,
                col_dst,
                col_edge,
                col_ptr,
                weight.shape[1],
            )
        if ctx.needs_input_grad[1]:
            _require_transpose_in_backward("spmm", col_ptr)
            assert col_dst is not None and col_edge is not None and col_ptr is not None
            grad_x = _spmm_transpose(
                weight,
                grad_out,
                edge_dst,
                edge_src,
                row_ptr,
                col_dst,
                col_edge,
                col_ptr,
            )
        return grad_w, grad_x, None, None, None, None, None, None

    _spmm.register_autograd(_spmm_bwd, setup_context=_spmm_setup)

    def _spmm_transpose_setup(ctx, inputs, output):
        weight, x, edge_dst, edge_src, row_ptr, col_dst, col_edge, col_ptr = inputs
        ctx.save_for_backward(weight, x, edge_dst, edge_src, row_ptr, col_dst, col_edge, col_ptr)

    def _spmm_transpose_bwd(ctx, grad_out: Tensor):
        weight, x, edge_dst, edge_src, row_ptr, col_dst, col_edge, col_ptr = ctx.saved_tensors
        grad_w: Tensor | None = None
        grad_x: Tensor | None = None
        if ctx.needs_input_grad[0]:
            grad_w = _sddmm(
                x,
                grad_out,
                edge_dst,
                edge_src,
                row_ptr,
                col_dst,
                col_edge,
                col_ptr,
                weight.shape[1],
            )
        if ctx.needs_input_grad[1]:
            grad_x = _spmm(
                weight,
                grad_out,
                edge_dst,
                edge_src,
                row_ptr,
                col_dst,
                col_edge,
                col_ptr,
            )
        return grad_w, grad_x, None, None, None, None, None, None

    _spmm_transpose.register_autograd(_spmm_transpose_bwd, setup_context=_spmm_transpose_setup)

    def _sddmm_setup(ctx, inputs, output):
        a, b, edge_dst, edge_src, row_ptr, col_dst, col_edge, col_ptr, _num_heads = inputs
        ctx.save_for_backward(a, b, edge_dst, edge_src, row_ptr, col_dst, col_edge, col_ptr)

    def _sddmm_bwd(ctx, grad_out: Tensor):
        a, b, edge_dst, edge_src, row_ptr, col_dst, col_edge, col_ptr = ctx.saved_tensors
        grad_a: Tensor | None = None
        grad_b: Tensor | None = None
        if ctx.needs_input_grad[0]:
            grad_a = _spmm(
                grad_out,
                b,
                edge_dst,
                edge_src,
                row_ptr,
                col_dst,
                col_edge,
                col_ptr,
            )
        if ctx.needs_input_grad[1]:
            _require_transpose_in_backward("sddmm", col_ptr)
            assert col_dst is not None and col_edge is not None and col_ptr is not None
            grad_b = _spmm_transpose(
                grad_out,
                a,
                edge_dst,
                edge_src,
                row_ptr,
                col_dst,
                col_edge,
                col_ptr,
            )
        return grad_a, grad_b, None, None, None, None, None, None, None

    _sddmm.register_autograd(_sddmm_bwd, setup_context=_sddmm_setup)

    def _segment_sum_setup(ctx, inputs, output):
        _edge_feat, edge_dst, row_ptr = inputs
        ctx.save_for_backward(edge_dst, row_ptr)

    def _segment_sum_bwd(ctx, grad_out: Tensor):
        edge_dst, row_ptr = ctx.saved_tensors
        grad_edge: Tensor | None = None
        if ctx.needs_input_grad[0]:
            grad_edge = _segment_gather(grad_out, edge_dst, row_ptr)
        return grad_edge, None, None

    _segment_sum.register_autograd(_segment_sum_bwd, setup_context=_segment_sum_setup)

    def _segment_gather_setup(ctx, inputs, output):
        _node_feat, edge_dst, row_ptr = inputs
        ctx.save_for_backward(edge_dst, row_ptr)

    def _segment_gather_bwd(ctx, grad_out: Tensor):
        edge_dst, row_ptr = ctx.saved_tensors
        grad_node: Tensor | None = None
        if ctx.needs_input_grad[0]:
            grad_node = _segment_sum(grad_out, edge_dst, row_ptr)
        return grad_node, None, None

    _segment_gather.register_autograd(_segment_gather_bwd, setup_context=_segment_gather_setup)

    def _softmax_std_setup(ctx, inputs, output):
        _logits, edge_dst, row_ptr = inputs
        ctx.save_for_backward(output, edge_dst, row_ptr)

    def _softmax_std_bwd_fn(ctx, grad_out: Tensor):
        p, edge_dst, row_ptr = ctx.saved_tensors
        grad_z: Tensor | None = None
        if ctx.needs_input_grad[0]:
            grad_z = _softmax_std_bwd(p, grad_out, edge_dst, row_ptr)
        return grad_z, None, None

    _softmax_std.register_autograd(_softmax_std_bwd_fn, setup_context=_softmax_std_setup)

    def _softmax_std_bwd_setup(ctx, inputs, output):
        p, grad_out, edge_dst, row_ptr = inputs
        ctx.save_for_backward(p, grad_out, edge_dst, row_ptr)

    def _softmax_std_bwd_vjp(ctx, v: Tensor):
        p, g, edge_dst, row_ptr = ctx.saved_tensors
        grad_p: Tensor | None = None
        grad_g: Tensor | None = None
        if ctx.needs_input_grad[1]:
            grad_g = _softmax_std_bwd(p, v, edge_dst, row_ptr)
        if ctx.needs_input_grad[0]:
            s_i = _segment_sum(p * g, edge_dst, row_ptr)
            s_e = _segment_gather(s_i, edge_dst, row_ptr)
            u_i = _segment_sum(p * v, edge_dst, row_ptr)
            u_e = _segment_gather(u_i, edge_dst, row_ptr)
            grad_p = v * (g - s_e) - u_e * g
        return grad_p, grad_g, None, None

    _softmax_std_bwd.register_autograd(_softmax_std_bwd_vjp, setup_context=_softmax_std_bwd_setup)

    def _softmax_weighted_setup(ctx, inputs, output):
        logits, edge_weight, sink_logit, edge_dst, row_ptr = inputs
        p, tilde_lse, row_shift, valid_row = output
        ctx.mark_non_differentiable(row_shift, valid_row)
        ctx.save_for_backward(
            logits,
            edge_weight,
            sink_logit,
            p,
            tilde_lse,
            row_shift,
            valid_row,
            edge_dst,
            row_ptr,
        )

    def _softmax_weighted_bwd(
        ctx,
        grad_p: Tensor | None,
        grad_tilde_lse: Tensor | None,
        _grad_shift: Tensor | None,
        _grad_valid: Tensor | None,
    ):
        (
            logits,
            edge_weight,
            sink_logit,
            p,
            tilde_lse,
            row_shift,
            valid_row,
            edge_dst,
            row_ptr,
        ) = ctx.saved_tensors

        g = torch.zeros_like(p) if grad_p is None else grad_p
        if grad_tilde_lse is None:
            t_valid = torch.zeros_like(tilde_lse)
        else:
            t_valid = torch.where(valid_row, grad_tilde_lse, torch.zeros_like(tilde_lse))

        s_i = _segment_sum(p * g, edge_dst, row_ptr)

        grad_z: Tensor | None = None
        grad_c: Tensor | None = None
        grad_b: Tensor | None = None

        need_z = ctx.needs_input_grad[0]
        need_c = edge_weight is not None and ctx.needs_input_grad[1]
        if need_z or need_c:
            u_e = g - _segment_gather(s_i - t_valid, edge_dst, row_ptr)
            if need_z:
                grad_z = p * u_e
            if need_c:
                assert edge_weight is not None
                a_e = row_shift.detach().index_select(0, edge_dst)
                l_e = _segment_gather(tilde_lse, edge_dst, row_ptr)
                valid_e = valid_row.detach().index_select(0, edge_dst)
                safe_z = torch.where(valid_e, logits, torch.zeros_like(logits))
                exp_arg_q = torch.where(valid_e, (safe_z - a_e) - l_e, torch.zeros_like(p))
                q = torch.where(valid_e, torch.exp(exp_arg_q), torch.zeros_like(p))
                grad_c_full = q * u_e
                if edge_weight.ndim == 1:
                    grad_c = grad_c_full.sum(dim=1)
                elif edge_weight.shape[1] == 1:
                    grad_c = grad_c_full.sum(dim=1, keepdim=True)
                else:
                    grad_c = grad_c_full

        if sink_logit is not None and ctx.needs_input_grad[2]:
            b_full = _expand_sink_logit(sink_logit, tilde_lse.shape[0], tilde_lse.shape[1])
            s_act = b_full > float("-inf")
            safe_b = torch.where(s_act, b_full, torch.zeros_like(tilde_lse))
            exp_arg_b = torch.where(s_act, (safe_b - row_shift.detach()) - tilde_lse, torch.zeros_like(tilde_lse))
            r = torch.where(s_act, torch.exp(exp_arg_b), torch.zeros_like(tilde_lse))
            grad_b_full = r * (t_valid - s_i)
            if sink_logit.ndim == 0:
                grad_b = grad_b_full.sum()
            elif sink_logit.ndim == 1:
                grad_b = grad_b_full.sum(dim=0)
            else:
                grad_b = grad_b_full

        return grad_z, grad_c, grad_b, None, None

    _softmax_weighted.register_autograd(_softmax_weighted_bwd, setup_context=_softmax_weighted_setup)

    def _edge_node_dot_setup(ctx, inputs, output):
        (
            edge_basis,
            node_feat,
            side_idx,
            agg_ptr,
            agg_edge,
            m_to_group,
            group_offsets,
            tile_starts,
            tile_ends,
            tile_g,
            max_group,
        ) = inputs
        ctx.max_group = max_group
        ctx.save_for_backward(
            edge_basis,
            node_feat,
            side_idx,
            agg_ptr,
            agg_edge,
            m_to_group,
            group_offsets,
            tile_starts,
            tile_ends,
            tile_g,
        )

    def _edge_node_dot_bwd(ctx, grad_out: Tensor):
        (
            edge_basis,
            node_feat,
            side_idx,
            agg_ptr,
            agg_edge,
            m_to_group,
            group_offsets,
            tile_starts,
            tile_ends,
            tile_g,
        ) = ctx.saved_tensors
        max_group = ctx.max_group
        grad_b: Tensor | None = None
        grad_x: Tensor | None = None
        if ctx.needs_input_grad[0]:
            grad_b = _edge_basis_grad(
                grad_out,
                node_feat,
                side_idx,
                agg_ptr,
                agg_edge,
                m_to_group,
                group_offsets,
                tile_starts,
                tile_ends,
                tile_g,
                max_group,
            )
        if ctx.needs_input_grad[1]:
            _require_transpose_in_backward("edge_node_dot", agg_ptr)
            assert agg_ptr is not None
            grad_x = _node_aggregate(
                edge_basis,
                grad_out,
                side_idx,
                agg_ptr,
                agg_edge,
                m_to_group,
                group_offsets,
                tile_starts,
                tile_ends,
                tile_g,
                max_group,
            )
        return grad_b, grad_x, None, None, None, None, None, None, None, None, None

    _edge_node_dot.register_autograd(_edge_node_dot_bwd, setup_context=_edge_node_dot_setup)

    def _edge_basis_grad_setup(ctx, inputs, output):
        (
            grad_out,
            node_feat,
            side_idx,
            agg_ptr,
            agg_edge,
            m_to_group,
            group_offsets,
            tile_starts,
            tile_ends,
            tile_g,
            max_group,
        ) = inputs
        ctx.max_group = max_group
        ctx.save_for_backward(
            grad_out,
            node_feat,
            side_idx,
            agg_ptr,
            agg_edge,
            m_to_group,
            group_offsets,
            tile_starts,
            tile_ends,
            tile_g,
        )

    def _edge_basis_grad_bwd(ctx, grad_db: Tensor):
        (
            u,
            node_feat,
            side_idx,
            agg_ptr,
            agg_edge,
            m_to_group,
            group_offsets,
            tile_starts,
            tile_ends,
            tile_g,
        ) = ctx.saved_tensors
        max_group = ctx.max_group
        grad_u: Tensor | None = None
        grad_x: Tensor | None = None
        if ctx.needs_input_grad[0]:
            grad_u = _edge_node_dot(
                grad_db,
                node_feat,
                side_idx,
                agg_ptr,
                agg_edge,
                m_to_group,
                group_offsets,
                tile_starts,
                tile_ends,
                tile_g,
                max_group,
            )
        if ctx.needs_input_grad[1]:
            _require_transpose_in_backward("edge_basis_grad", agg_ptr)
            assert agg_ptr is not None
            grad_x = _node_aggregate(
                grad_db,
                u,
                side_idx,
                agg_ptr,
                agg_edge,
                m_to_group,
                group_offsets,
                tile_starts,
                tile_ends,
                tile_g,
                max_group,
            )
        return grad_u, grad_x, None, None, None, None, None, None, None, None, None

    _edge_basis_grad.register_autograd(_edge_basis_grad_bwd, setup_context=_edge_basis_grad_setup)

    def _node_aggregate_setup(ctx, inputs, output):
        (
            edge_basis,
            grad_out,
            side_idx,
            agg_ptr,
            agg_edge,
            m_to_group,
            group_offsets,
            tile_starts,
            tile_ends,
            tile_g,
            max_group,
        ) = inputs
        ctx.max_group = max_group
        ctx.save_for_backward(
            edge_basis,
            grad_out,
            side_idx,
            agg_ptr,
            agg_edge,
            m_to_group,
            group_offsets,
            tile_starts,
            tile_ends,
            tile_g,
        )

    def _node_aggregate_bwd(ctx, grad_dx: Tensor):
        (
            edge_basis,
            u,
            side_idx,
            agg_ptr,
            agg_edge,
            m_to_group,
            group_offsets,
            tile_starts,
            tile_ends,
            tile_g,
        ) = ctx.saved_tensors
        max_group = ctx.max_group
        grad_b: Tensor | None = None
        grad_u: Tensor | None = None
        if ctx.needs_input_grad[0]:
            grad_b = _edge_basis_grad(
                u,
                grad_dx,
                side_idx,
                agg_ptr,
                agg_edge,
                m_to_group,
                group_offsets,
                tile_starts,
                tile_ends,
                tile_g,
                max_group,
            )
        if ctx.needs_input_grad[1]:
            grad_u = _edge_node_dot(
                edge_basis,
                grad_dx,
                side_idx,
                agg_ptr,
                agg_edge,
                m_to_group,
                group_offsets,
                tile_starts,
                tile_ends,
                tile_g,
                max_group,
            )
        return grad_b, grad_u, None, None, None, None, None, None, None, None, None

    _node_aggregate.register_autograd(_node_aggregate_bwd, setup_context=_node_aggregate_setup)

    return _OpFamily(
        spmm=_spmm,
        spmm_transpose=_spmm_transpose,
        sddmm=_sddmm,
        segment_sum=_segment_sum,
        segment_gather=_segment_gather,
        softmax_std=_softmax_std,
        softmax_std_bwd=_softmax_std_bwd,
        softmax_weighted=_softmax_weighted,
        edge_node_dot=_edge_node_dot,
        edge_basis_grad=_edge_basis_grad,
        node_aggregate=_node_aggregate,
    )


DEFAULT_OPS = _register_op_family("qgraph", allow_triton_cuda=True)
FALLBACK_OPS = _register_op_family("qgraph_fallback", allow_triton_cuda=False)


# ----------------------------------------------------------------------
# Public validated wrappers parameterized by op family
# ----------------------------------------------------------------------
def _check_topology(topo: Topology) -> None:
    if not isinstance(topo, Topology):
        raise TypeError(f"topo must be a qgraph.Topology, got {type(topo).__name__}")


def _spmm_wrapper(
    family: _OpFamily,
    weight: Tensor,
    x: Tensor,
    topo: Topology,
) -> Tensor:
    _check_topology(topo)
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2-D [E, H], got shape {tuple(weight.shape)}")
    if x.ndim < 2:
        raise ValueError(f"x must have at least 2 dims [N_src, *M, H*K], got shape {tuple(x.shape)}")
    if weight.device != x.device or weight.device != topo.device:
        raise ValueError(
            f"weight, x, and topo must be on the same device, got {weight.device}, {x.device}, {topo.device}"
        )
    if weight.dtype != x.dtype:
        raise ValueError(f"weight and x must have matching dtype, got {weight.dtype} and {x.dtype}")
    torch._check(weight.shape[0] == topo.edge_dst.shape[0])
    torch._check(x.shape[0] == topo.num_src)
    num_heads = weight.shape[1]
    torch._check(num_heads > 0)
    torch._check(x.shape[-1] % num_heads == 0)
    if torch.is_grad_enabled() and x.requires_grad and topo.col_ptr is None:
        raise ValueError("spmm with x.requires_grad=True requires Topology(..., build_transpose=True)")
    return family.spmm(
        weight,
        x,
        topo.edge_dst,
        topo.edge_src,
        topo.row_ptr,
        topo.col_dst,
        topo.col_edge,
        topo.col_ptr,
    )


def _sddmm_wrapper(
    family: _OpFamily,
    a: Tensor,
    b: Tensor,
    topo: Topology,
    *,
    num_heads: int | None = None,
) -> Tensor:
    _check_topology(topo)
    if a.ndim < 2 or b.ndim != a.ndim:
        raise ValueError(f"a and b must have identical rank >= 2, got shapes {tuple(a.shape)} and {tuple(b.shape)}")
    if a.shape[1:] != b.shape[1:]:
        raise ValueError(
            f"a and b must have identical trailing shapes, got {tuple(a.shape[1:])} and {tuple(b.shape[1:])}"
        )
    if a.device != b.device or a.device != topo.device:
        raise ValueError(f"a, b, and topo must be on the same device, got {a.device}, {b.device}, {topo.device}")
    if a.dtype != b.dtype:
        raise ValueError(f"a and b must have matching dtype, got {a.dtype} and {b.dtype}")
    torch._check(a.shape[0] == topo.num_dst)
    torch._check(b.shape[0] == topo.num_src)
    if num_heads is None:
        h = a.shape[-1]
    else:
        if isinstance(num_heads, bool) or not isinstance(num_heads, int):
            raise TypeError(f"num_heads must be an int or None, got {type(num_heads).__name__}")
        h = num_heads
    torch._check(h > 0)
    torch._check(a.shape[-1] % h == 0)
    if torch.is_grad_enabled() and b.requires_grad and topo.col_ptr is None:
        raise ValueError("sddmm with b.requires_grad=True requires Topology(..., build_transpose=True)")
    return family.sddmm(
        a,
        b,
        topo.edge_dst,
        topo.edge_src,
        topo.row_ptr,
        topo.col_dst,
        topo.col_edge,
        topo.col_ptr,
        h,
    )


def _resolve_row_inputs(
    topo: Topology | RowLayout | None,
    *,
    dst: Tensor | None,
    row_ptr: Tensor | None,
    num_dst: int | None,
    num_edges: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor | None, int]:
    provided = (topo is not None) + (dst is not None) + (row_ptr is not None)
    if provided != 1:
        raise ValueError("Specify exactly one of topo, dst, or row_ptr")
    if num_dst is not None and dst is None:
        raise ValueError("num_dst is only valid when dst is provided")

    if topo is not None:
        if not isinstance(topo, (Topology, RowLayout)):
            raise TypeError(f"topo must be a qgraph.Topology or qgraph.RowLayout, got {type(topo).__name__}")
        if topo.device != device:
            raise ValueError(f"input tensor and topo must be on the same device, got {device} and {topo.device}")
        torch._check(num_edges == topo.edge_dst.shape[0])
        return topo.edge_dst, topo.row_ptr, None, topo.num_dst

    if row_ptr is not None:
        with torch.no_grad():
            row_ptr_i64 = _prepare_index_1d("row_ptr", row_ptr)
            if row_ptr_i64.device != device:
                raise ValueError(
                    f"input tensor and row_ptr must be on the same device, got {device} and {row_ptr_i64.device}"
                )
            edge_dst = _expand_csr_row_ids(row_ptr_i64, num_edges=num_edges)
        return edge_dst, row_ptr_i64, None, row_ptr_i64.shape[0] - 1

    assert dst is not None
    with torch.no_grad():
        dst_i64 = _prepare_index_1d("dst", dst)
        if dst_i64.device != device:
            raise ValueError(f"input tensor and dst must be on the same device, got {device} and {dst_i64.device}")
        torch._check(num_edges == dst_i64.shape[0])
        if num_edges == 0:
            n_dst = _validate_non_negative_int("num_dst", num_dst) if num_dst is not None else 0
            edge_dst = dst_i64
            edge_order: Tensor | None = None
        else:
            if num_dst == 0:
                raise ValueError(f"dst has {num_edges} edges but num_dst is 0")
            edge_dst, edge_order = torch.sort(dst_i64, stable=True)
            edge_dst = edge_dst.contiguous()
            edge_order = edge_order.contiguous()
            n_dst = (
                _validate_non_negative_int("num_dst", num_dst) if num_dst is not None else int(edge_dst[-1].item()) + 1
            )
        row_ptr_i64 = _build_csr_ptr(edge_dst, n_dst)
    return edge_dst, row_ptr_i64, edge_order, n_dst


def _segment_sum_wrapper(
    family: _OpFamily,
    edge_feat: Tensor,
    topo: Topology | RowLayout | None = None,
    *,
    dst: Tensor | None = None,
    row_ptr: Tensor | None = None,
    num_dst: int | None = None,
) -> Tensor:
    if edge_feat.ndim < 1:
        raise ValueError(f"edge_feat must be at least 1-D [E, ...], got shape {tuple(edge_feat.shape)}")
    edge_dst, resolved_row_ptr, edge_order, _n_dst = _resolve_row_inputs(
        topo,
        dst=dst,
        row_ptr=row_ptr,
        num_dst=num_dst,
        num_edges=edge_feat.shape[0],
        device=edge_feat.device,
    )
    if edge_order is not None:
        edge_feat = edge_feat.index_select(0, edge_order)
    return family.segment_sum(edge_feat, edge_dst, resolved_row_ptr)


def _softmax_wrapper(
    family: _OpFamily,
    logits: Tensor,
    topo: Topology | RowLayout | None = None,
    *,
    dst: Tensor | None = None,
    row_ptr: Tensor | None = None,
    num_dst: int | None = None,
    edge_weight: Tensor | None = None,
    sink_logit: float | int | Tensor | None = None,
) -> Tensor:
    if logits.ndim < 1:
        raise ValueError(f"logits must be at least 1-D [E, *trailing], got shape {tuple(logits.shape)}")
    edge_dst, resolved_row_ptr, edge_order, n_dst = _resolve_row_inputs(
        topo,
        dst=dst,
        row_ptr=row_ptr,
        num_dst=num_dst,
        num_edges=logits.shape[0],
        device=logits.device,
    )

    trailing = logits.shape[1:]
    num_heads = math.prod(trailing) if trailing else 1
    logits_2d = logits.reshape(logits.shape[0], num_heads)
    if edge_order is not None:
        logits_2d = logits_2d.index_select(0, edge_order)

    if edge_weight is None and sink_logit is None:
        out_2d = family.softmax_std(logits_2d, edge_dst, resolved_row_ptr)
        if edge_order is not None:
            with torch.no_grad():
                inv_order = _invert_permutation(edge_order)
            out_2d = out_2d.index_select(0, inv_order)
        return out_2d.reshape(logits.shape)

    ew: Tensor | None = None
    if edge_weight is not None:
        if not isinstance(edge_weight, Tensor):
            raise TypeError(f"edge_weight must be a Tensor or None, got {type(edge_weight).__name__}")
        if edge_weight.device != logits.device:
            raise ValueError(f"edge_weight must be on logits device {logits.device}, got {edge_weight.device}")
        if edge_weight.dtype != logits.dtype:
            raise ValueError(f"edge_weight dtype {edge_weight.dtype} must match logits dtype {logits.dtype}")
        if edge_weight.ndim == 1:
            torch._check(edge_weight.shape[0] == logits.shape[0])
        elif edge_weight.ndim == 2:
            torch._check(edge_weight.shape[0] == logits.shape[0])
            if edge_weight.shape[1] not in (1, num_heads):
                raise ValueError(
                    f"edge_weight shape {tuple(edge_weight.shape)} incompatible with (E, 1) or (E, {num_heads})"
                )
        else:
            raise ValueError(f"edge_weight must have shape (E,), (E, 1), or (E, H), got {tuple(edge_weight.shape)}")
        ew = edge_weight.index_select(0, edge_order) if edge_order is not None else edge_weight

    sl: Tensor | None = None
    if sink_logit is not None:
        if isinstance(sink_logit, bool):
            raise TypeError("sink_logit cannot be a bool")
        if isinstance(sink_logit, (int, float)):
            sl = logits.new_full((), float(sink_logit))
        elif isinstance(sink_logit, Tensor):
            if sink_logit.device != logits.device:
                raise ValueError(f"sink_logit must be on logits device {logits.device}, got {sink_logit.device}")
            if sink_logit.dtype != logits.dtype:
                raise ValueError(f"sink_logit dtype {sink_logit.dtype} must match logits dtype {logits.dtype}")
            if sink_logit.ndim == 0:
                pass
            elif sink_logit.ndim == 1:
                torch._check(sink_logit.shape[0] == num_heads)
            elif sink_logit.ndim == 2:
                torch._check(sink_logit.shape[0] == n_dst)
                torch._check(sink_logit.shape[1] == num_heads)
            else:
                raise ValueError(f"sink_logit must have shape (), (H,), or (N_dst, H), got {tuple(sink_logit.shape)}")
            sl = sink_logit
        else:
            raise TypeError(f"sink_logit must be float, Tensor, or None, got {type(sink_logit).__name__}")

    p, _tilde_lse, _row_shift, _valid_row = family.softmax_weighted(logits_2d, ew, sl, edge_dst, resolved_row_ptr)
    if edge_order is not None:
        with torch.no_grad():
            inv_order = _invert_permutation(edge_order)
        p = p.index_select(0, inv_order)
    return p.reshape(logits.shape)


def _edge_node_dot_wrapper(
    family: _OpFamily,
    edge_basis: Tensor,
    node_feat: Tensor,
    topo: Topology,
    *,
    groups: Sequence[int],
    side: Literal["src", "dst"] = "src",
) -> Tensor:
    _check_topology(topo)
    if side not in ("src", "dst"):
        raise ValueError(f"side must be 'src' or 'dst', got {side!r}")
    if edge_basis.ndim != 2:
        raise ValueError(f"edge_basis must be 2-D [E, M], got shape {tuple(edge_basis.shape)}")
    if node_feat.ndim != 3:
        raise ValueError(f"node_feat must be 3-D [N_side, M, C], got shape {tuple(node_feat.shape)}")
    if edge_basis.device != node_feat.device or edge_basis.device != topo.device:
        raise ValueError(
            f"edge_basis, node_feat, and topo must be on the same device, got "
            f"{edge_basis.device}, {node_feat.device}, {topo.device}"
        )
    if edge_basis.dtype != node_feat.dtype:
        raise ValueError(
            f"edge_basis and node_feat must have matching dtype, got {edge_basis.dtype} and {node_feat.dtype}"
        )
    groups_tuple = tuple(groups)
    if not groups_tuple:
        raise ValueError("groups must be a non-empty sequence of positive ints")
    for g_len in groups_tuple:
        if isinstance(g_len, bool) or not isinstance(g_len, int) or g_len <= 0:
            raise ValueError(f"each group length must be a positive int, got {g_len!r}")
    m_sum = sum(groups_tuple)
    if edge_basis.shape[1] != m_sum or node_feat.shape[1] != m_sum:
        raise ValueError(
            f"sum(groups)={m_sum} must equal edge_basis.shape[1]={edge_basis.shape[1]} "
            f"and node_feat.shape[1]={node_feat.shape[1]}"
        )
    torch._check(edge_basis.shape[0] == topo.edge_dst.shape[0])

    if side == "dst":
        torch._check(node_feat.shape[0] == topo.num_dst)
        side_idx = topo.edge_dst
        agg_ptr: Tensor | None = topo.row_ptr
        agg_edge: Tensor | None = None
    else:
        torch._check(node_feat.shape[0] == topo.num_src)
        if torch.is_grad_enabled() and node_feat.requires_grad and topo.col_ptr is None:
            raise ValueError(
                "edge_node_dot(side='src') with node_feat.requires_grad=True requires "
                "Topology(..., build_transpose=True)"
            )
        side_idx = topo.edge_src
        agg_ptr = topo.col_ptr
        agg_edge = topo.col_edge

    m_to_group, group_offsets, tile_starts, tile_ends, tile_g = _group_tables_op(list(groups_tuple), edge_basis.device)
    return family.edge_node_dot(
        edge_basis,
        node_feat,
        side_idx,
        agg_ptr,
        agg_edge,
        m_to_group,
        group_offsets,
        tile_starts,
        tile_ends,
        tile_g,
        max(groups_tuple),
    )


def edge_node_dot(
    edge_basis: Tensor,
    node_feat: Tensor,
    topo: Topology,
    *,
    groups: Sequence[int],
    side: Literal["src", "dst"] = "src",
) -> Tensor:
    """Single-sided grouped ``edge x node -> edge`` contraction."""
    return _edge_node_dot_wrapper(DEFAULT_OPS, edge_basis, node_feat, topo, groups=groups, side=side)


def edge_node_dot_fallback(
    edge_basis: Tensor,
    node_feat: Tensor,
    topo: Topology,
    *,
    groups: Sequence[int],
    side: Literal["src", "dst"] = "src",
) -> Tensor:
    """Explicit pure-PyTorch deterministic fallback for ``edge_node_dot``."""
    return _edge_node_dot_wrapper(FALLBACK_OPS, edge_basis, node_feat, topo, groups=groups, side=side)


def spmm(weight: Tensor, x: Tensor, topo: Topology) -> Tensor:
    """Fused CSR weighted gather-sum (zero ``[E, M, C]`` materialization).

    Computes ``out[i, ..., h, k] = sum_{e: dst(e)=i} weight[e, h] * x[src(e), ..., h, k]``
    for ``weight`` of shape ``[E, H]`` (in ``topo`` CSR row order) and
    ``x`` of shape ``[N_src, *M, H*K]``, returning shape ``[N_dst, *M, H*K]``.
    """
    return _spmm_wrapper(DEFAULT_OPS, weight, x, topo)


def sddmm(
    a: Tensor,
    b: Tensor,
    topo: Topology,
    *,
    num_heads: int | None = None,
) -> Tensor:
    """Fused CSR sampled dense-dense edge dot product.

    Computes ``out[e, h] = sum_{m, k} a[dst(e), m, h, k] * b[src(e), m, h, k]``
    in ``topo`` CSR row order:

    - ``a`` has shape ``[N_dst, *M, H*K]`` (destination / query side);
    - ``b`` has shape ``[N_src, *M, H*K]`` (source / key side);
    - ``num_heads`` defaults to ``a.shape[-1]`` (``K = 1``). For example:
      ``[N, 128]`` with ``num_heads=None`` returns ``[E, 128]``;
      ``[N, 128]`` with ``num_heads=1`` returns ``[E, 1]``;
      ``[N, 16, 128]`` with ``num_heads=8`` returns ``[E, 8]``.
    """
    return _sddmm_wrapper(DEFAULT_OPS, a, b, topo, num_heads=num_heads)


def segment_sum(
    edge_feat: Tensor,
    topo: Topology | RowLayout | None = None,
    *,
    dst: Tensor | None = None,
    row_ptr: Tensor | None = None,
    num_dst: int | None = None,
) -> Tensor:
    """Deterministic zero-atomic CSR segment sum over incoming edges.

    Specify exactly one of ``topo`` (:class:`Topology` or :class:`RowLayout`),
    ``dst``, or ``row_ptr``:

    - ``topo`` (:class:`Topology` / :class:`RowLayout`): expects ``edge_feat``
      in CSR row order (call ``topo.reorder_edges`` if built from
      unsorted indices).
    - ``dst`` (1-D ``int32``/``int64`` in ``[0, num_dst)``): accepts
      ``edge_feat`` in raw (caller-supplied) edge order. Pass ``num_dst`` explicitly under
      ``torch.compile`` or when trailing isolated rows exist.
    - ``row_ptr`` (1-D non-decreasing CSR pointers of length ``num_dst + 1``
      with ``row_ptr[0] == 0`` and ``row_ptr[-1] == E``): expects ``edge_feat``
      in CSR edge order.
    """
    return _segment_sum_wrapper(DEFAULT_OPS, edge_feat, topo, dst=dst, row_ptr=row_ptr, num_dst=num_dst)


def segment_softmax(
    logits: Tensor,
    topo: Topology | RowLayout | None = None,
    *,
    dst: Tensor | None = None,
    row_ptr: Tensor | None = None,
    num_dst: int | None = None,
    edge_weight: Tensor | None = None,
    sink_logit: float | int | Tensor | None = None,
) -> Tensor:
    """Deterministic CSR grouped softmax with optional envelope weight and attention sink.

    Specify exactly one of ``topo`` (:class:`Topology` or :class:`RowLayout`),
    ``dst``, or ``row_ptr``:

    - ``topo`` (:class:`Topology` / :class:`RowLayout`): expects ``logits`` and
      ``edge_weight`` in CSR row order and returns CSR row order.
    - ``dst`` (1-D ``int32``/``int64`` in ``[0, num_dst)``): accepts raw
      (caller-supplied) edge order and restores output to raw edge order. Pass ``num_dst`` explicitly
      under ``torch.compile`` or when using per-row ``sink_logit``.
    - ``row_ptr`` (1-D non-decreasing CSR pointers of length ``num_dst + 1``
      with ``row_ptr[0] == 0`` and ``row_ptr[-1] == E``): accepts and returns
      CSR row order.
    """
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


def spmm_fallback(weight: Tensor, x: Tensor, topo: Topology) -> Tensor:
    """Explicit pure-PyTorch deterministic fallback for ``spmm``."""
    return _spmm_wrapper(FALLBACK_OPS, weight, x, topo)


def sddmm_fallback(
    a: Tensor,
    b: Tensor,
    topo: Topology,
    *,
    num_heads: int | None = None,
) -> Tensor:
    """Explicit pure-PyTorch deterministic fallback for ``sddmm``."""
    return _sddmm_wrapper(FALLBACK_OPS, a, b, topo, num_heads=num_heads)


def segment_sum_fallback(
    edge_feat: Tensor,
    topo: Topology | RowLayout | None = None,
    *,
    dst: Tensor | None = None,
    row_ptr: Tensor | None = None,
    num_dst: int | None = None,
) -> Tensor:
    """Explicit pure-PyTorch deterministic fallback for ``segment_sum``."""
    return _segment_sum_wrapper(FALLBACK_OPS, edge_feat, topo, dst=dst, row_ptr=row_ptr, num_dst=num_dst)


def segment_softmax_fallback(
    logits: Tensor,
    topo: Topology | RowLayout | None = None,
    *,
    dst: Tensor | None = None,
    row_ptr: Tensor | None = None,
    num_dst: int | None = None,
    edge_weight: Tensor | None = None,
    sink_logit: float | int | Tensor | None = None,
) -> Tensor:
    """Explicit pure-PyTorch deterministic fallback for ``segment_softmax``."""
    return _softmax_wrapper(
        FALLBACK_OPS,
        logits,
        topo,
        dst=dst,
        row_ptr=row_ptr,
        num_dst=num_dst,
        edge_weight=edge_weight,
        sink_logit=sink_logit,
    )
