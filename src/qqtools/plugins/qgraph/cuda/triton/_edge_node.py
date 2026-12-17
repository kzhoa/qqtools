from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

_NODE_AGG_BLOCK_M = 8
_CUDA_MAX_GRID_X = (1 << 31) - 1
_CUDA_MAX_GRID_YZ = 65535
_CUDA_MAX_GRID_1D = 65535


def _grid_1d(total_blocks: int) -> tuple[int]:
    return (min(total_blocks, _CUDA_MAX_GRID_1D),)


@triton.jit(do_not_specialize=["m_dim", "num_groups"])
def _edge_node_dot_fwd_3d_kernel(
    edge_basis_ptr,
    node_feat_ptr,
    side_idx_ptr,
    group_offsets_ptr,
    out_ptr,
    m_dim,
    num_groups,
    c_dim,
    BLOCK_C: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    c_block = tl.program_id(2).to(tl.int64)

    c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c_offs < c_dim

    node = tl.load(side_idx_ptr + e).to(tl.int64)
    m_start = tl.load(group_offsets_ptr + g).to(tl.int64)
    m_end = tl.load(group_offsets_ptr + g + 1).to(tl.int64)

    m_dim_i64 = tl.cast(m_dim, tl.int64)
    num_groups_i64 = tl.cast(num_groups, tl.int64)
    c_dim_i64 = tl.cast(c_dim, tl.int64)

    b_base = e * m_dim_i64
    x_node_base = node * m_dim_i64 * c_dim_i64

    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for m in range(m_start, m_end):
        b_val = tl.load(edge_basis_ptr + b_base + m)
        x_val = tl.load(node_feat_ptr + x_node_base + m * c_dim_i64 + c_offs, mask=c_mask, other=0.0)
        acc += b_val * x_val

    out_off = (e * num_groups_i64 + g) * c_dim_i64 + c_offs
    tl.store(out_ptr + out_off, acc, mask=c_mask)


@triton.jit(do_not_specialize=["num_edges", "m_dim", "num_groups", "c_blocks"])
def _edge_node_dot_fwd_kernel(
    edge_basis_ptr,
    node_feat_ptr,
    side_idx_ptr,
    group_offsets_ptr,
    out_ptr,
    num_edges,
    m_dim,
    num_groups,
    c_dim,
    c_blocks,
    BLOCK_C: tl.constexpr,
):
    num_edges_i64 = tl.cast(num_edges, tl.int64)
    num_groups_i64 = tl.cast(num_groups, tl.int64)
    c_blocks_i64 = tl.cast(c_blocks, tl.int64)
    m_dim_i64 = tl.cast(m_dim, tl.int64)
    c_dim_i64 = tl.cast(c_dim, tl.int64)
    total_blocks = num_edges_i64 * num_groups_i64 * c_blocks_i64
    stride = tl.num_programs(0).to(tl.int64)

    for pid in range(tl.program_id(0).to(tl.int64), total_blocks, stride):
        c_block = pid % c_blocks_i64
        tmp = pid // c_blocks_i64
        g = tmp % num_groups_i64
        e = tmp // num_groups_i64

        c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < c_dim

        node = tl.load(side_idx_ptr + e).to(tl.int64)
        m_start = tl.load(group_offsets_ptr + g).to(tl.int64)
        m_end = tl.load(group_offsets_ptr + g + 1).to(tl.int64)

        b_base = e * m_dim_i64
        x_node_base = node * m_dim_i64 * c_dim_i64

        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for m in range(m_start, m_end):
            b_val = tl.load(edge_basis_ptr + b_base + m)
            x_val = tl.load(node_feat_ptr + x_node_base + m * c_dim_i64 + c_offs, mask=c_mask, other=0.0)
            acc += b_val * x_val

        out_off = (e * num_groups_i64 + g) * c_dim_i64 + c_offs
        tl.store(out_ptr + out_off, acc, mask=c_mask)


@triton.jit(do_not_specialize=["m_dim", "num_groups"])
def _edge_node_dot_dst_pinned_3d_kernel(
    edge_basis_ptr,
    node_feat_ptr,
    row_ptr_ptr,
    group_offsets_ptr,
    out_ptr,
    m_dim,
    num_groups,
    c_dim,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    c_block = tl.program_id(2).to(tl.int64)

    p0 = tl.load(row_ptr_ptr + row).to(tl.int64)
    p1 = tl.load(row_ptr_ptr + row + 1).to(tl.int64)
    if p0 >= p1:
        return

    m_start = tl.load(group_offsets_ptr + g).to(tl.int64)
    m_end = tl.load(group_offsets_ptr + g + 1).to(tl.int64)
    m_offs = m_start + tl.arange(0, BLOCK_M).to(tl.int64)
    m_mask = m_offs < m_end

    c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c_offs < c_dim
    mc_mask = m_mask[:, None] & c_mask[None, :]

    m_dim_i64 = tl.cast(m_dim, tl.int64)
    num_groups_i64 = tl.cast(num_groups, tl.int64)
    c_dim_i64 = tl.cast(c_dim, tl.int64)
    x_node_base = row * m_dim_i64 * c_dim_i64

    x_reg = tl.load(
        node_feat_ptr + x_node_base + m_offs[:, None] * c_dim_i64 + c_offs[None, :],
        mask=mc_mask,
        other=0.0,
    )
    for e in range(p0, p1):
        b_vec = tl.load(edge_basis_ptr + e * m_dim_i64 + m_offs, mask=m_mask, other=0.0)
        acc = tl.sum(b_vec[:, None] * x_reg, axis=0)
        tl.store(out_ptr + (e * num_groups_i64 + g) * c_dim_i64 + c_offs, acc, mask=c_mask)


@triton.jit(do_not_specialize=["num_dst", "m_dim", "num_groups", "c_blocks"])
def _edge_node_dot_dst_pinned_kernel(
    edge_basis_ptr,
    node_feat_ptr,
    row_ptr_ptr,
    group_offsets_ptr,
    out_ptr,
    num_dst,
    m_dim,
    num_groups,
    c_dim,
    c_blocks,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    num_dst_i64 = tl.cast(num_dst, tl.int64)
    num_groups_i64 = tl.cast(num_groups, tl.int64)
    c_blocks_i64 = tl.cast(c_blocks, tl.int64)
    m_dim_i64 = tl.cast(m_dim, tl.int64)
    c_dim_i64 = tl.cast(c_dim, tl.int64)
    total_blocks = num_dst_i64 * num_groups_i64 * c_blocks_i64
    stride = tl.num_programs(0).to(tl.int64)

    for pid in range(tl.program_id(0).to(tl.int64), total_blocks, stride):
        c_block = pid % c_blocks_i64
        tmp = pid // c_blocks_i64
        g = tmp % num_groups_i64
        row = tmp // num_groups_i64

        p0 = tl.load(row_ptr_ptr + row).to(tl.int64)
        p1 = tl.load(row_ptr_ptr + row + 1).to(tl.int64)
        if p0 < p1:
            m_start = tl.load(group_offsets_ptr + g).to(tl.int64)
            m_end = tl.load(group_offsets_ptr + g + 1).to(tl.int64)
            m_offs = m_start + tl.arange(0, BLOCK_M).to(tl.int64)
            m_mask = m_offs < m_end

            c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < c_dim
            mc_mask = m_mask[:, None] & c_mask[None, :]

            x_node_base = row * m_dim_i64 * c_dim_i64

            x_reg = tl.load(
                node_feat_ptr + x_node_base + m_offs[:, None] * c_dim_i64 + c_offs[None, :],
                mask=mc_mask,
                other=0.0,
            )
            for e in range(p0, p1):
                b_vec = tl.load(edge_basis_ptr + e * m_dim_i64 + m_offs, mask=m_mask, other=0.0)
                acc = tl.sum(b_vec[:, None] * x_reg, axis=0)
                tl.store(out_ptr + (e * num_groups_i64 + g) * c_dim_i64 + c_offs, acc, mask=c_mask)


@triton.jit(do_not_specialize=["num_edges", "m_dim", "num_groups"])
def _edge_basis_grad_kernel(
    grad_out_ptr,
    node_feat_ptr,
    side_idx_ptr,
    m_to_group_ptr,
    out_ptr,
    num_edges,
    m_dim,
    num_groups,
    c_dim,
    BLOCK_C: tl.constexpr,
):
    num_edges_i64 = tl.cast(num_edges, tl.int64)
    m_dim_i64 = tl.cast(m_dim, tl.int64)
    num_groups_i64 = tl.cast(num_groups, tl.int64)
    c_dim_i64 = tl.cast(c_dim, tl.int64)
    total_blocks = num_edges_i64 * m_dim_i64
    stride = tl.num_programs(0).to(tl.int64)

    for pid in range(tl.program_id(0).to(tl.int64), total_blocks, stride):
        e = pid // m_dim_i64
        m = pid % m_dim_i64

        node = tl.load(side_idx_ptr + e).to(tl.int64)
        g = tl.load(m_to_group_ptr + m).to(tl.int64)

        u_base = (e * num_groups_i64 + g) * c_dim_i64
        x_base = (node * m_dim_i64 + m) * c_dim_i64

        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for c_start in range(0, c_dim, BLOCK_C):
            c_offs = tl.cast(c_start, tl.int64) + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < c_dim_i64
            u_val = tl.load(grad_out_ptr + u_base + c_offs, mask=c_mask, other=0.0)
            x_val = tl.load(node_feat_ptr + x_base + c_offs, mask=c_mask, other=0.0)
            acc += u_val * x_val

        tl.store(out_ptr + e * m_dim_i64 + m, tl.sum(acc, axis=0))


@triton.jit(do_not_specialize=["num_nodes", "m_dim", "num_groups", "c_blocks"])
def _node_aggregate_kernel(
    edge_basis_ptr,
    grad_out_ptr,
    agg_ptr_ptr,
    agg_edge_ptr,
    m_to_group_ptr,
    out_ptr,
    num_nodes,
    m_dim,
    num_groups,
    c_dim,
    c_blocks,
    HAS_AGG_EDGE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    num_nodes_i64 = tl.cast(num_nodes, tl.int64)
    m_dim_i64 = tl.cast(m_dim, tl.int64)
    c_blocks_i64 = tl.cast(c_blocks, tl.int64)
    num_groups_i64 = tl.cast(num_groups, tl.int64)
    c_dim_i64 = tl.cast(c_dim, tl.int64)
    total_blocks = num_nodes_i64 * m_dim_i64 * c_blocks_i64
    stride = tl.num_programs(0).to(tl.int64)

    for pid in range(tl.program_id(0).to(tl.int64), total_blocks, stride):
        c_block = pid % c_blocks_i64
        tmp = pid // c_blocks_i64
        m = tmp % m_dim_i64
        node = tmp // m_dim_i64

        c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < c_dim

        g = tl.load(m_to_group_ptr + m).to(tl.int64)
        p0 = tl.load(agg_ptr_ptr + node).to(tl.int64)
        p1 = tl.load(agg_ptr_ptr + node + 1).to(tl.int64)

        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for t in range(p0, p1):
            if HAS_AGG_EDGE:
                e = tl.load(agg_edge_ptr + t).to(tl.int64)
            else:
                e = t
            b_val = tl.load(edge_basis_ptr + e * m_dim_i64 + m)
            u_val = tl.load(
                grad_out_ptr + (e * num_groups_i64 + g) * c_dim_i64 + c_offs,
                mask=c_mask,
                other=0.0,
            )
            acc += b_val * u_val

        out_off = (node * m_dim_i64 + m) * c_dim_i64 + c_offs
        tl.store(out_ptr + out_off, acc, mask=c_mask)


@triton.jit(do_not_specialize=["m_dim", "num_groups"])
def _node_aggregate_grouped_tiled_3d_kernel(
    edge_basis_ptr,
    grad_out_ptr,
    agg_ptr_ptr,
    agg_edge_ptr,
    tile_m_start_ptr,
    tile_m_end_ptr,
    tile_g_ptr,
    out_ptr,
    m_dim,
    num_groups,
    c_dim,
    HAS_AGG_EDGE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    node = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1).to(tl.int64)
    c_block = tl.program_id(2).to(tl.int64)

    m_start = tl.load(tile_m_start_ptr + tile_id).to(tl.int64)
    m_end = tl.load(tile_m_end_ptr + tile_id).to(tl.int64)
    g = tl.load(tile_g_ptr + tile_id).to(tl.int64)

    m_offs = m_start + tl.arange(0, BLOCK_M).to(tl.int64)
    m_mask = m_offs < m_end
    c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c_offs < c_dim
    mc_mask = m_mask[:, None] & c_mask[None, :]

    p0 = tl.load(agg_ptr_ptr + node).to(tl.int64)
    p1 = tl.load(agg_ptr_ptr + node + 1).to(tl.int64)

    m_dim_i64 = tl.cast(m_dim, tl.int64)
    num_groups_i64 = tl.cast(num_groups, tl.int64)
    c_dim_i64 = tl.cast(c_dim, tl.int64)

    acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32)
    for t in range(p0, p1):
        if HAS_AGG_EDGE:
            e = tl.load(agg_edge_ptr + t).to(tl.int64)
        else:
            e = t
        b_vec = tl.load(edge_basis_ptr + e * m_dim_i64 + m_offs, mask=m_mask, other=0.0)
        u_vec = tl.load(
            grad_out_ptr + (e * num_groups_i64 + g) * c_dim_i64 + c_offs,
            mask=c_mask,
            other=0.0,
        )
        acc += b_vec[:, None] * u_vec[None, :]

    out_base = node * m_dim_i64 * c_dim_i64
    tl.store(
        out_ptr + out_base + m_offs[:, None] * c_dim_i64 + c_offs[None, :],
        acc,
        mask=mc_mask,
    )


@triton.jit(
    do_not_specialize=[
        "num_nodes",
        "m_dim",
        "num_groups",
        "m_tiles_total",
        "c_blocks",
    ]
)
def _node_aggregate_grouped_tiled_kernel(
    edge_basis_ptr,
    grad_out_ptr,
    agg_ptr_ptr,
    agg_edge_ptr,
    tile_m_start_ptr,
    tile_m_end_ptr,
    tile_g_ptr,
    out_ptr,
    num_nodes,
    m_dim,
    num_groups,
    c_dim,
    m_tiles_total,
    c_blocks,
    HAS_AGG_EDGE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    num_nodes_i64 = tl.cast(num_nodes, tl.int64)
    m_tiles_i64 = tl.cast(m_tiles_total, tl.int64)
    c_blocks_i64 = tl.cast(c_blocks, tl.int64)
    m_dim_i64 = tl.cast(m_dim, tl.int64)
    num_groups_i64 = tl.cast(num_groups, tl.int64)
    c_dim_i64 = tl.cast(c_dim, tl.int64)
    total_blocks = num_nodes_i64 * m_tiles_i64 * c_blocks_i64
    stride = tl.num_programs(0).to(tl.int64)

    for pid in range(tl.program_id(0).to(tl.int64), total_blocks, stride):
        c_block = pid % c_blocks_i64
        tmp = pid // c_blocks_i64
        tile_id = tmp % m_tiles_i64
        node = tmp // m_tiles_i64

        m_start = tl.load(tile_m_start_ptr + tile_id).to(tl.int64)
        m_end = tl.load(tile_m_end_ptr + tile_id).to(tl.int64)
        g = tl.load(tile_g_ptr + tile_id).to(tl.int64)

        m_offs = m_start + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < m_end
        c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < c_dim
        mc_mask = m_mask[:, None] & c_mask[None, :]

        p0 = tl.load(agg_ptr_ptr + node).to(tl.int64)
        p1 = tl.load(agg_ptr_ptr + node + 1).to(tl.int64)

        acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32)
        for t in range(p0, p1):
            if HAS_AGG_EDGE:
                e = tl.load(agg_edge_ptr + t).to(tl.int64)
            else:
                e = t
            b_vec = tl.load(edge_basis_ptr + e * m_dim_i64 + m_offs, mask=m_mask, other=0.0)
            u_vec = tl.load(
                grad_out_ptr + (e * num_groups_i64 + g) * c_dim_i64 + c_offs,
                mask=c_mask,
                other=0.0,
            )
            acc += b_vec[:, None] * u_vec[None, :]

        out_base = node * m_dim_i64 * c_dim_i64
        tl.store(
            out_ptr + out_base + m_offs[:, None] * c_dim_i64 + c_offs[None, :],
            acc,
            mask=mc_mask,
        )


def edge_node_dot_triton_forward(
    edge_basis: Tensor,
    node_feat: Tensor,
    side_idx: Tensor,
    agg_ptr: Tensor | None,
    agg_edge: Tensor | None,
    group_offsets: Tensor,
    max_group: int,
) -> Tensor:
    num_edges, m_dim = edge_basis.shape
    num_groups = group_offsets.shape[0] - 1
    c_dim = node_feat.shape[2]

    if num_edges == 0 or num_groups == 0 or c_dim == 0:
        return torch.zeros((num_edges, num_groups, c_dim), dtype=node_feat.dtype, device=node_feat.device)

    b_c = edge_basis.contiguous()
    x_c = node_feat.contiguous()
    offs_c = group_offsets.contiguous()

    with torch.cuda.device(node_feat.device):
        if agg_ptr is not None and agg_edge is None and 1 <= max_group <= 16:
            num_dst = agg_ptr.shape[0] - 1
            if num_dst == 0:
                return torch.zeros((num_edges, num_groups, c_dim), dtype=node_feat.dtype, device=node_feat.device)
            out = torch.empty((num_edges, num_groups, c_dim), dtype=node_feat.dtype, device=node_feat.device)
            ptr_c = agg_ptr.contiguous()
            block_m = triton.next_power_of_2(max_group)
            block_c = min(64, triton.next_power_of_2(c_dim), 1024 // block_m)
            c_blocks = triton.cdiv(c_dim, block_c)
            num_warps = 1 if block_c <= 64 else 2
            if num_dst <= _CUDA_MAX_GRID_X and num_groups <= _CUDA_MAX_GRID_YZ and c_blocks <= _CUDA_MAX_GRID_YZ:
                _edge_node_dot_dst_pinned_3d_kernel[(num_dst, num_groups, c_blocks)](
                    b_c,
                    x_c,
                    ptr_c,
                    offs_c,
                    out,
                    m_dim,
                    num_groups,
                    c_dim,
                    BLOCK_M=block_m,
                    BLOCK_C=block_c,
                    num_warps=num_warps,
                )
            else:
                _edge_node_dot_dst_pinned_kernel[_grid_1d(num_dst * num_groups * c_blocks)](
                    b_c,
                    x_c,
                    ptr_c,
                    offs_c,
                    out,
                    num_dst,
                    m_dim,
                    num_groups,
                    c_dim,
                    c_blocks,
                    BLOCK_M=block_m,
                    BLOCK_C=block_c,
                    num_warps=num_warps,
                )
        else:
            out = torch.empty((num_edges, num_groups, c_dim), dtype=node_feat.dtype, device=node_feat.device)
            side_c = side_idx.contiguous()
            block_c = min(128, triton.next_power_of_2(c_dim))
            c_blocks = triton.cdiv(c_dim, block_c)
            if num_edges <= _CUDA_MAX_GRID_X and num_groups <= _CUDA_MAX_GRID_YZ and c_blocks <= _CUDA_MAX_GRID_YZ:
                _edge_node_dot_fwd_3d_kernel[(num_edges, num_groups, c_blocks)](
                    b_c,
                    x_c,
                    side_c,
                    offs_c,
                    out,
                    m_dim,
                    num_groups,
                    c_dim,
                    BLOCK_C=block_c,
                )
            else:
                grid = _grid_1d(num_edges * num_groups * c_blocks)
                _edge_node_dot_fwd_kernel[grid](
                    b_c,
                    x_c,
                    side_c,
                    offs_c,
                    out,
                    num_edges,
                    m_dim,
                    num_groups,
                    c_dim,
                    c_blocks,
                    BLOCK_C=block_c,
                )
    return out


def edge_basis_grad_triton_forward(
    grad_out: Tensor,
    node_feat: Tensor,
    side_idx: Tensor,
    m_to_group: Tensor,
) -> Tensor:
    num_edges, num_groups, c_dim = grad_out.shape
    m_dim = m_to_group.shape[0]

    if num_edges == 0 or m_dim == 0 or c_dim == 0:
        return torch.zeros((num_edges, m_dim), dtype=node_feat.dtype, device=node_feat.device)

    out = torch.empty((num_edges, m_dim), dtype=node_feat.dtype, device=node_feat.device)

    u_c = grad_out.contiguous()
    x_c = node_feat.contiguous()
    side_c = side_idx.contiguous()
    m2g_c = m_to_group.contiguous()
    block_c = min(128, triton.next_power_of_2(c_dim))
    grid = _grid_1d(num_edges * m_dim)

    with torch.cuda.device(node_feat.device):
        _edge_basis_grad_kernel[grid](
            u_c,
            x_c,
            side_c,
            m2g_c,
            out,
            num_edges,
            m_dim,
            num_groups,
            c_dim,
            BLOCK_C=block_c,
        )
    return out


def node_aggregate_triton_forward(
    edge_basis: Tensor,
    grad_out: Tensor,
    agg_ptr: Tensor,
    agg_edge: Tensor | None,
    m_to_group: Tensor,
    tile_starts: Tensor,
    tile_ends: Tensor,
    tile_g: Tensor,
    max_group: int,
) -> Tensor:
    num_nodes = agg_ptr.shape[0] - 1
    num_edges, m_dim = edge_basis.shape
    num_groups, c_dim = grad_out.shape[1], grad_out.shape[2]

    if num_nodes == 0 or num_edges == 0 or m_dim == 0 or c_dim == 0:
        return torch.zeros((num_nodes, m_dim, c_dim), dtype=grad_out.dtype, device=grad_out.device)

    out = torch.empty((num_nodes, m_dim, c_dim), dtype=grad_out.dtype, device=grad_out.device)
    b_c = edge_basis.contiguous()
    u_c = grad_out.contiguous()
    ptr_c = agg_ptr.contiguous()
    edge_c = agg_edge.contiguous() if agg_edge is not None else ptr_c

    with torch.cuda.device(grad_out.device):
        if max_group > 1:
            block_m = _NODE_AGG_BLOCK_M
            block_c = min(64, triton.next_power_of_2(c_dim), 1024 // block_m)
            m_tiles = tile_starts.shape[0]
            c_blocks = triton.cdiv(c_dim, block_c)
            num_warps = 2 if block_c <= 32 else 4
            if num_nodes <= _CUDA_MAX_GRID_X and m_tiles <= _CUDA_MAX_GRID_YZ and c_blocks <= _CUDA_MAX_GRID_YZ:
                _node_aggregate_grouped_tiled_3d_kernel[(num_nodes, m_tiles, c_blocks)](
                    b_c,
                    u_c,
                    ptr_c,
                    edge_c,
                    tile_starts.contiguous(),
                    tile_ends.contiguous(),
                    tile_g.contiguous(),
                    out,
                    m_dim,
                    num_groups,
                    c_dim,
                    HAS_AGG_EDGE=agg_edge is not None,
                    BLOCK_M=block_m,
                    BLOCK_C=block_c,
                    num_warps=num_warps,
                )
            else:
                _node_aggregate_grouped_tiled_kernel[_grid_1d(num_nodes * m_tiles * c_blocks)](
                    b_c,
                    u_c,
                    ptr_c,
                    edge_c,
                    tile_starts.contiguous(),
                    tile_ends.contiguous(),
                    tile_g.contiguous(),
                    out,
                    num_nodes,
                    m_dim,
                    num_groups,
                    c_dim,
                    m_tiles,
                    c_blocks,
                    HAS_AGG_EDGE=agg_edge is not None,
                    BLOCK_M=block_m,
                    BLOCK_C=block_c,
                    num_warps=num_warps,
                )
        else:
            m2g_c = m_to_group.contiguous()
            block_c = min(128, triton.next_power_of_2(c_dim))
            c_blocks = triton.cdiv(c_dim, block_c)
            grid = _grid_1d(num_nodes * m_dim * c_blocks)
            _node_aggregate_kernel[grid](
                b_c,
                u_c,
                ptr_c,
                edge_c,
                m2g_c,
                out,
                num_nodes,
                m_dim,
                num_groups,
                c_dim,
                c_blocks,
                HAS_AGG_EDGE=agg_edge is not None,
                BLOCK_C=block_c,
            )
    return out
