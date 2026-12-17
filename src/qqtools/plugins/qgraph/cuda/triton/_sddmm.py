from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import Tensor

_CUDA_MAX_GRID_X = (1 << 31) - 1
_CUDA_MAX_GRID_YZ = 65535
_CUDA_MAX_GRID_1D = 65535


def _grid_1d(total_blocks: int) -> tuple[int]:
    return (min(total_blocks, _CUDA_MAX_GRID_1D),)


@triton.jit(do_not_specialize=["m_prod"])
def _sddmm_node_pinned_k1_2d_kernel(
    a_ptr,
    b_ptr,
    edge_src_ptr,
    row_ptr_ptr,
    out_ptr,
    m_prod,
    num_heads,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_block = tl.program_id(1).to(tl.int64)

    m_offs = tl.arange(0, BLOCK_M).to(tl.int64)
    h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    m_mask = m_offs < m_prod
    h_mask = h_offs < num_heads
    mh_mask = m_mask[:, None] & h_mask[None, :]

    row_start = tl.load(row_ptr_ptr + row).to(tl.int64)
    row_end = tl.load(row_ptr_ptr + row + 1).to(tl.int64)
    if row_start >= row_end:
        return

    m_prod_i64 = tl.cast(m_prod, tl.int64)
    num_heads_i64 = tl.cast(num_heads, tl.int64)

    a_base = row * m_prod_i64 * num_heads_i64
    a_offsets = m_offs[:, None] * num_heads_i64 + h_offs[None, :]
    a_reg = tl.load(a_ptr + a_base + a_offsets, mask=mh_mask, other=0.0)

    for e in range(row_start, row_end):
        src = tl.load(edge_src_ptr + e).to(tl.int64)
        b_base = src * m_prod_i64 * num_heads_i64
        b_reg = tl.load(b_ptr + b_base + a_offsets, mask=mh_mask, other=0.0)
        dot = tl.sum(a_reg * b_reg, axis=0)
        tl.store(out_ptr + e * num_heads_i64 + h_offs, dot, mask=h_mask)


@triton.jit(do_not_specialize=["num_dst", "m_prod", "h_blocks"])
def _sddmm_node_pinned_k1_kernel(
    a_ptr,
    b_ptr,
    edge_src_ptr,
    row_ptr_ptr,
    out_ptr,
    num_dst,
    m_prod,
    num_heads,
    h_blocks,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    num_dst_i64 = tl.cast(num_dst, tl.int64)
    h_blocks_i64 = tl.cast(h_blocks, tl.int64)
    m_prod_i64 = tl.cast(m_prod, tl.int64)
    num_heads_i64 = tl.cast(num_heads, tl.int64)
    total_blocks = num_dst_i64 * h_blocks_i64
    stride = tl.num_programs(0).to(tl.int64)
    m_offs = tl.arange(0, BLOCK_M).to(tl.int64)
    m_mask = m_offs < m_prod

    for pid in range(tl.program_id(0).to(tl.int64), total_blocks, stride):
        row = pid // h_blocks_i64
        h_block = pid % h_blocks_i64

        row_start = tl.load(row_ptr_ptr + row).to(tl.int64)
        row_end = tl.load(row_ptr_ptr + row + 1).to(tl.int64)
        if row_start < row_end:
            h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
            h_mask = h_offs < num_heads
            mh_mask = m_mask[:, None] & h_mask[None, :]

            a_base = row * m_prod_i64 * num_heads_i64
            a_offsets = m_offs[:, None] * num_heads_i64 + h_offs[None, :]
            a_reg = tl.load(a_ptr + a_base + a_offsets, mask=mh_mask, other=0.0)

            for e in range(row_start, row_end):
                src = tl.load(edge_src_ptr + e).to(tl.int64)
                b_base = src * m_prod_i64 * num_heads_i64
                b_reg = tl.load(b_ptr + b_base + a_offsets, mask=mh_mask, other=0.0)
                dot = tl.sum(a_reg * b_reg, axis=0)
                tl.store(out_ptr + e * num_heads_i64 + h_offs, dot, mask=h_mask)


@triton.jit(do_not_specialize=["m_prod"])
def _sddmm_edge_parallel_k1_2d_kernel(
    a_ptr,
    b_ptr,
    edge_dst_ptr,
    edge_src_ptr,
    out_ptr,
    m_prod,
    num_heads,
    BLOCK_H: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    h_block = tl.program_id(1).to(tl.int64)

    h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_mask = h_offs < num_heads

    dst = tl.load(edge_dst_ptr + e).to(tl.int64)
    src = tl.load(edge_src_ptr + e).to(tl.int64)

    m_prod_i64 = tl.cast(m_prod, tl.int64)
    num_heads_i64 = tl.cast(num_heads, tl.int64)

    a_node_base = dst * m_prod_i64 * num_heads_i64
    b_node_base = src * m_prod_i64 * num_heads_i64

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for m in range(0, m_prod):
        m_i64 = tl.cast(m, tl.int64)
        a_val = tl.load(a_ptr + a_node_base + m_i64 * num_heads_i64 + h_offs, mask=h_mask, other=0.0)
        b_val = tl.load(b_ptr + b_node_base + m_i64 * num_heads_i64 + h_offs, mask=h_mask, other=0.0)
        acc += a_val * b_val

    tl.store(out_ptr + e * num_heads_i64 + h_offs, acc, mask=h_mask)


@triton.jit(do_not_specialize=["num_edges", "m_prod", "h_blocks"])
def _sddmm_edge_parallel_k1_kernel(
    a_ptr,
    b_ptr,
    edge_dst_ptr,
    edge_src_ptr,
    out_ptr,
    num_edges,
    m_prod,
    num_heads,
    h_blocks,
    BLOCK_H: tl.constexpr,
):
    num_edges_i64 = tl.cast(num_edges, tl.int64)
    h_blocks_i64 = tl.cast(h_blocks, tl.int64)
    m_prod_i64 = tl.cast(m_prod, tl.int64)
    num_heads_i64 = tl.cast(num_heads, tl.int64)
    total_blocks = num_edges_i64 * h_blocks_i64
    stride = tl.num_programs(0).to(tl.int64)

    for pid in range(tl.program_id(0).to(tl.int64), total_blocks, stride):
        e = pid // h_blocks_i64
        h_block = pid % h_blocks_i64

        h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        h_mask = h_offs < num_heads

        dst = tl.load(edge_dst_ptr + e).to(tl.int64)
        src = tl.load(edge_src_ptr + e).to(tl.int64)

        a_node_base = dst * m_prod_i64 * num_heads_i64
        b_node_base = src * m_prod_i64 * num_heads_i64

        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for m in range(0, m_prod):
            m_i64 = tl.cast(m, tl.int64)
            a_val = tl.load(a_ptr + a_node_base + m_i64 * num_heads_i64 + h_offs, mask=h_mask, other=0.0)
            b_val = tl.load(b_ptr + b_node_base + m_i64 * num_heads_i64 + h_offs, mask=h_mask, other=0.0)
            acc += a_val * b_val

        tl.store(out_ptr + e * num_heads_i64 + h_offs, acc, mask=h_mask)


@triton.jit(do_not_specialize=["m_prod"])
def _sddmm_edge_parallel_general_2d_kernel(
    a_ptr,
    b_ptr,
    edge_dst_ptr,
    edge_src_ptr,
    out_ptr,
    m_prod,
    c_total,
    num_heads,
    k_dim,
    BLOCK_K: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    num_heads_i64 = tl.cast(num_heads, tl.int64)

    dst = tl.load(edge_dst_ptr + e).to(tl.int64)
    src = tl.load(edge_src_ptr + e).to(tl.int64)

    m_prod_i64 = tl.cast(m_prod, tl.int64)
    c_total_i64 = tl.cast(c_total, tl.int64)
    k_dim_i64 = tl.cast(k_dim, tl.int64)

    h_offset = h * k_dim_i64
    a_node_base = dst * m_prod_i64 * c_total_i64
    b_node_base = src * m_prod_i64 * c_total_i64

    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for m in range(0, m_prod):
        m_i64 = tl.cast(m, tl.int64)
        row_offset = m_i64 * c_total_i64 + h_offset
        for k_start in range(0, k_dim, BLOCK_K):
            k_offs = tl.cast(k_start, tl.int64) + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < k_dim_i64
            a_val = tl.load(a_ptr + a_node_base + row_offset + k_offs, mask=k_mask, other=0.0)
            b_val = tl.load(b_ptr + b_node_base + row_offset + k_offs, mask=k_mask, other=0.0)
            acc += a_val * b_val

    dot = tl.sum(acc, axis=0)
    tl.store(out_ptr + e * num_heads_i64 + h, dot)


@triton.jit(do_not_specialize=["num_edges", "m_prod"])
def _sddmm_edge_parallel_general_kernel(
    a_ptr,
    b_ptr,
    edge_dst_ptr,
    edge_src_ptr,
    out_ptr,
    num_edges,
    m_prod,
    c_total,
    num_heads,
    k_dim,
    BLOCK_K: tl.constexpr,
):
    num_edges_i64 = tl.cast(num_edges, tl.int64)
    num_heads_i64 = tl.cast(num_heads, tl.int64)
    m_prod_i64 = tl.cast(m_prod, tl.int64)
    c_total_i64 = tl.cast(c_total, tl.int64)
    k_dim_i64 = tl.cast(k_dim, tl.int64)
    total_blocks = num_edges_i64 * num_heads_i64
    stride = tl.num_programs(0).to(tl.int64)

    for pid in range(tl.program_id(0).to(tl.int64), total_blocks, stride):
        e = pid // num_heads_i64
        h = pid % num_heads_i64

        dst = tl.load(edge_dst_ptr + e).to(tl.int64)
        src = tl.load(edge_src_ptr + e).to(tl.int64)

        h_offset = h * k_dim_i64
        a_node_base = dst * m_prod_i64 * c_total_i64
        b_node_base = src * m_prod_i64 * c_total_i64

        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for m in range(0, m_prod):
            m_i64 = tl.cast(m, tl.int64)
            row_offset = m_i64 * c_total_i64 + h_offset
            for k_start in range(0, k_dim, BLOCK_K):
                k_offs = tl.cast(k_start, tl.int64) + tl.arange(0, BLOCK_K).to(tl.int64)
                k_mask = k_offs < k_dim_i64
                a_val = tl.load(a_ptr + a_node_base + row_offset + k_offs, mask=k_mask, other=0.0)
                b_val = tl.load(b_ptr + b_node_base + row_offset + k_offs, mask=k_mask, other=0.0)
                acc += a_val * b_val

        dot = tl.sum(acc, axis=0)
        tl.store(out_ptr + e * num_heads_i64 + h, dot)


def sddmm_triton_forward(
    a: Tensor,
    b: Tensor,
    edge_dst: Tensor,
    edge_src: Tensor,
    row_ptr: Tensor,
    num_heads: int,
) -> Tensor:
    num_edges = edge_dst.shape[0]
    num_dst = row_ptr.shape[0] - 1
    m_dims = a.shape[1:-1]
    m_prod = math.prod(m_dims) if m_dims else 1
    c_total = a.shape[-1]
    k_dim = c_total // num_heads

    if num_edges == 0 or m_prod == 0 or c_total == 0:
        return torch.zeros((num_edges, num_heads), dtype=a.dtype, device=a.device)

    out = torch.empty((num_edges, num_heads), dtype=a.dtype, device=a.device)
    a_c = a.contiguous()
    b_c = b.contiguous()
    edge_dst_c = edge_dst.contiguous()
    edge_src_c = edge_src.contiguous()
    row_ptr_c = row_ptr.contiguous()

    with torch.cuda.device(a.device):
        if k_dim == 1 and m_prod <= 16 and num_dst > 0:
            block_m = triton.next_power_of_2(m_prod)
            block_h = min(32, triton.next_power_of_2(num_heads))
            h_blocks = triton.cdiv(num_heads, block_h)
            if num_dst <= _CUDA_MAX_GRID_X and h_blocks <= _CUDA_MAX_GRID_YZ:
                _sddmm_node_pinned_k1_2d_kernel[(num_dst, h_blocks)](
                    a_c,
                    b_c,
                    edge_src_c,
                    row_ptr_c,
                    out,
                    m_prod,
                    num_heads,
                    BLOCK_M=block_m,
                    BLOCK_H=block_h,
                    num_warps=1,
                )
            else:
                _sddmm_node_pinned_k1_kernel[_grid_1d(num_dst * h_blocks)](
                    a_c,
                    b_c,
                    edge_src_c,
                    row_ptr_c,
                    out,
                    num_dst,
                    m_prod,
                    num_heads,
                    h_blocks,
                    BLOCK_M=block_m,
                    BLOCK_H=block_h,
                    num_warps=1,
                )
        elif k_dim == 1:
            block_h = min(64, triton.next_power_of_2(num_heads))
            h_blocks = triton.cdiv(num_heads, block_h)
            num_warps = 2 if block_h >= 64 else 1
            if num_edges <= _CUDA_MAX_GRID_X and h_blocks <= _CUDA_MAX_GRID_YZ:
                _sddmm_edge_parallel_k1_2d_kernel[(num_edges, h_blocks)](
                    a_c,
                    b_c,
                    edge_dst_c,
                    edge_src_c,
                    out,
                    m_prod,
                    num_heads,
                    BLOCK_H=block_h,
                    num_warps=num_warps,
                )
            else:
                _sddmm_edge_parallel_k1_kernel[_grid_1d(num_edges * h_blocks)](
                    a_c,
                    b_c,
                    edge_dst_c,
                    edge_src_c,
                    out,
                    num_edges,
                    m_prod,
                    num_heads,
                    h_blocks,
                    BLOCK_H=block_h,
                    num_warps=num_warps,
                )
        else:
            block_k = min(64, triton.next_power_of_2(k_dim))
            if num_edges <= _CUDA_MAX_GRID_X and num_heads <= _CUDA_MAX_GRID_YZ:
                _sddmm_edge_parallel_general_2d_kernel[(num_edges, num_heads)](
                    a_c,
                    b_c,
                    edge_dst_c,
                    edge_src_c,
                    out,
                    m_prod,
                    c_total,
                    num_heads,
                    k_dim,
                    BLOCK_K=block_k,
                )
            else:
                _sddmm_edge_parallel_general_kernel[_grid_1d(num_edges * num_heads)](
                    a_c,
                    b_c,
                    edge_dst_c,
                    edge_src_c,
                    out,
                    num_edges,
                    m_prod,
                    c_total,
                    num_heads,
                    k_dim,
                    BLOCK_K=block_k,
                )
    return out
