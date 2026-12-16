from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit(do_not_specialize=["num_dst", "m_prod", "c_total", "num_heads", "k_dim", "c_blocks"])
def _spmm_fwd_kernel(
    weight_ptr,
    x_ptr,
    edge_src_ptr,
    row_ptr_ptr,
    out_ptr,
    num_dst,
    m_prod,
    c_total,
    num_heads,
    k_dim,
    c_blocks,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    m_prod_i64 = tl.cast(m_prod, tl.int64)
    c_blocks_i64 = tl.cast(c_blocks, tl.int64)
    c_block = pid % c_blocks_i64
    tmp = pid // c_blocks_i64
    m_idx = tmp % m_prod_i64
    row = tmp // m_prod_i64

    c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c_offs < c_total
    h_offs = c_offs // k_dim

    row_start = tl.load(row_ptr_ptr + row).to(tl.int64)
    row_end = tl.load(row_ptr_ptr + row + 1).to(tl.int64)

    c_total_i64 = tl.cast(c_total, tl.int64)
    num_heads_i64 = tl.cast(num_heads, tl.int64)

    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for e in range(row_start, row_end):
        src = tl.load(edge_src_ptr + e).to(tl.int64)
        w = tl.load(weight_ptr + e * num_heads_i64 + h_offs, mask=c_mask, other=0.0)
        x_base = (src * m_prod_i64 + m_idx) * c_total_i64
        xv = tl.load(x_ptr + x_base + c_offs, mask=c_mask, other=0.0)
        acc += w * xv

    out_base = (row * m_prod_i64 + m_idx) * c_total_i64
    tl.store(out_ptr + out_base + c_offs, acc, mask=c_mask)


@triton.jit(do_not_specialize=["num_dst", "m_prod", "c_total", "m_blocks", "c_blocks"])
def _spmm_fwd_tiled_k1_kernel(
    weight_ptr,
    x_ptr,
    edge_src_ptr,
    row_ptr_ptr,
    out_ptr,
    num_dst,
    m_prod,
    c_total,
    m_blocks,
    c_blocks,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    m_blocks_i64 = tl.cast(m_blocks, tl.int64)
    c_blocks_i64 = tl.cast(c_blocks, tl.int64)
    c_block = pid % c_blocks_i64
    tmp = pid // c_blocks_i64
    m_block = tmp % m_blocks_i64
    row = tmp // m_blocks_i64

    m_offs = m_block * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    m_mask = m_offs < m_prod
    c_mask = c_offs < c_total
    mc_mask = m_mask[:, None] & c_mask[None, :]

    row_start = tl.load(row_ptr_ptr + row).to(tl.int64)
    row_end = tl.load(row_ptr_ptr + row + 1).to(tl.int64)

    m_prod_i64 = tl.cast(m_prod, tl.int64)
    c_total_i64 = tl.cast(c_total, tl.int64)
    tile_offsets = m_offs[:, None] * c_total_i64 + c_offs[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32)
    for e in range(row_start, row_end):
        src = tl.load(edge_src_ptr + e).to(tl.int64)
        w = tl.load(weight_ptr + e * c_total_i64 + c_offs, mask=c_mask, other=0.0)
        x_base = src * m_prod_i64 * c_total_i64
        xv = tl.load(x_ptr + x_base + tile_offsets, mask=mc_mask, other=0.0)
        acc += xv * w[None, :]

    out_base = row * m_prod_i64 * c_total_i64
    tl.store(out_ptr + out_base + tile_offsets, acc, mask=mc_mask)


@triton.jit(do_not_specialize=["num_src", "m_prod", "c_total", "num_heads", "k_dim", "c_blocks"])
def _spmm_transpose_fwd_kernel(
    weight_ptr,
    x_ptr,
    col_dst_ptr,
    col_edge_ptr,
    col_ptr_ptr,
    out_ptr,
    num_src,
    m_prod,
    c_total,
    num_heads,
    k_dim,
    c_blocks,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    m_prod_i64 = tl.cast(m_prod, tl.int64)
    c_blocks_i64 = tl.cast(c_blocks, tl.int64)
    c_block = pid % c_blocks_i64
    tmp = pid // c_blocks_i64
    m_idx = tmp % m_prod_i64
    col = tmp // m_prod_i64

    c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c_offs < c_total
    h_offs = c_offs // k_dim

    col_start = tl.load(col_ptr_ptr + col).to(tl.int64)
    col_end = tl.load(col_ptr_ptr + col + 1).to(tl.int64)

    c_total_i64 = tl.cast(c_total, tl.int64)
    num_heads_i64 = tl.cast(num_heads, tl.int64)

    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for t in range(col_start, col_end):
        dst = tl.load(col_dst_ptr + t).to(tl.int64)
        e = tl.load(col_edge_ptr + t).to(tl.int64)
        w = tl.load(weight_ptr + e * num_heads_i64 + h_offs, mask=c_mask, other=0.0)
        x_base = (dst * m_prod_i64 + m_idx) * c_total_i64
        xv = tl.load(x_ptr + x_base + c_offs, mask=c_mask, other=0.0)
        acc += w * xv

    out_base = (col * m_prod_i64 + m_idx) * c_total_i64
    tl.store(out_ptr + out_base + c_offs, acc, mask=c_mask)


@triton.jit(do_not_specialize=["num_src", "m_prod", "c_total", "m_blocks", "c_blocks"])
def _spmm_transpose_fwd_tiled_k1_kernel(
    weight_ptr,
    x_ptr,
    col_dst_ptr,
    col_edge_ptr,
    col_ptr_ptr,
    out_ptr,
    num_src,
    m_prod,
    c_total,
    m_blocks,
    c_blocks,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    m_blocks_i64 = tl.cast(m_blocks, tl.int64)
    c_blocks_i64 = tl.cast(c_blocks, tl.int64)
    c_block = pid % c_blocks_i64
    tmp = pid // c_blocks_i64
    m_block = tmp % m_blocks_i64
    col = tmp // m_blocks_i64

    m_offs = m_block * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    m_mask = m_offs < m_prod
    c_mask = c_offs < c_total
    mc_mask = m_mask[:, None] & c_mask[None, :]

    col_start = tl.load(col_ptr_ptr + col).to(tl.int64)
    col_end = tl.load(col_ptr_ptr + col + 1).to(tl.int64)

    m_prod_i64 = tl.cast(m_prod, tl.int64)
    c_total_i64 = tl.cast(c_total, tl.int64)
    tile_offsets = m_offs[:, None] * c_total_i64 + c_offs[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32)
    for t in range(col_start, col_end):
        dst = tl.load(col_dst_ptr + t).to(tl.int64)
        e = tl.load(col_edge_ptr + t).to(tl.int64)
        w = tl.load(weight_ptr + e * c_total_i64 + c_offs, mask=c_mask, other=0.0)
        x_base = dst * m_prod_i64 * c_total_i64
        xv = tl.load(x_ptr + x_base + tile_offsets, mask=mc_mask, other=0.0)
        acc += xv * w[None, :]

    out_base = col * m_prod_i64 * c_total_i64
    tl.store(out_ptr + out_base + tile_offsets, acc, mask=mc_mask)


def _select_tiled_mc(num_nodes: int, m_prod: int, c_total: int) -> tuple[int, int]:
    max_m = 8 if num_nodes < 256 else 16
    block_m = min(max_m, triton.next_power_of_2(m_prod))
    block_c = min(128, triton.next_power_of_2(c_total), 1024 // block_m)
    return block_m, max(block_c, 1)


def spmm_triton_forward(
    weight: Tensor,
    x: Tensor,
    edge_src: Tensor,
    row_ptr: Tensor,
) -> Tensor:
    num_dst = row_ptr.shape[0] - 1
    num_edges = weight.shape[0]
    num_heads = weight.shape[1]
    m_dims = x.shape[1:-1]
    m_prod = math.prod(m_dims) if m_dims else 1
    c_total = x.shape[-1]
    k_dim = c_total // num_heads

    out = torch.zeros((num_dst, *m_dims, c_total), dtype=x.dtype, device=x.device)
    if num_dst == 0 or num_edges == 0 or m_prod == 0 or c_total == 0:
        return out

    w_c = weight.contiguous()
    x_c = x.contiguous()
    edge_src_c = edge_src.contiguous()
    row_ptr_c = row_ptr.contiguous()

    with torch.cuda.device(x.device):
        if k_dim == 1 and m_prod > 1:
            block_m, block_c = _select_tiled_mc(num_dst, m_prod, c_total)
            m_blocks = triton.cdiv(m_prod, block_m)
            c_blocks = triton.cdiv(c_total, block_c)
            grid = (num_dst * m_blocks * c_blocks,)
            _spmm_fwd_tiled_k1_kernel[grid](
                w_c,
                x_c,
                edge_src_c,
                row_ptr_c,
                out,
                num_dst,
                m_prod,
                c_total,
                m_blocks,
                c_blocks,
                BLOCK_M=block_m,
                BLOCK_C=block_c,
            )
        else:
            block_c = min(128, triton.next_power_of_2(c_total))
            c_blocks = triton.cdiv(c_total, block_c)
            grid = (num_dst * m_prod * c_blocks,)
            _spmm_fwd_kernel[grid](
                w_c,
                x_c,
                edge_src_c,
                row_ptr_c,
                out,
                num_dst,
                m_prod,
                c_total,
                num_heads,
                k_dim,
                c_blocks,
                BLOCK_C=block_c,
            )
    return out


def spmm_transpose_triton_forward(
    weight: Tensor,
    x: Tensor,
    col_dst: Tensor,
    col_edge: Tensor,
    col_ptr: Tensor,
) -> Tensor:
    num_src = col_ptr.shape[0] - 1
    num_edges = weight.shape[0]
    num_heads = weight.shape[1]
    m_dims = x.shape[1:-1]
    m_prod = math.prod(m_dims) if m_dims else 1
    c_total = x.shape[-1]
    k_dim = c_total // num_heads

    out = torch.zeros((num_src, *m_dims, c_total), dtype=x.dtype, device=x.device)
    if num_src == 0 or num_edges == 0 or m_prod == 0 or c_total == 0:
        return out

    w_c = weight.contiguous()
    x_c = x.contiguous()
    col_dst_c = col_dst.contiguous()
    col_edge_c = col_edge.contiguous()
    col_ptr_c = col_ptr.contiguous()

    with torch.cuda.device(x.device):
        if k_dim == 1 and m_prod > 1:
            block_m, block_c = _select_tiled_mc(num_src, m_prod, c_total)
            m_blocks = triton.cdiv(m_prod, block_m)
            c_blocks = triton.cdiv(c_total, block_c)
            grid = (num_src * m_blocks * c_blocks,)
            _spmm_transpose_fwd_tiled_k1_kernel[grid](
                w_c,
                x_c,
                col_dst_c,
                col_edge_c,
                col_ptr_c,
                out,
                num_src,
                m_prod,
                c_total,
                m_blocks,
                c_blocks,
                BLOCK_M=block_m,
                BLOCK_C=block_c,
            )
        else:
            block_c = min(128, triton.next_power_of_2(c_total))
            c_blocks = triton.cdiv(c_total, block_c)
            grid = (num_src * m_prod * c_blocks,)
            _spmm_transpose_fwd_kernel[grid](
                w_c,
                x_c,
                col_dst_c,
                col_edge_c,
                col_ptr_c,
                out,
                num_src,
                m_prod,
                c_total,
                num_heads,
                k_dim,
                c_blocks,
                BLOCK_C=block_c,
            )
    return out
