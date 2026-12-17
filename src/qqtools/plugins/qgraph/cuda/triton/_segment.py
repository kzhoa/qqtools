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


@triton.jit
def _csr_segment_sum_2d_kernel(
    edge_feat_ptr,
    row_ptr_ptr,
    out_ptr,
    d_total,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d_block = tl.program_id(1).to(tl.int64)

    d_offs = d_block * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < d_total

    row_start = tl.load(row_ptr_ptr + row).to(tl.int64)
    row_end = tl.load(row_ptr_ptr + row + 1).to(tl.int64)

    d_total_i64 = tl.cast(d_total, tl.int64)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for e in range(row_start, row_end):
        acc += tl.load(edge_feat_ptr + e * d_total_i64 + d_offs, mask=d_mask, other=0.0)

    tl.store(out_ptr + row * d_total_i64 + d_offs, acc, mask=d_mask)


@triton.jit(do_not_specialize=["num_dst", "d_blocks"])
def _csr_segment_sum_kernel(
    edge_feat_ptr,
    row_ptr_ptr,
    out_ptr,
    num_dst,
    d_total,
    d_blocks,
    BLOCK_D: tl.constexpr,
):
    num_dst_i64 = tl.cast(num_dst, tl.int64)
    d_blocks_i64 = tl.cast(d_blocks, tl.int64)
    d_total_i64 = tl.cast(d_total, tl.int64)
    total_blocks = num_dst_i64 * d_blocks_i64
    stride = tl.num_programs(0).to(tl.int64)

    for pid in range(tl.program_id(0).to(tl.int64), total_blocks, stride):
        row = pid // d_blocks_i64
        d_block = pid % d_blocks_i64

        d_offs = d_block * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < d_total

        row_start = tl.load(row_ptr_ptr + row).to(tl.int64)
        row_end = tl.load(row_ptr_ptr + row + 1).to(tl.int64)

        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for e in range(row_start, row_end):
            acc += tl.load(edge_feat_ptr + e * d_total_i64 + d_offs, mask=d_mask, other=0.0)

        tl.store(out_ptr + row * d_total_i64 + d_offs, acc, mask=d_mask)


@triton.jit
def _csr_segment_gather_2d_kernel(
    node_feat_ptr,
    edge_dst_ptr,
    out_ptr,
    d_total,
    BLOCK_D: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    d_block = tl.program_id(1).to(tl.int64)

    d_offs = d_block * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < d_total

    dst = tl.load(edge_dst_ptr + e).to(tl.int64)
    d_total_i64 = tl.cast(d_total, tl.int64)
    val = tl.load(node_feat_ptr + dst * d_total_i64 + d_offs, mask=d_mask, other=0.0)
    tl.store(out_ptr + e * d_total_i64 + d_offs, val, mask=d_mask)


@triton.jit(do_not_specialize=["num_edges", "d_blocks"])
def _csr_segment_gather_kernel(
    node_feat_ptr,
    edge_dst_ptr,
    out_ptr,
    num_edges,
    d_total,
    d_blocks,
    BLOCK_D: tl.constexpr,
):
    num_edges_i64 = tl.cast(num_edges, tl.int64)
    d_blocks_i64 = tl.cast(d_blocks, tl.int64)
    d_total_i64 = tl.cast(d_total, tl.int64)
    total_blocks = num_edges_i64 * d_blocks_i64
    stride = tl.num_programs(0).to(tl.int64)

    for pid in range(tl.program_id(0).to(tl.int64), total_blocks, stride):
        e = pid // d_blocks_i64
        d_block = pid % d_blocks_i64

        d_offs = d_block * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < d_total

        dst = tl.load(edge_dst_ptr + e).to(tl.int64)
        val = tl.load(node_feat_ptr + dst * d_total_i64 + d_offs, mask=d_mask, other=0.0)
        tl.store(out_ptr + e * d_total_i64 + d_offs, val, mask=d_mask)


def segment_sum_triton_forward(
    edge_feat: Tensor,
    row_ptr: Tensor,
) -> Tensor:
    num_dst = row_ptr.shape[0] - 1
    num_edges = edge_feat.shape[0]
    trailing = edge_feat.shape[1:]
    d_total = math.prod(trailing) if trailing else 1

    if num_dst == 0 or num_edges == 0 or d_total == 0:
        return torch.zeros((num_dst, *trailing), dtype=edge_feat.dtype, device=edge_feat.device)

    out = torch.empty((num_dst, *trailing), dtype=edge_feat.dtype, device=edge_feat.device)
    x_c = edge_feat.contiguous()
    row_ptr_c = row_ptr.contiguous()
    block_d = min(256, triton.next_power_of_2(d_total))
    d_blocks = triton.cdiv(d_total, block_d)
    num_warps = 2

    with torch.cuda.device(edge_feat.device):
        if num_dst <= _CUDA_MAX_GRID_X and d_blocks <= _CUDA_MAX_GRID_YZ:
            _csr_segment_sum_2d_kernel[(num_dst, d_blocks)](
                x_c,
                row_ptr_c,
                out,
                d_total,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
        else:
            _csr_segment_sum_kernel[_grid_1d(num_dst * d_blocks)](
                x_c,
                row_ptr_c,
                out,
                num_dst,
                d_total,
                d_blocks,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
    return out


def segment_gather_triton_forward(
    node_feat: Tensor,
    edge_dst: Tensor,
) -> Tensor:
    num_edges = edge_dst.shape[0]
    trailing = node_feat.shape[1:]
    d_total = math.prod(trailing) if trailing else 1

    if num_edges == 0 or d_total == 0:
        return torch.zeros((num_edges, *trailing), dtype=node_feat.dtype, device=node_feat.device)

    out = torch.empty((num_edges, *trailing), dtype=node_feat.dtype, device=node_feat.device)
    x_c = node_feat.contiguous()
    edge_dst_c = edge_dst.contiguous()
    block_d = min(256, triton.next_power_of_2(d_total))
    d_blocks = triton.cdiv(d_total, block_d)
    num_warps = 2

    with torch.cuda.device(node_feat.device):
        if num_edges <= _CUDA_MAX_GRID_X and d_blocks <= _CUDA_MAX_GRID_YZ:
            _csr_segment_gather_2d_kernel[(num_edges, d_blocks)](
                x_c,
                edge_dst_c,
                out,
                d_total,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
        else:
            _csr_segment_gather_kernel[_grid_1d(num_edges * d_blocks)](
                x_c,
                edge_dst_c,
                out,
                num_edges,
                d_total,
                d_blocks,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
    return out
