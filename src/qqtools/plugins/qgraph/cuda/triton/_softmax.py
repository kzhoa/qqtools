from __future__ import annotations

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
def _csr_softmax_std_fwd_2d_kernel(
    logits_ptr,
    row_ptr_ptr,
    out_ptr,
    num_heads,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_block = tl.program_id(1).to(tl.int64)

    h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_mask = h_offs < num_heads
    num_heads_i64 = tl.cast(num_heads, tl.int64)

    row_start = tl.load(row_ptr_ptr + row).to(tl.int64)
    row_end = tl.load(row_ptr_ptr + row + 1).to(tl.int64)
    if row_start >= row_end:
        return

    neg_inf = float("-inf")
    row_max = tl.full((BLOCK_H,), neg_inf, dtype=tl.float32)
    valid = tl.zeros((BLOCK_H,), dtype=tl.int1)

    for e in range(row_start, row_end):
        z = tl.load(logits_ptr + e * num_heads_i64 + h_offs, mask=h_mask, other=neg_inf)
        active = h_mask & (z > neg_inf)
        row_max = tl.maximum(row_max, tl.where(active, z, neg_inf))
        valid = valid | active

    row_max_safe = tl.where(valid, row_max, 0.0)
    denom = tl.zeros((BLOCK_H,), dtype=tl.float64)
    for e in range(row_start, row_end):
        z = tl.load(logits_ptr + e * num_heads_i64 + h_offs, mask=h_mask, other=neg_inf)
        active = h_mask & (z > neg_inf)
        term = tl.where(active, tl.exp(tl.where(active, z - row_max_safe, 0.0)), 0.0)
        denom += term.to(tl.float64)

    denom_f32 = denom.to(tl.float32)
    inv_denom = tl.where(valid & (denom_f32 > 0.0), 1.0 / tl.maximum(denom_f32, 1e-38), 0.0)
    for e in range(row_start, row_end):
        z = tl.load(logits_ptr + e * num_heads_i64 + h_offs, mask=h_mask, other=neg_inf)
        active = h_mask & (z > neg_inf)
        p = tl.where(active & valid, tl.exp(tl.where(active, z - row_max_safe, 0.0)) * inv_denom, 0.0)
        tl.store(out_ptr + e * num_heads_i64 + h_offs, p, mask=h_mask)


@triton.jit(do_not_specialize=["num_dst", "h_blocks"])
def _csr_softmax_std_fwd_kernel(
    logits_ptr,
    row_ptr_ptr,
    out_ptr,
    num_dst,
    num_heads,
    h_blocks,
    BLOCK_H: tl.constexpr,
):
    num_dst_i64 = tl.cast(num_dst, tl.int64)
    h_blocks_i64 = tl.cast(h_blocks, tl.int64)
    num_heads_i64 = tl.cast(num_heads, tl.int64)
    total_blocks = num_dst_i64 * h_blocks_i64
    stride = tl.num_programs(0).to(tl.int64)
    neg_inf = float("-inf")

    for pid in range(tl.program_id(0).to(tl.int64), total_blocks, stride):
        row = pid // h_blocks_i64
        h_block = pid % h_blocks_i64

        row_start = tl.load(row_ptr_ptr + row).to(tl.int64)
        row_end = tl.load(row_ptr_ptr + row + 1).to(tl.int64)
        if row_start < row_end:
            h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
            h_mask = h_offs < num_heads

            row_max = tl.full((BLOCK_H,), neg_inf, dtype=tl.float32)
            valid = tl.zeros((BLOCK_H,), dtype=tl.int1)

            for e in range(row_start, row_end):
                z = tl.load(logits_ptr + e * num_heads_i64 + h_offs, mask=h_mask, other=neg_inf)
                active = h_mask & (z > neg_inf)
                row_max = tl.maximum(row_max, tl.where(active, z, neg_inf))
                valid = valid | active

            row_max_safe = tl.where(valid, row_max, 0.0)
            denom = tl.zeros((BLOCK_H,), dtype=tl.float64)
            for e in range(row_start, row_end):
                z = tl.load(logits_ptr + e * num_heads_i64 + h_offs, mask=h_mask, other=neg_inf)
                active = h_mask & (z > neg_inf)
                term = tl.where(active, tl.exp(tl.where(active, z - row_max_safe, 0.0)), 0.0)
                denom += term.to(tl.float64)

            denom_f32 = denom.to(tl.float32)
            inv_denom = tl.where(valid & (denom_f32 > 0.0), 1.0 / tl.maximum(denom_f32, 1e-38), 0.0)
            for e in range(row_start, row_end):
                z = tl.load(logits_ptr + e * num_heads_i64 + h_offs, mask=h_mask, other=neg_inf)
                active = h_mask & (z > neg_inf)
                p = tl.where(active & valid, tl.exp(tl.where(active, z - row_max_safe, 0.0)) * inv_denom, 0.0)
                tl.store(out_ptr + e * num_heads_i64 + h_offs, p, mask=h_mask)


@triton.jit
def _csr_softmax_std_bwd_2d_kernel(
    p_ptr,
    grad_out_ptr,
    row_ptr_ptr,
    out_ptr,
    num_heads,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_block = tl.program_id(1).to(tl.int64)

    h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_mask = h_offs < num_heads
    num_heads_i64 = tl.cast(num_heads, tl.int64)

    row_start = tl.load(row_ptr_ptr + row).to(tl.int64)
    row_end = tl.load(row_ptr_ptr + row + 1).to(tl.int64)
    if row_start >= row_end:
        return

    s = tl.zeros((BLOCK_H,), dtype=tl.float64)
    for e in range(row_start, row_end):
        off = e * num_heads_i64 + h_offs
        p = tl.load(p_ptr + off, mask=h_mask, other=0.0)
        g = tl.load(grad_out_ptr + off, mask=h_mask, other=0.0)
        s += (p * g).to(tl.float64)

    s_f32 = s.to(tl.float32)
    for e in range(row_start, row_end):
        off = e * num_heads_i64 + h_offs
        p = tl.load(p_ptr + off, mask=h_mask, other=0.0)
        g = tl.load(grad_out_ptr + off, mask=h_mask, other=0.0)
        tl.store(out_ptr + off, p * (g - s_f32), mask=h_mask)


@triton.jit(do_not_specialize=["num_dst", "h_blocks"])
def _csr_softmax_std_bwd_kernel(
    p_ptr,
    grad_out_ptr,
    row_ptr_ptr,
    out_ptr,
    num_dst,
    num_heads,
    h_blocks,
    BLOCK_H: tl.constexpr,
):
    num_dst_i64 = tl.cast(num_dst, tl.int64)
    h_blocks_i64 = tl.cast(h_blocks, tl.int64)
    num_heads_i64 = tl.cast(num_heads, tl.int64)
    total_blocks = num_dst_i64 * h_blocks_i64
    stride = tl.num_programs(0).to(tl.int64)

    for pid in range(tl.program_id(0).to(tl.int64), total_blocks, stride):
        row = pid // h_blocks_i64
        h_block = pid % h_blocks_i64

        row_start = tl.load(row_ptr_ptr + row).to(tl.int64)
        row_end = tl.load(row_ptr_ptr + row + 1).to(tl.int64)
        if row_start < row_end:
            h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
            h_mask = h_offs < num_heads

            s = tl.zeros((BLOCK_H,), dtype=tl.float64)
            for e in range(row_start, row_end):
                off = e * num_heads_i64 + h_offs
                p = tl.load(p_ptr + off, mask=h_mask, other=0.0)
                g = tl.load(grad_out_ptr + off, mask=h_mask, other=0.0)
                s += (p * g).to(tl.float64)

            s_f32 = s.to(tl.float32)
            for e in range(row_start, row_end):
                off = e * num_heads_i64 + h_offs
                p = tl.load(p_ptr + off, mask=h_mask, other=0.0)
                g = tl.load(grad_out_ptr + off, mask=h_mask, other=0.0)
                tl.store(out_ptr + off, p * (g - s_f32), mask=h_mask)


@triton.jit
def _csr_softmax_weighted_fwd_2d_kernel(
    logits_ptr,
    edge_weight_ptr,
    sink_logit_ptr,
    row_ptr_ptr,
    p_ptr,
    tilde_lse_ptr,
    row_shift_ptr,
    valid_row_ptr,
    num_heads,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_BROADCAST: tl.constexpr,
    SINK_MODE: tl.constexpr,  # 0: none, 1: scalar (), 2: per-head (H,), 3: per-row-head (N, H)
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_block = tl.program_id(1).to(tl.int64)

    h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_mask = h_offs < num_heads
    num_heads_i64 = tl.cast(num_heads, tl.int64)

    row_start = tl.load(row_ptr_ptr + row).to(tl.int64)
    row_end = tl.load(row_ptr_ptr + row + 1).to(tl.int64)

    neg_inf = float("-inf")
    if SINK_MODE == 1:
        b_scalar = tl.load(sink_logit_ptr)
        b_val = tl.full((BLOCK_H,), b_scalar, dtype=tl.float32)
        s_act = h_mask & (b_val > neg_inf)
    elif SINK_MODE == 2:
        b_val = tl.load(sink_logit_ptr + h_offs, mask=h_mask, other=neg_inf)
        s_act = h_mask & (b_val > neg_inf)
    elif SINK_MODE == 3:
        b_val = tl.load(sink_logit_ptr + row * num_heads_i64 + h_offs, mask=h_mask, other=neg_inf)
        s_act = h_mask & (b_val > neg_inf)
    else:
        b_val = tl.full((BLOCK_H,), neg_inf, dtype=tl.float32)
        s_act = tl.zeros((BLOCK_H,), dtype=tl.int1)

    # Stage 1: raw-logit reference shift a_{i,h}
    a_i = tl.where(s_act, b_val, neg_inf)
    valid = s_act

    for e in range(row_start, row_end):
        off = e * num_heads_i64 + h_offs
        z = tl.load(logits_ptr + off, mask=h_mask, other=neg_inf)
        if HAS_WEIGHT:
            if WEIGHT_BROADCAST:
                c = tl.full((BLOCK_H,), tl.load(edge_weight_ptr + e), dtype=tl.float32)
            else:
                c = tl.load(edge_weight_ptr + off, mask=h_mask, other=0.0)
            a_mask = h_mask & (c > 0.0) & (z > neg_inf)
        else:
            a_mask = h_mask & (z > neg_inf)
        a_i = tl.maximum(a_i, tl.where(a_mask, z, neg_inf))
        valid = valid | a_mask

    a_safe = tl.where(valid, a_i, 0.0)
    row_out_off = row * num_heads_i64 + h_offs
    tl.store(row_shift_ptr + row_out_off, a_safe, mask=h_mask)
    tl.store(valid_row_ptr + row_out_off, valid, mask=h_mask)

    # Stage 2: centered effective log-masses v_e = (z_e - a_i) + log(c_e)
    v_b = tl.where(s_act, b_val - a_safe, neg_inf)
    v_max = v_b
    for e in range(row_start, row_end):
        off = e * num_heads_i64 + h_offs
        z = tl.load(logits_ptr + off, mask=h_mask, other=neg_inf)
        if HAS_WEIGHT:
            if WEIGHT_BROADCAST:
                c = tl.full((BLOCK_H,), tl.load(edge_weight_ptr + e), dtype=tl.float32)
            else:
                c = tl.load(edge_weight_ptr + off, mask=h_mask, other=0.0)
            a_mask = h_mask & (c > 0.0) & (z > neg_inf)
            safe_c = tl.where(a_mask, c, 1.0)
            v_e = tl.where(a_mask, (z - a_safe) + tl.log(safe_c), neg_inf)
        else:
            a_mask = h_mask & (z > neg_inf)
            v_e = tl.where(a_mask, z - a_safe, neg_inf)
        v_max = tl.maximum(v_max, v_e)

    v_max_safe = tl.where(valid, v_max, 0.0)
    sum_exp = tl.where(s_act, tl.exp(tl.where(s_act, v_b - v_max_safe, 0.0)), 0.0).to(tl.float64)
    for e in range(row_start, row_end):
        off = e * num_heads_i64 + h_offs
        z = tl.load(logits_ptr + off, mask=h_mask, other=neg_inf)
        if HAS_WEIGHT:
            if WEIGHT_BROADCAST:
                c = tl.full((BLOCK_H,), tl.load(edge_weight_ptr + e), dtype=tl.float32)
            else:
                c = tl.load(edge_weight_ptr + off, mask=h_mask, other=0.0)
            a_mask = h_mask & (c > 0.0) & (z > neg_inf)
            safe_c = tl.where(a_mask, c, 1.0)
            v_e = tl.where(a_mask, (z - a_safe) + tl.log(safe_c), neg_inf)
        else:
            a_mask = h_mask & (z > neg_inf)
            v_e = tl.where(a_mask, z - a_safe, neg_inf)
        term = tl.where(a_mask, tl.exp(tl.where(a_mask, v_e - v_max_safe, 0.0)), 0.0)
        sum_exp += term.to(tl.float64)

    sum_exp_f32 = sum_exp.to(tl.float32)
    l_i = tl.where(valid, v_max_safe + tl.log(tl.maximum(sum_exp_f32, 1e-38)), 0.0)
    tl.store(tilde_lse_ptr + row_out_off, l_i, mask=h_mask)

    for e in range(row_start, row_end):
        off = e * num_heads_i64 + h_offs
        z = tl.load(logits_ptr + off, mask=h_mask, other=neg_inf)
        if HAS_WEIGHT:
            if WEIGHT_BROADCAST:
                c = tl.full((BLOCK_H,), tl.load(edge_weight_ptr + e), dtype=tl.float32)
            else:
                c = tl.load(edge_weight_ptr + off, mask=h_mask, other=0.0)
            a_mask = h_mask & (c > 0.0) & (z > neg_inf)
            safe_c = tl.where(a_mask, c, 1.0)
            v_e = tl.where(a_mask, (z - a_safe) + tl.log(safe_c), neg_inf)
        else:
            a_mask = h_mask & (z > neg_inf)
            v_e = tl.where(a_mask, z - a_safe, neg_inf)
        p = tl.where(a_mask, tl.exp(tl.where(a_mask, v_e - l_i, 0.0)), 0.0)
        tl.store(p_ptr + off, p, mask=h_mask)


@triton.jit(do_not_specialize=["num_dst", "h_blocks"])
def _csr_softmax_weighted_fwd_kernel(
    logits_ptr,
    edge_weight_ptr,
    sink_logit_ptr,
    row_ptr_ptr,
    p_ptr,
    tilde_lse_ptr,
    row_shift_ptr,
    valid_row_ptr,
    num_dst,
    num_heads,
    h_blocks,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_BROADCAST: tl.constexpr,
    SINK_MODE: tl.constexpr,  # 0: none, 1: scalar (), 2: per-head (H,), 3: per-row-head (N, H)
    BLOCK_H: tl.constexpr,
):
    num_dst_i64 = tl.cast(num_dst, tl.int64)
    h_blocks_i64 = tl.cast(h_blocks, tl.int64)
    num_heads_i64 = tl.cast(num_heads, tl.int64)
    total_blocks = num_dst_i64 * h_blocks_i64
    stride = tl.num_programs(0).to(tl.int64)
    neg_inf = float("-inf")

    for pid in range(tl.program_id(0).to(tl.int64), total_blocks, stride):
        row = pid // h_blocks_i64
        h_block = pid % h_blocks_i64

        h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        h_mask = h_offs < num_heads

        row_start = tl.load(row_ptr_ptr + row).to(tl.int64)
        row_end = tl.load(row_ptr_ptr + row + 1).to(tl.int64)

        if SINK_MODE == 1:
            b_scalar = tl.load(sink_logit_ptr)
            b_val = tl.full((BLOCK_H,), b_scalar, dtype=tl.float32)
            s_act = h_mask & (b_val > neg_inf)
        elif SINK_MODE == 2:
            b_val = tl.load(sink_logit_ptr + h_offs, mask=h_mask, other=neg_inf)
            s_act = h_mask & (b_val > neg_inf)
        elif SINK_MODE == 3:
            b_val = tl.load(sink_logit_ptr + row * num_heads_i64 + h_offs, mask=h_mask, other=neg_inf)
            s_act = h_mask & (b_val > neg_inf)
        else:
            b_val = tl.full((BLOCK_H,), neg_inf, dtype=tl.float32)
            s_act = tl.zeros((BLOCK_H,), dtype=tl.int1)

        # Stage 1: raw-logit reference shift a_{i,h}
        a_i = tl.where(s_act, b_val, neg_inf)
        valid = s_act

        for e in range(row_start, row_end):
            off = e * num_heads_i64 + h_offs
            z = tl.load(logits_ptr + off, mask=h_mask, other=neg_inf)
            if HAS_WEIGHT:
                if WEIGHT_BROADCAST:
                    c = tl.full((BLOCK_H,), tl.load(edge_weight_ptr + e), dtype=tl.float32)
                else:
                    c = tl.load(edge_weight_ptr + off, mask=h_mask, other=0.0)
                a_mask = h_mask & (c > 0.0) & (z > neg_inf)
            else:
                a_mask = h_mask & (z > neg_inf)
            a_i = tl.maximum(a_i, tl.where(a_mask, z, neg_inf))
            valid = valid | a_mask

        a_safe = tl.where(valid, a_i, 0.0)
        row_out_off = row * num_heads_i64 + h_offs
        tl.store(row_shift_ptr + row_out_off, a_safe, mask=h_mask)
        tl.store(valid_row_ptr + row_out_off, valid, mask=h_mask)

        # Stage 2: centered effective log-masses v_e = (z_e - a_i) + log(c_e)
        v_b = tl.where(s_act, b_val - a_safe, neg_inf)
        v_max = v_b
        for e in range(row_start, row_end):
            off = e * num_heads_i64 + h_offs
            z = tl.load(logits_ptr + off, mask=h_mask, other=neg_inf)
            if HAS_WEIGHT:
                if WEIGHT_BROADCAST:
                    c = tl.full((BLOCK_H,), tl.load(edge_weight_ptr + e), dtype=tl.float32)
                else:
                    c = tl.load(edge_weight_ptr + off, mask=h_mask, other=0.0)
                a_mask = h_mask & (c > 0.0) & (z > neg_inf)
                safe_c = tl.where(a_mask, c, 1.0)
                v_e = tl.where(a_mask, (z - a_safe) + tl.log(safe_c), neg_inf)
            else:
                a_mask = h_mask & (z > neg_inf)
                v_e = tl.where(a_mask, z - a_safe, neg_inf)
            v_max = tl.maximum(v_max, v_e)

        v_max_safe = tl.where(valid, v_max, 0.0)
        sum_exp = tl.where(s_act, tl.exp(tl.where(s_act, v_b - v_max_safe, 0.0)), 0.0).to(tl.float64)
        for e in range(row_start, row_end):
            off = e * num_heads_i64 + h_offs
            z = tl.load(logits_ptr + off, mask=h_mask, other=neg_inf)
            if HAS_WEIGHT:
                if WEIGHT_BROADCAST:
                    c = tl.full((BLOCK_H,), tl.load(edge_weight_ptr + e), dtype=tl.float32)
                else:
                    c = tl.load(edge_weight_ptr + off, mask=h_mask, other=0.0)
                a_mask = h_mask & (c > 0.0) & (z > neg_inf)
                safe_c = tl.where(a_mask, c, 1.0)
                v_e = tl.where(a_mask, (z - a_safe) + tl.log(safe_c), neg_inf)
            else:
                a_mask = h_mask & (z > neg_inf)
                v_e = tl.where(a_mask, z - a_safe, neg_inf)
            term = tl.where(a_mask, tl.exp(tl.where(a_mask, v_e - v_max_safe, 0.0)), 0.0)
            sum_exp += term.to(tl.float64)

        sum_exp_f32 = sum_exp.to(tl.float32)
        l_i = tl.where(valid, v_max_safe + tl.log(tl.maximum(sum_exp_f32, 1e-38)), 0.0)
        tl.store(tilde_lse_ptr + row_out_off, l_i, mask=h_mask)

        for e in range(row_start, row_end):
            off = e * num_heads_i64 + h_offs
            z = tl.load(logits_ptr + off, mask=h_mask, other=neg_inf)
            if HAS_WEIGHT:
                if WEIGHT_BROADCAST:
                    c = tl.full((BLOCK_H,), tl.load(edge_weight_ptr + e), dtype=tl.float32)
                else:
                    c = tl.load(edge_weight_ptr + off, mask=h_mask, other=0.0)
                a_mask = h_mask & (c > 0.0) & (z > neg_inf)
                safe_c = tl.where(a_mask, c, 1.0)
                v_e = tl.where(a_mask, (z - a_safe) + tl.log(safe_c), neg_inf)
            else:
                a_mask = h_mask & (z > neg_inf)
                v_e = tl.where(a_mask, z - a_safe, neg_inf)
            p = tl.where(a_mask, tl.exp(tl.where(a_mask, v_e - l_i, 0.0)), 0.0)
            tl.store(p_ptr + off, p, mask=h_mask)


def _softmax_num_warps(block_h: int) -> int:
    if block_h <= 32:
        return 1
    if block_h <= 64:
        return 2
    return 4


def softmax_std_triton_forward(logits: Tensor, row_ptr: Tensor) -> Tensor:
    num_edges, num_heads = logits.shape
    num_dst = row_ptr.shape[0] - 1
    if num_edges == 0 or num_dst == 0 or num_heads == 0:
        return torch.zeros((num_edges, num_heads), dtype=logits.dtype, device=logits.device)

    out = torch.empty((num_edges, num_heads), dtype=logits.dtype, device=logits.device)
    z_c = logits.contiguous()
    row_ptr_c = row_ptr.contiguous()
    block_h = min(128, triton.next_power_of_2(num_heads))
    h_blocks = triton.cdiv(num_heads, block_h)
    nw = _softmax_num_warps(block_h)

    with torch.cuda.device(logits.device):
        if num_dst <= _CUDA_MAX_GRID_X and h_blocks <= _CUDA_MAX_GRID_YZ:
            _csr_softmax_std_fwd_2d_kernel[(num_dst, h_blocks)](
                z_c,
                row_ptr_c,
                out,
                num_heads,
                BLOCK_H=block_h,
                num_warps=nw,
            )
        else:
            _csr_softmax_std_fwd_kernel[_grid_1d(num_dst * h_blocks)](
                z_c,
                row_ptr_c,
                out,
                num_dst,
                num_heads,
                h_blocks,
                BLOCK_H=block_h,
                num_warps=nw,
            )
    return out


def softmax_std_triton_backward(p: Tensor, grad_out: Tensor, row_ptr: Tensor) -> Tensor:
    num_edges, num_heads = p.shape
    num_dst = row_ptr.shape[0] - 1
    if num_edges == 0 or num_dst == 0 or num_heads == 0:
        return torch.zeros((num_edges, num_heads), dtype=p.dtype, device=p.device)

    out = torch.empty((num_edges, num_heads), dtype=p.dtype, device=p.device)
    p_c = p.contiguous()
    g_c = grad_out.contiguous()
    row_ptr_c = row_ptr.contiguous()
    block_h = min(128, triton.next_power_of_2(num_heads))
    h_blocks = triton.cdiv(num_heads, block_h)
    nw = _softmax_num_warps(block_h)

    with torch.cuda.device(p.device):
        if num_dst <= _CUDA_MAX_GRID_X and h_blocks <= _CUDA_MAX_GRID_YZ:
            _csr_softmax_std_bwd_2d_kernel[(num_dst, h_blocks)](
                p_c,
                g_c,
                row_ptr_c,
                out,
                num_heads,
                BLOCK_H=block_h,
                num_warps=nw,
            )
        else:
            _csr_softmax_std_bwd_kernel[_grid_1d(num_dst * h_blocks)](
                p_c,
                g_c,
                row_ptr_c,
                out,
                num_dst,
                num_heads,
                h_blocks,
                BLOCK_H=block_h,
                num_warps=nw,
            )
    return out


def softmax_weighted_triton_forward(
    logits: Tensor,
    edge_weight: Tensor | None,
    sink_logit: Tensor | None,
    row_ptr: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    num_edges, num_heads = logits.shape
    num_dst = row_ptr.shape[0] - 1
    dtype = logits.dtype
    device = logits.device

    if num_dst == 0 or num_heads == 0:
        return (
            torch.zeros((num_edges, num_heads), dtype=dtype, device=device),
            torch.zeros((num_dst, num_heads), dtype=dtype, device=device),
            torch.zeros((num_dst, num_heads), dtype=dtype, device=device),
            torch.zeros((num_dst, num_heads), dtype=torch.bool, device=device),
        )

    p = torch.empty((num_edges, num_heads), dtype=dtype, device=device)
    tilde_lse = torch.empty((num_dst, num_heads), dtype=dtype, device=device)
    row_shift = torch.empty((num_dst, num_heads), dtype=dtype, device=device)
    valid_row = torch.empty((num_dst, num_heads), dtype=torch.bool, device=device)

    z_c = logits.contiguous()
    row_ptr_c = row_ptr.contiguous()

    has_weight = edge_weight is not None
    if edge_weight is not None:
        w_c = edge_weight.contiguous()
        weight_broadcast = edge_weight.ndim == 1 or edge_weight.shape[1] == 1
    else:
        w_c = z_c  # dummy non-null pointer (never dereferenced when HAS_WEIGHT=False)
        weight_broadcast = False

    if sink_logit is None:
        s_c = z_c  # dummy non-null pointer
        sink_mode = 0
    else:
        s_c = sink_logit.contiguous()
        if sink_logit.ndim == 0:
            sink_mode = 1
        elif sink_logit.ndim == 1:
            sink_mode = 2
        else:
            sink_mode = 3

    block_h = min(128, triton.next_power_of_2(num_heads))
    h_blocks = triton.cdiv(num_heads, block_h)
    nw = _softmax_num_warps(block_h)

    with torch.cuda.device(device):
        if num_dst <= _CUDA_MAX_GRID_X and h_blocks <= _CUDA_MAX_GRID_YZ:
            _csr_softmax_weighted_fwd_2d_kernel[(num_dst, h_blocks)](
                z_c,
                w_c,
                s_c,
                row_ptr_c,
                p,
                tilde_lse,
                row_shift,
                valid_row,
                num_heads,
                HAS_WEIGHT=has_weight,
                WEIGHT_BROADCAST=weight_broadcast,
                SINK_MODE=sink_mode,
                BLOCK_H=block_h,
                num_warps=nw,
            )
        else:
            _csr_softmax_weighted_fwd_kernel[_grid_1d(num_dst * h_blocks)](
                z_c,
                w_c,
                s_c,
                row_ptr_c,
                p,
                tilde_lse,
                row_shift,
                valid_row,
                num_dst,
                num_heads,
                h_blocks,
                HAS_WEIGHT=has_weight,
                WEIGHT_BROADCAST=weight_broadcast,
                SINK_MODE=sink_mode,
                BLOCK_H=block_h,
                num_warps=nw,
            )
    return p, tilde_lse, row_shift, valid_row
