"""Exact tiled CUDA kNN search for Triton (FP32 2D-tiled sort + FP64 exact)."""

import torch
import triton
import triton.language as tl

from ..._knn import open_api
from .._knn import BLOCK as _BLOCK_VAL
from .._knn import SUPER as _SUPER_VAL
from .._knn import cuda_select
from .obc import _select as _sort_tile

BLOCK = tl.constexpr(_BLOCK_VAL)
SUPER = tl.constexpr(_SUPER_VAL)


@triton.jit
def _small_fp32(pos, order, start, end, out, counts, k, fill_value, B: tl.constexpr):
    t = tl.program_id(0)
    dst = tl.load(order + t)
    rank = tl.arange(0, B)
    lo = tl.load(start + t)
    hi = tl.load(end + t)
    src = lo + rank
    valid = (src < hi) & (src != t)
    dx = tl.load(pos + 3 * t) - tl.load(pos + 3 * src, valid, 0.0)
    dy = tl.load(pos + 3 * t + 1) - tl.load(pos + 3 * src + 1, valid, 0.0)
    dz = tl.load(pos + 3 * t + 2) - tl.load(pos + 3 * src + 2, valid, 0.0)
    d2 = dx * dx + dy * dy + dz * dz
    orig = tl.load(order + src, valid, 0).to(tl.uint64)
    key = (d2.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | orig
    score = tl.where(valid, ~key, tl.full((B,), 0, tl.uint64))
    sorted_scores = tl.sort(score, descending=True)
    degree = tl.minimum(k, hi - lo - 1)
    tl.store(counts + dst, degree)
    winners = tl.where(rank < degree, (~sorted_scores).to(tl.uint32).to(tl.int32), fill_value)
    tl.store(out + dst * k + rank, winners, rank < k)
    for off in range(B, k, B):
        col = off + rank
        tl.store(out + dst * k + col, fill_value, col < k)


@triton.jit
def _small_fp64(pos, order, start, end, out, counts, k, fill_value, B: tl.constexpr, LOG: tl.constexpr):
    t = tl.program_id(0)
    dst = tl.load(order + t)
    rank = tl.arange(0, B)
    lo = tl.load(start + t)
    hi = tl.load(end + t)
    src = lo + rank
    valid = (src < hi) & (src != t)
    dx = tl.load(pos + 3 * t) - tl.load(pos + 3 * src, valid, 0.0)
    dy = tl.load(pos + 3 * t + 1) - tl.load(pos + 3 * src + 1, valid, 0.0)
    dz = tl.load(pos + 3 * t + 2) - tl.load(pos + 3 * src + 2, valid, 0.0)
    ids = _sort_tile(dx * dx + dy * dy + dz * dz, src, valid, B, B, LOG)
    degree = tl.minimum(k, hi - lo - 1)
    tl.store(counts + dst, degree)
    winners = tl.where(rank < degree, tl.load(order + ids, rank < degree, 0).to(tl.int32), fill_value)
    tl.store(out + dst * k + rank, winners, rank < k)
    for off in range(B, k, B):
        col = off + rank
        tl.store(out + dst * k + col, fill_value, col < k)


@triton.jit
def _visit_block_fp32_2d(
    pos,
    order,
    b,
    n,
    t_idx,
    t_valid,
    tx,
    ty,
    tz,
    lo,
    hi,
    size,
    best,
    threshold,
    worst_d2,
    M: tl.constexpr,
    K_PAD: tl.constexpr,
    BUF: tl.constexpr,
):
    lane = tl.arange(0, BUF)
    src_j = tl.arange(0, BLOCK)
    src = b * BLOCK + src_j
    in_bounds = src < n
    sx = tl.load(pos + 3 * src, in_bounds, 0.0)
    sy = tl.load(pos + 3 * src + 1, in_bounds, 0.0)
    sz = tl.load(pos + 3 * src + 2, in_bounds, 0.0)
    orig = tl.load(order + src, in_bounds, 0).to(tl.uint64)

    dx = tx[:, None] - sx[None, :]
    dy = ty[:, None] - sy[None, :]
    dz = tz[:, None] - sz[None, :]
    d2 = dx * dx + dy * dy + dz * dz
    cand_valid = (
        t_valid[:, None]
        & (src[None, :] >= lo[:, None])
        & (src[None, :] < hi[:, None])
        & (src[None, :] != t_idx[:, None])
    )
    key = (d2.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | orig[None, :]
    score = tl.where(cand_valid, ~key, tl.full((M, BLOCK), 0, tl.uint64))

    if tl.max((tl.max(score, 1) > threshold).to(tl.int32), 0) != 0:
        # Place the 64 new scores into lanes [K_PAD .. K_PAD+63] and sort.
        shifted = tl.where(lane >= K_PAD, lane - K_PAD, 0)
        cand_col = tl.gather(score, tl.broadcast_to(shifted[None, :], (M, BUF)), axis=1)
        merged = tl.where(lane[None, :] < K_PAD, best, tl.where(lane[None, :] < K_PAD + BLOCK, cand_col, 0))
        best = tl.sort(merged, dim=1, descending=True)
        threshold = tl.max(tl.where(lane[None, :] == (size[:, None] - 1), best, 0), 1)
        worst_d2 = tl.where(
            threshold == 0,
            float("inf"),
            ((~threshold) >> 32).to(tl.uint32).to(tl.float32, bitcast=True),
        )
    return best, threshold, worst_d2


@triton.jit
def _search_fp32_2d(
    pos,
    order,
    start,
    end,
    boxes,
    super_boxes,
    out,
    counts,
    n,
    k,
    fill_value,
    M: tl.constexpr,
    K_PAD: tl.constexpr,
    BUF: tl.constexpr,
    HAS_BOXES: tl.constexpr,
    HAS_SUPER: tl.constexpr,
):
    pid = tl.program_id(0)
    m_lane = tl.arange(0, M)
    t_idx = pid * M + m_lane
    t_valid = t_idx < n
    dst = tl.load(order + t_idx, t_valid, 0)
    lo = tl.load(start + t_idx, t_valid, 0)
    hi = tl.load(end + t_idx, t_valid, 0)
    size = tl.where(t_valid, tl.minimum(k, hi - lo - 1), 0)
    tl.store(counts + dst, size, t_valid)

    tx = tl.load(pos + 3 * t_idx, t_valid, 0.0)
    ty = tl.load(pos + 3 * t_idx + 1, t_valid, 0.0)
    tz = tl.load(pos + 3 * t_idx + 2, t_valid, 0.0)

    active = t_valid & (size > 0)
    first_b = tl.where(active, lo // BLOCK, 0x7FFFFFFF)
    last_b = tl.where(active, (hi - 1) // BLOCK, -1)
    blk_first = tl.min(first_b, 0)
    blk_last = tl.max(last_b, 0)

    best = tl.full((M, BUF), 0, tl.uint64)
    threshold = tl.full((M,), 0, tl.uint64)
    worst_d2 = tl.where(active, float("inf"), -1.0)

    if blk_last >= blk_first:
        home_b = tl.minimum(tl.maximum((pid * M) // BLOCK, blk_first), blk_last)
        if HAS_SUPER:
            first_sb = first_b // SUPER
            last_sb = last_b // SUPER
            s_first = blk_first // SUPER
            s_last = blk_last // SUPER
            home_s = tl.minimum(tl.maximum(home_b // SUPER, s_first), s_last)
            max_sd = tl.maximum(home_s - s_first, s_last - home_s)
            for sd in range(max_sd + 1):
                for sdir in tl.static_range(2):
                    if not (sd == 0 and sdir == 1):
                        sb = home_s + sd if sdir == 0 else home_s - sd
                        if (sb >= s_first) & (sb <= s_last):
                            s_gx = tl.maximum(
                                0.0,
                                tl.maximum(tl.load(super_boxes + sb * 6) - tx, tx - tl.load(super_boxes + sb * 6 + 3)),
                            )
                            s_gy = tl.maximum(
                                0.0,
                                tl.maximum(
                                    tl.load(super_boxes + sb * 6 + 1) - ty, ty - tl.load(super_boxes + sb * 6 + 4)
                                ),
                            )
                            s_gz = tl.maximum(
                                0.0,
                                tl.maximum(
                                    tl.load(super_boxes + sb * 6 + 2) - tz, tz - tl.load(super_boxes + sb * 6 + 5)
                                ),
                            )
                            s_d2 = s_gx * s_gx + s_gy * s_gy + s_gz * s_gz
                            need_s = active & (sb >= first_sb) & (sb <= last_sb) & (s_d2 <= worst_d2)
                            if tl.max(need_s.to(tl.int32), 0) != 0:
                                b_lo = tl.maximum(blk_first, sb * SUPER)
                                b_hi = tl.minimum(blk_last, sb * SUPER + SUPER - 1)
                                b_home = tl.minimum(tl.maximum(home_b, b_lo), b_hi)
                                max_bd = tl.maximum(b_home - b_lo, b_hi - b_home)
                                for bd in range(max_bd + 1):
                                    for bdir in tl.static_range(2):
                                        if not (bd == 0 and bdir == 1):
                                            b = b_home + bd if bdir == 0 else b_home - bd
                                            if (b >= b_lo) & (b <= b_hi):
                                                b_gx = tl.maximum(
                                                    0.0,
                                                    tl.maximum(
                                                        tl.load(boxes + b * 6) - tx, tx - tl.load(boxes + b * 6 + 3)
                                                    ),
                                                )
                                                b_gy = tl.maximum(
                                                    0.0,
                                                    tl.maximum(
                                                        tl.load(boxes + b * 6 + 1) - ty,
                                                        ty - tl.load(boxes + b * 6 + 4),
                                                    ),
                                                )
                                                b_gz = tl.maximum(
                                                    0.0,
                                                    tl.maximum(
                                                        tl.load(boxes + b * 6 + 2) - tz,
                                                        tz - tl.load(boxes + b * 6 + 5),
                                                    ),
                                                )
                                                b_d2 = b_gx * b_gx + b_gy * b_gy + b_gz * b_gz
                                                need_b = active & (b >= first_b) & (b <= last_b) & (b_d2 <= worst_d2)
                                                if tl.max(need_b.to(tl.int32), 0) != 0:
                                                    best, threshold, worst_d2 = _visit_block_fp32_2d(
                                                        pos,
                                                        order,
                                                        b,
                                                        n,
                                                        t_idx,
                                                        t_valid,
                                                        tx,
                                                        ty,
                                                        tz,
                                                        lo,
                                                        hi,
                                                        size,
                                                        best,
                                                        threshold,
                                                        worst_d2,
                                                        M,
                                                        K_PAD,
                                                        BUF,
                                                    )
        else:
            max_bd = tl.maximum(home_b - blk_first, blk_last - home_b)
            for bd in range(max_bd + 1):
                for bdir in tl.static_range(2):
                    if not (bd == 0 and bdir == 1):
                        b = home_b + bd if bdir == 0 else home_b - bd
                        if (b >= blk_first) & (b <= blk_last):
                            if HAS_BOXES:
                                b_gx = tl.maximum(
                                    0.0, tl.maximum(tl.load(boxes + b * 6) - tx, tx - tl.load(boxes + b * 6 + 3))
                                )
                                b_gy = tl.maximum(
                                    0.0, tl.maximum(tl.load(boxes + b * 6 + 1) - ty, ty - tl.load(boxes + b * 6 + 4))
                                )
                                b_gz = tl.maximum(
                                    0.0, tl.maximum(tl.load(boxes + b * 6 + 2) - tz, tz - tl.load(boxes + b * 6 + 5))
                                )
                                b_d2 = b_gx * b_gx + b_gy * b_gy + b_gz * b_gz
                                need_b = active & (b >= first_b) & (b <= last_b) & (b_d2 <= worst_d2)
                                skip = tl.max(need_b.to(tl.int32), 0) == 0
                            else:
                                skip = False
                            if not skip:
                                best, threshold, worst_d2 = _visit_block_fp32_2d(
                                    pos,
                                    order,
                                    b,
                                    n,
                                    t_idx,
                                    t_valid,
                                    tx,
                                    ty,
                                    tz,
                                    lo,
                                    hi,
                                    size,
                                    best,
                                    threshold,
                                    worst_d2,
                                    M,
                                    K_PAD,
                                    BUF,
                                )

    col = tl.arange(0, K_PAD)
    winners_u64 = tl.gather(best, tl.broadcast_to(col[None, :], (M, K_PAD)), axis=1)
    winners = tl.where(col[None, :] < size[:, None], (~winners_u64).to(tl.uint32).to(tl.int32), fill_value)
    mask = t_valid[:, None] & (col[None, :] < k)
    tl.store(out + dst[:, None] * k + col[None, :], winners, mask)


@triton.jit
def _visit_block_fp32_1d(
    pos,
    order,
    b,
    n,
    t,
    x,
    y,
    z,
    lo,
    hi,
    size,
    best,
    threshold,
    worst_d2,
    K_PAD: tl.constexpr,
    BUF: tl.constexpr,
):
    lane = tl.arange(0, BUF)
    src_j = tl.arange(0, BLOCK)
    src = b * BLOCK + src_j
    cand_valid = (src >= lo) & (src < hi) & (src != t) & (src < n)
    dx = x - tl.load(pos + 3 * src, cand_valid, 0.0)
    dy = y - tl.load(pos + 3 * src + 1, cand_valid, 0.0)
    dz = z - tl.load(pos + 3 * src + 2, cand_valid, 0.0)
    d2 = dx * dx + dy * dy + dz * dz
    orig = tl.load(order + src, cand_valid, 0).to(tl.uint64)
    key = (d2.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | orig
    score = tl.where(cand_valid, ~key, tl.full((BLOCK,), 0, tl.uint64))
    if tl.max(score, 0) > threshold:
        shifted = tl.where(lane >= K_PAD, lane - K_PAD, 0)
        cand_col = tl.gather(score, shifted, axis=0)
        merged = tl.where(lane < K_PAD, best, tl.where(lane < K_PAD + BLOCK, cand_col, 0))
        best = tl.sort(merged, descending=True)
        threshold = tl.max(tl.where(lane == (size - 1), best, 0), 0)
        worst_d2 = tl.where(
            threshold == 0,
            float("inf"),
            ((~threshold) >> 32).to(tl.uint32).to(tl.float32, bitcast=True),
        )
    return best, threshold, worst_d2


@triton.jit
def _search_fp32_1d(
    pos,
    order,
    start,
    end,
    boxes,
    super_boxes,
    out,
    counts,
    n,
    k,
    fill_value,
    K_PAD: tl.constexpr,
    BUF: tl.constexpr,
    HAS_BOXES: tl.constexpr,
    HAS_SUPER: tl.constexpr,
):
    t = tl.program_id(0)
    dst = tl.load(order + t)
    lo = tl.load(start + t)
    hi = tl.load(end + t)
    size = tl.minimum(k, hi - lo - 1)
    tl.store(counts + dst, size)

    x = tl.load(pos + 3 * t)
    y = tl.load(pos + 3 * t + 1)
    z = tl.load(pos + 3 * t + 2)
    best = tl.full((BUF,), 0, tl.uint64)
    threshold = tl.full((), 0, tl.uint64)
    worst_d2 = tl.full((), float("inf"), tl.float32)

    if size > 0:
        first_b = lo // BLOCK
        last_b = (hi - 1) // BLOCK
        home_b = t // BLOCK
        if HAS_SUPER:
            s_first = first_b // SUPER
            s_last = last_b // SUPER
            home_s = home_b // SUPER
            max_sd = tl.maximum(home_s - s_first, s_last - home_s)
            for sd in range(max_sd + 1):
                for sdir in tl.static_range(2):
                    if not (sd == 0 and sdir == 1):
                        sb = home_s + sd if sdir == 0 else home_s - sd
                        if (sb >= s_first) & (sb <= s_last):
                            s_gx = tl.maximum(
                                0.0,
                                tl.maximum(tl.load(super_boxes + sb * 6) - x, x - tl.load(super_boxes + sb * 6 + 3)),
                            )
                            s_gy = tl.maximum(
                                0.0,
                                tl.maximum(
                                    tl.load(super_boxes + sb * 6 + 1) - y, y - tl.load(super_boxes + sb * 6 + 4)
                                ),
                            )
                            s_gz = tl.maximum(
                                0.0,
                                tl.maximum(
                                    tl.load(super_boxes + sb * 6 + 2) - z, z - tl.load(super_boxes + sb * 6 + 5)
                                ),
                            )
                            if s_gx * s_gx + s_gy * s_gy + s_gz * s_gz <= worst_d2:
                                b_lo = tl.maximum(first_b, sb * SUPER)
                                b_hi = tl.minimum(last_b, sb * SUPER + SUPER - 1)
                                b_home = tl.minimum(tl.maximum(home_b, b_lo), b_hi)
                                max_bd = tl.maximum(b_home - b_lo, b_hi - b_home)
                                for bd in range(max_bd + 1):
                                    for bdir in tl.static_range(2):
                                        if not (bd == 0 and bdir == 1):
                                            b = b_home + bd if bdir == 0 else b_home - bd
                                            if (b >= b_lo) & (b <= b_hi):
                                                b_gx = tl.maximum(
                                                    0.0,
                                                    tl.maximum(
                                                        tl.load(boxes + b * 6) - x, x - tl.load(boxes + b * 6 + 3)
                                                    ),
                                                )
                                                b_gy = tl.maximum(
                                                    0.0,
                                                    tl.maximum(
                                                        tl.load(boxes + b * 6 + 1) - y,
                                                        y - tl.load(boxes + b * 6 + 4),
                                                    ),
                                                )
                                                b_gz = tl.maximum(
                                                    0.0,
                                                    tl.maximum(
                                                        tl.load(boxes + b * 6 + 2) - z,
                                                        z - tl.load(boxes + b * 6 + 5),
                                                    ),
                                                )
                                                if b_gx * b_gx + b_gy * b_gy + b_gz * b_gz <= worst_d2:
                                                    best, threshold, worst_d2 = _visit_block_fp32_1d(
                                                        pos,
                                                        order,
                                                        b,
                                                        n,
                                                        t,
                                                        x,
                                                        y,
                                                        z,
                                                        lo,
                                                        hi,
                                                        size,
                                                        best,
                                                        threshold,
                                                        worst_d2,
                                                        K_PAD,
                                                        BUF,
                                                    )
        else:
            max_bd = tl.maximum(home_b - first_b, last_b - home_b)
            for bd in range(max_bd + 1):
                for bdir in tl.static_range(2):
                    if not (bd == 0 and bdir == 1):
                        b = home_b + bd if bdir == 0 else home_b - bd
                        if (b >= first_b) & (b <= last_b):
                            if HAS_BOXES:
                                b_gx = tl.maximum(
                                    0.0, tl.maximum(tl.load(boxes + b * 6) - x, x - tl.load(boxes + b * 6 + 3))
                                )
                                b_gy = tl.maximum(
                                    0.0, tl.maximum(tl.load(boxes + b * 6 + 1) - y, y - tl.load(boxes + b * 6 + 4))
                                )
                                b_gz = tl.maximum(
                                    0.0, tl.maximum(tl.load(boxes + b * 6 + 2) - z, z - tl.load(boxes + b * 6 + 5))
                                )
                                visit = b_gx * b_gx + b_gy * b_gy + b_gz * b_gz <= worst_d2
                            else:
                                visit = True
                            if visit:
                                best, threshold, worst_d2 = _visit_block_fp32_1d(
                                    pos,
                                    order,
                                    b,
                                    n,
                                    t,
                                    x,
                                    y,
                                    z,
                                    lo,
                                    hi,
                                    size,
                                    best,
                                    threshold,
                                    worst_d2,
                                    K_PAD,
                                    BUF,
                                )

    col = tl.arange(0, K_PAD)
    winners_u64 = tl.gather(best, col, axis=0)
    winners = tl.where(col < size, (~winners_u64).to(tl.uint32).to(tl.int32), fill_value)
    tl.store(out + dst * k + col, winners, col < k)


@triton.jit
def _visit_block_fp64(
    pos,
    order,
    b,
    t,
    x,
    y,
    z,
    lo,
    hi,
    size,
    rank,
    prev,
    best,
    ids,
    worst,
    worst_id,
    B: tl.constexpr,
):
    base = b * BLOCK
    src = base + tl.arange(0, BLOCK)
    valid = (src >= lo) & (src < hi) & (src != t)
    dx = x - tl.load(pos + 3 * src, valid, 0.0)
    dy = y - tl.load(pos + 3 * src + 1, valid, 0.0)
    dz = z - tl.load(pos + 3 * src + 2, valid, 0.0)
    dist = tl.where(valid, dx * dx + dy * dy + dz * dz, float("inf"))
    if tl.min(dist, 0) <= worst:
        orig_tile = tl.load(order + src, valid, 0).to(tl.int32)
        value, lane = tl.min(dist, 0, return_indices=True)
        while (value <= worst) & (value < float("inf")):
            original = tl.sum(tl.where(tl.arange(0, BLOCK) == lane, orig_tile, 0), 0)
            if (value < worst) | (original < worst_id) | (worst_id < 0):
                insert = tl.sum(((best < value) | ((best == value) & (ids < original))).to(tl.int32), 0)
                best = tl.where(rank == insert, value, tl.where(rank > insert, tl.gather(best, prev, axis=0), best))
                ids = tl.where(rank == insert, original, tl.where(rank > insert, tl.gather(ids, prev, axis=0), ids))
                worst = tl.max(tl.where(rank < size, best, 0.0), 0)
                worst_id = tl.sum(tl.where(rank == (size - 1), ids, 0), 0)
            dist = tl.where(src == base + lane, float("inf"), dist)
            value, lane = tl.min(dist, 0, return_indices=True)
    return best, ids, worst, worst_id


@triton.jit
def _search_fp64(
    pos,
    order,
    start,
    end,
    boxes,
    super_boxes,
    out,
    counts,
    k,
    fill_value,
    B: tl.constexpr,
    HAS_BOXES: tl.constexpr,
    HAS_SUPER: tl.constexpr,
):
    t = tl.program_id(0)
    dst = tl.load(order + t)
    lo = tl.load(start + t)
    hi = tl.load(end + t)
    size = tl.minimum(k, hi - lo - 1)
    tl.store(counts + dst, size)
    x = tl.load(pos + 3 * t)
    y = tl.load(pos + 3 * t + 1)
    z = tl.load(pos + 3 * t + 2)
    rank = tl.arange(0, B)
    prev = tl.maximum(rank - 1, 0)
    best = tl.full((B,), float("inf"), tl.float64)
    ids = tl.full((B,), -1, tl.int32)
    worst = tl.full((), float("inf"), tl.float64)
    worst_id = tl.full((), -1, tl.int32)

    if size > 0:
        first_b = lo // BLOCK
        last_b = (hi - 1) // BLOCK
        home_b = t // BLOCK
        if HAS_SUPER:
            s_first = first_b // SUPER
            s_last = last_b // SUPER
            home_s = home_b // SUPER
            max_sd = tl.maximum(home_s - s_first, s_last - home_s)
            for sd in range(max_sd + 1):
                for sdir in tl.static_range(2):
                    if not (sd == 0 and sdir == 1):
                        sb = home_s + sd if sdir == 0 else home_s - sd
                        if (sb >= s_first) & (sb <= s_last):
                            s_gx = tl.maximum(
                                0.0,
                                tl.maximum(tl.load(super_boxes + sb * 6) - x, x - tl.load(super_boxes + sb * 6 + 3)),
                            )
                            s_gy = tl.maximum(
                                0.0,
                                tl.maximum(
                                    tl.load(super_boxes + sb * 6 + 1) - y, y - tl.load(super_boxes + sb * 6 + 4)
                                ),
                            )
                            s_gz = tl.maximum(
                                0.0,
                                tl.maximum(
                                    tl.load(super_boxes + sb * 6 + 2) - z, z - tl.load(super_boxes + sb * 6 + 5)
                                ),
                            )
                            if s_gx * s_gx + s_gy * s_gy + s_gz * s_gz <= worst:
                                b_lo = tl.maximum(first_b, sb * SUPER)
                                b_hi = tl.minimum(last_b, sb * SUPER + SUPER - 1)
                                b_home = tl.minimum(tl.maximum(home_b, b_lo), b_hi)
                                max_bd = tl.maximum(b_home - b_lo, b_hi - b_home)
                                for bd in range(max_bd + 1):
                                    for bdir in tl.static_range(2):
                                        if not (bd == 0 and bdir == 1):
                                            b = b_home + bd if bdir == 0 else b_home - bd
                                            if (b >= b_lo) & (b <= b_hi):
                                                b_gx = tl.maximum(
                                                    0.0,
                                                    tl.maximum(
                                                        tl.load(boxes + b * 6) - x, x - tl.load(boxes + b * 6 + 3)
                                                    ),
                                                )
                                                b_gy = tl.maximum(
                                                    0.0,
                                                    tl.maximum(
                                                        tl.load(boxes + b * 6 + 1) - y,
                                                        y - tl.load(boxes + b * 6 + 4),
                                                    ),
                                                )
                                                b_gz = tl.maximum(
                                                    0.0,
                                                    tl.maximum(
                                                        tl.load(boxes + b * 6 + 2) - z,
                                                        z - tl.load(boxes + b * 6 + 5),
                                                    ),
                                                )
                                                if b_gx * b_gx + b_gy * b_gy + b_gz * b_gz <= worst:
                                                    best, ids, worst, worst_id = _visit_block_fp64(
                                                        pos,
                                                        order,
                                                        b,
                                                        t,
                                                        x,
                                                        y,
                                                        z,
                                                        lo,
                                                        hi,
                                                        size,
                                                        rank,
                                                        prev,
                                                        best,
                                                        ids,
                                                        worst,
                                                        worst_id,
                                                        B,
                                                    )
        else:
            max_bd = tl.maximum(home_b - first_b, last_b - home_b)
            for bd in range(max_bd + 1):
                for bdir in tl.static_range(2):
                    if not (bd == 0 and bdir == 1):
                        b = home_b + bd if bdir == 0 else home_b - bd
                        if (b >= first_b) & (b <= last_b):
                            if HAS_BOXES:
                                b_gx = tl.maximum(
                                    0.0, tl.maximum(tl.load(boxes + b * 6) - x, x - tl.load(boxes + b * 6 + 3))
                                )
                                b_gy = tl.maximum(
                                    0.0, tl.maximum(tl.load(boxes + b * 6 + 1) - y, y - tl.load(boxes + b * 6 + 4))
                                )
                                b_gz = tl.maximum(
                                    0.0, tl.maximum(tl.load(boxes + b * 6 + 2) - z, z - tl.load(boxes + b * 6 + 5))
                                )
                                visit = b_gx * b_gx + b_gy * b_gy + b_gz * b_gz <= worst
                            else:
                                visit = True
                            if visit:
                                best, ids, worst, worst_id = _visit_block_fp64(
                                    pos,
                                    order,
                                    b,
                                    t,
                                    x,
                                    y,
                                    z,
                                    lo,
                                    hi,
                                    size,
                                    rank,
                                    prev,
                                    best,
                                    ids,
                                    worst,
                                    worst_id,
                                    B,
                                )

    tl.store(out + dst * k + rank, tl.where(rank < size, ids, fill_value), rank < k)


def _launch(pos, order, start, end, indices, counts, maximum, boxes, super_boxes, fill_value):
    n = len(pos)
    k = indices.shape[1]
    if pos.dtype == torch.float32:
        if maximum <= 256:
            tile = max(32, triton.next_power_of_2(maximum))
            warps = 1 if tile <= 64 else (2 if tile <= 128 else 4)
            _small_fp32[(n,)](pos, order, start, end, indices, counts, k, fill_value, tile, num_warps=warps)
            return
        if k <= 64:
            m = 8
            k_pad = 64
            buf = 128
            _search_fp32_2d[(triton.cdiv(n, m),)](
                pos,
                order,
                start,
                end,
                boxes,
                super_boxes,
                indices,
                counts,
                n,
                k,
                fill_value,
                m,
                k_pad,
                buf,
                boxes is not None,
                super_boxes is not None,
                num_warps=4,
            )
            return
        k_pad = triton.next_power_of_2(k)
        buf = 2 * k_pad
        warps = 2 if k_pad <= 128 else (4 if k_pad <= 512 else 8)
        _search_fp32_1d[(n,)](
            pos,
            order,
            start,
            end,
            boxes,
            super_boxes,
            indices,
            counts,
            n,
            k,
            fill_value,
            k_pad,
            buf,
            boxes is not None,
            super_boxes is not None,
            num_warps=warps,
        )
        return

    if maximum <= 128:
        tile = triton.next_power_of_2(maximum)
        _small_fp64[(n,)](
            pos, order, start, end, indices, counts, k, fill_value, tile, tile.bit_length() - 1, num_warps=1
        )
        return
    b_width = max(32, triton.next_power_of_2(k))
    warps = 1 if b_width <= 64 else (2 if b_width <= 128 else (4 if b_width <= 512 else 8))
    _search_fp64[(n,)](
        pos,
        order,
        start,
        end,
        boxes,
        super_boxes,
        indices,
        counts,
        k,
        fill_value,
        b_width,
        boxes is not None,
        super_boxes is not None,
        num_warps=warps,
    )


@triton.jit
def _pack_rows(indices, counts, ends, edges, n, k, total, B: tl.constexpr):
    slot = tl.program_id(0) * B + tl.arange(0, B)
    in_range = slot < n
    target = slot // k
    rank = slot % k
    valid = in_range & (rank < tl.load(counts + target, in_range, 0))
    src = tl.load(indices + slot, valid, -1)
    start = tl.load(ends + target - 1, valid & (target > 0), 0)
    dest = start + rank
    tl.store(edges + dest, src, valid)
    tl.store(edges + total + dest, target, valid)


def _pack(indices, counts, ends, edges):
    n = indices.numel()
    _pack_rows[(triton.cdiv(n, 256),)](indices, counts, ends, edges, n, indices.shape[1], edges.shape[1], 256)


_select = cuda_select(_launch, _pack)
knn_list_obc, knn_matrix_obc = open_api(_select)
