"""O(N) 2D-tiled Triton spatial grid for large open-boundary (OBC) graphs."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from ..._boundary import checked_uncapped_row_ptr, cutoff_squared_scalar


@triton.jit
def _assign_obc(pos, batch, origin, width, dims, offsets, atom_bin, keys, bin_counts, n, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    valid = i < n
    g = tl.load(batch + i, valid, 0).to(tl.int64)
    d1 = tl.load(dims + g * 3 + 1, valid, 1)
    d2 = tl.load(dims + g * 3 + 2, valid, 1)
    for a in tl.static_range(3):
        p = tl.load(pos + i * 3 + a, valid, 0.0).to(tl.float64) - tl.load(origin + g * 3 + a, valid, 0.0).to(tl.float64)
        w = tl.load(width + g * 3 + a, valid, 1.0).to(tl.float64)
        d = tl.load(dims + g * 3 + a, valid, 1)
        b = tl.minimum(tl.maximum(tl.floor(p / w), 0.0), (d - 1).to(tl.float64)).to(tl.int32)
        tl.store(atom_bin + i * 3 + a, b, valid)
    b0 = tl.load(atom_bin + i * 3 + 0, valid, 0)
    b1 = tl.load(atom_bin + i * 3 + 1, valid, 0)
    b2 = tl.load(atom_bin + i * 3 + 2, valid, 0)
    key = tl.load(offsets + g, valid, 0) + (b0 * d1 + b1) * d2 + b2
    tl.store(keys + i, key, valid)
    tl.atomic_add(bin_counts + key.to(tl.int64), 1, valid, sem="relaxed")


@triton.jit
def _gather_obc(order, pos, batch, atom_bin, s_pos, s_batch, s_bin, n, B: tl.constexpr):
    tid = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    valid = tid < n
    orig = tl.load(order + tid, valid, 0).to(tl.int64)
    tl.store(s_batch + tid, tl.load(batch + orig, valid, 0), valid)
    for a in tl.static_range(3):
        tl.store(s_pos + tid * 3 + a, tl.load(pos + orig * 3 + a, valid, 0.0), valid)
        tl.store(s_bin + tid * 3 + a, tl.load(atom_bin + orig * 3 + a, valid, 0), valid)


@triton.jit
def _scan_obc_2d(
    s_pos,
    order,
    t_orig,
    t_valid,
    tx,
    ty,
    tz,
    start,
    end,
    r2,
    best,
    threshold,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
):
    lane = tl.arange(0, B)
    for cursor in range(start, end, B - K):
        j = cursor + lane - K
        c_active = (lane >= K) & (j < end)
        src = tl.load(order + j, c_active, 0)
        dx = tx[:, None] - tl.load(s_pos + j * 3 + 0, c_active, 0.0)[None, :]
        dy = ty[:, None] - tl.load(s_pos + j * 3 + 1, c_active, 0.0)[None, :]
        dz = tz[:, None] - tl.load(s_pos + j * 3 + 2, c_active, 0.0)[None, :]
        d2 = tl.fma(dz, dz, tl.fma(dx, dx, dy * dy))
        valid = t_valid[:, None] & c_active[None, :] & (src[None, :] != t_orig[:, None]) & (d2 < r2)
        score = ~((d2.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | src[None, :].to(tl.uint64))
        score = tl.where(valid, score, 0)
        if tl.max(tl.where(tl.max(score, 1) > threshold, 1, 0), 0) != 0:
            best = tl.sort(tl.where(lane[None, :] < K, best, score), dim=1, descending=True)
            threshold = tl.max(tl.where(lane[None, :] == K - 1, best, 0), 1)
    return best, threshold


@triton.jit
def _query_obc_2d(
    s_pos,
    s_batch,
    s_bin,
    order,
    width,
    dims,
    grid_offset,
    starts,
    ends,
    cutoff_ptr,
    r2_ptr,
    cap,
    n,
    out_src,
    counts,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    m_lane = tl.arange(0, M)
    tids = pid * M + m_lane
    t_valid = tids < n
    t_orig = tl.load(order + tids, t_valid, 0)
    t_g = tl.load(s_batch + tids, t_valid, 0)
    g0 = tl.load(s_batch + pid * M)
    same_g = tl.min(tl.where(t_valid, (t_g == g0).to(tl.int32), 1), 0) != 0

    tx = tl.load(s_pos + tids * 3 + 0, t_valid, 0.0)
    ty = tl.load(s_pos + tids * 3 + 1, t_valid, 0.0)
    tz = tl.load(s_pos + tids * 3 + 2, t_valid, 0.0)
    bx = tl.load(s_bin + tids * 3 + 0, t_valid, 0)
    by = tl.load(s_bin + tids * 3 + 1, t_valid, 0)
    bz = tl.load(s_bin + tids * 3 + 2, t_valid, 0)

    cutoff = tl.load(cutoff_ptr)
    r2 = tl.load(r2_ptr)
    margin = cutoff * 1e-5
    best = tl.full((M, B), 0, tl.uint64)
    threshold = tl.full((M,), 0, tl.uint64)

    if same_g:
        g = g0.to(tl.int64)
        sx = tl.load(dims + g * 3 + 0)
        sy = tl.load(dims + g * 3 + 1)
        sz = tl.load(dims + g * 3 + 2)
        goff = tl.load(grid_offset + g)
        rx = tl.ceil((cutoff + margin) / tl.load(width + g * 3 + 0)).to(tl.int32)
        ry = tl.ceil((cutoff + margin) / tl.load(width + g * 3 + 1)).to(tl.int32)
        rz = tl.ceil((cutoff + margin) / tl.load(width + g * 3 + 2)).to(tl.int32)
        nx_lo = tl.maximum(0, tl.min(tl.where(t_valid, bx, sx), 0) - rx)
        nx_hi = tl.minimum(sx - 1, tl.max(tl.where(t_valid, bx, 0), 0) + rx)
        ny_lo = tl.maximum(0, tl.min(tl.where(t_valid, by, sy), 0) - ry)
        ny_hi = tl.minimum(sy - 1, tl.max(tl.where(t_valid, by, 0), 0) + ry)
        nz_lo = tl.maximum(0, tl.min(tl.where(t_valid, bz, sz), 0) - rz)
        nz_hi = tl.minimum(sz - 1, tl.max(tl.where(t_valid, bz, 0), 0) + rz)
        for nx in range(nx_lo, nx_hi + 1):
            for ny in range(ny_lo, ny_hi + 1):
                col = goff.to(tl.int64) + (nx.to(tl.int64) * sy.to(tl.int64) + ny.to(tl.int64)) * sz.to(tl.int64)
                first = tl.load(starts + col + nz_lo).to(tl.int64)
                stop = tl.load(ends + col + nz_hi).to(tl.int64)
                if stop > first:
                    best, threshold = _scan_obc_2d(
                        s_pos, order, t_orig, t_valid, tx, ty, tz, first, stop, r2, best, threshold, M, K, B
                    )
    else:
        g_min = tl.min(tl.where(t_valid, t_g, 2147483647), 0)
        g_max = tl.max(tl.where(t_valid, t_g, -1), 0)
        for g_idx in range(g_min, g_max + 1):
            m_mask = t_valid & (t_g == g_idx)
            if tl.max(m_mask.to(tl.int32), 0) != 0:
                g = g_idx.to(tl.int64)
                sx = tl.load(dims + g * 3 + 0)
                sy = tl.load(dims + g * 3 + 1)
                sz = tl.load(dims + g * 3 + 2)
                goff = tl.load(grid_offset + g)
                rx = tl.ceil((cutoff + margin) / tl.load(width + g * 3 + 0)).to(tl.int32)
                ry = tl.ceil((cutoff + margin) / tl.load(width + g * 3 + 1)).to(tl.int32)
                rz = tl.ceil((cutoff + margin) / tl.load(width + g * 3 + 2)).to(tl.int32)
                nx_lo = tl.maximum(0, tl.min(tl.where(m_mask, bx, sx), 0) - rx)
                nx_hi = tl.minimum(sx - 1, tl.max(tl.where(m_mask, bx, 0), 0) + rx)
                ny_lo = tl.maximum(0, tl.min(tl.where(m_mask, by, sy), 0) - ry)
                ny_hi = tl.minimum(sy - 1, tl.max(tl.where(m_mask, by, 0), 0) + ry)
                nz_lo = tl.maximum(0, tl.min(tl.where(m_mask, bz, sz), 0) - rz)
                nz_hi = tl.minimum(sz - 1, tl.max(tl.where(m_mask, bz, 0), 0) + rz)
                for nx in range(nx_lo, nx_hi + 1):
                    for ny in range(ny_lo, ny_hi + 1):
                        col = goff.to(tl.int64) + (nx.to(tl.int64) * sy.to(tl.int64) + ny.to(tl.int64)) * sz.to(
                            tl.int64
                        )
                        first = tl.load(starts + col + nz_lo).to(tl.int64)
                        stop = tl.load(ends + col + nz_hi).to(tl.int64)
                        if stop > first:
                            best, threshold = _scan_obc_2d(
                                s_pos, order, t_orig, m_mask, tx, ty, tz, first, stop, r2, best, threshold, M, K, B
                            )

    k_lane = tl.arange(0, K)
    idx_2d = tl.broadcast_to(k_lane[None, :], (M, K))
    winners = tl.gather(best, idx_2d, 1)
    valid_w = t_valid[:, None] & (winners != 0) & (k_lane[None, :] < cap)
    src_out = tl.where(valid_w, (~winners).to(tl.uint32).to(tl.int32), -1)
    t_orig64 = t_orig.to(tl.int64)
    tl.store(out_src + t_orig64[:, None] * K + k_lane[None, :], src_out, t_valid[:, None])
    tl.store(counts + t_orig64, tl.sum(valid_w.to(tl.int32), 1), t_valid)


@triton.jit
def _pack_obc_edges(out_src, edge_ends, edge, nedges, cap, K: tl.constexpr):
    target = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, K).to(tl.int64)
    src = tl.load(out_src + target * K + lane)
    valid = (lane < cap) & (src >= 0)
    start = tl.load(edge_ends + target - 1, target > 0, 0).to(tl.int64)
    j = start + lane
    tl.store(edge + j, src.to(tl.int64), valid)
    tl.store(edge + nedges + j, target, valid)


@triton.jit
def _pack_obc_csr(out_src, row_ptr, edge_src, n, cap, M: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    t = pid * M + tl.arange(0, M)
    t_valid = t < n
    lane = tl.arange(0, K)
    src = tl.load(out_src + t[:, None].to(tl.int64) * K + lane[None, :], t_valid[:, None], -1)
    valid = t_valid[:, None] & (lane[None, :] < cap) & (src >= 0)
    start = tl.load(row_ptr + t, t_valid, 0)
    tl.store(edge_src + start[:, None] + lane[None, :].to(tl.int64), src.to(tl.int64), valid)


def _check_obc_grid_index_bounds(n: int, graphs: int) -> None:
    int32_max = torch.iinfo(torch.int32).max
    if n > int32_max or graphs > int32_max:
        raise ValueError("Spatial grid exceeds int32 atom or graph index range")


@torch.no_grad()
def open_grid_graph(pos: torch.Tensor, cutoff: float, batch: torch.Tensor, cap: int) -> torch.Tensor:
    """O(N) CUDA FP32 spatial-grid radius graph for large open-boundary graphs."""
    device, dtype = pos.device, pos.dtype
    n = len(pos)
    bmin, bmax = torch.aminmax(batch)
    first, last = torch.stack((bmin, bmax)).tolist()
    if first < 0:
        raise ValueError("Expected nonnegative batch IDs")
    graphs = last + 1
    _check_obc_grid_index_bounds(n, graphs)

    pos = pos.contiguous()
    batch32 = batch.int().contiguous()
    occupied = torch.zeros(graphs, device=device, dtype=torch.int32)
    if graphs == 1:
        occupied.fill_(n)
        lo = pos.amin(dim=0, keepdim=True)
        hi = pos.amax(dim=0, keepdim=True)
    else:
        occupied.scatter_add_(0, batch, torch.ones(1, dtype=torch.int32, device=device).expand_as(batch))
        idx = batch[:, None].expand(-1, 3)
        lo = torch.full((graphs, 3), float("inf"), device=device, dtype=dtype)
        hi = -lo
        lo.scatter_reduce_(0, idx, pos, reduce="amin", include_self=True)
        hi.scatter_reduce_(0, idx, pos, reduce="amax", include_self=True)
        lo = torch.where(occupied[:, None] > 0, lo, 0)
        hi = torch.where(occupied[:, None] > 0, hi, 0)

    origin = (lo - 1e-5).contiguous()
    extent = hi - lo + 2e-5
    vol = extent.prod(dim=1).clamp_min(1e-12)
    rho = occupied.to(dtype) / vol
    ideal_w = (16.0 / rho.clamp_min(1e-12)).pow(1.0 / 3.0)
    bw = ideal_w.clamp(min=cutoff / 3.0, max=cutoff)[:, None]

    dims = (extent / bw).floor().clamp_min(1).long()
    axis_cap = (occupied.long() * 8 + 64).double().pow(1 / 3).ceil().long()
    dims = torch.minimum(dims, axis_cap[:, None])
    width = (extent / dims).contiguous()

    grid_sizes = dims.prod(dim=1)
    offsets = (grid_sizes.cumsum(0) - grid_sizes).int()
    total_cells = int(grid_sizes.sum())
    if total_cells > torch.iinfo(torch.int32).max:
        raise ValueError("Spatial grid exceeds int32 bin index range")

    dims32 = dims.int().contiguous()
    atom_bin = torch.empty((n, 3), device=device, dtype=torch.int32)
    keys = torch.empty(n, device=device, dtype=torch.int32)
    bin_counts = torch.zeros(total_cells, device=device, dtype=torch.int32)

    with torch.cuda.device(device):
        _assign_obc[(triton.cdiv(n, 256),)](
            pos, batch32, origin, width, dims32, offsets, atom_bin, keys, bin_counts, n, 256
        )
        order = torch.argsort(keys, stable=False).int()
        ends = bin_counts.cumsum(0, dtype=torch.int32)
        starts = ends - bin_counts

        s_pos = torch.empty_like(pos)
        s_batch = torch.empty_like(batch32)
        s_bin = torch.empty_like(atom_bin)
        _gather_obc[(triton.cdiv(n, 256),)](order, pos, batch32, atom_bin, s_pos, s_batch, s_bin, n, 256)

        K = triton.next_power_of_2(cap)
        B = max(64, 2 * K)
        M = 8 if B <= 64 else 4
        out_src = torch.empty((n, K), device=device, dtype=torch.int32)
        counts = torch.empty(n, device=device, dtype=torch.int32)
        _query_obc_2d[(triton.cdiv(n, M),)](
            s_pos,
            s_batch,
            s_bin,
            order,
            width,
            dims32,
            offsets,
            starts,
            ends,
            pos.new_tensor(cutoff),
            pos.new_tensor(cutoff_squared_scalar(cutoff, pos.dtype)),
            cap,
            n,
            out_src,
            counts,
            M,
            K,
            B,
            num_warps=4,
        )
        edge_ends = counts.cumsum(0)
        total = int(edge_ends[-1])
        edge = batch.new_empty((2, total))
        if total:
            _pack_obc_edges[(n,)](out_src, edge_ends, edge, total, cap, K)
        return edge


@torch.no_grad()
def open_grid_matrix(
    pos: torch.Tensor,
    cutoff: float,
    batch: torch.Tensor,
    cap: int,
    k_out: int,
    fill_value: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """O(N) CUDA FP32 spatial-grid fixed-shape (N, k_out) neighbor matrix."""
    device, dtype = pos.device, pos.dtype
    n = len(pos)
    bmin, bmax = torch.aminmax(batch)
    first, last = torch.stack((bmin, bmax)).tolist()
    if first < 0:
        raise ValueError("Expected nonnegative batch IDs")
    graphs = last + 1
    _check_obc_grid_index_bounds(n, graphs)

    pos = pos.contiguous()
    batch32 = batch.int().contiguous()
    occupied = torch.zeros(graphs, device=device, dtype=torch.int32)
    if graphs == 1:
        occupied.fill_(n)
        lo = pos.amin(dim=0, keepdim=True)
        hi = pos.amax(dim=0, keepdim=True)
    else:
        occupied.scatter_add_(0, batch, torch.ones(1, dtype=torch.int32, device=device).expand_as(batch))
        idx = batch[:, None].expand(-1, 3)
        lo = torch.full((graphs, 3), float("inf"), device=device, dtype=dtype)
        hi = -lo
        lo.scatter_reduce_(0, idx, pos, reduce="amin", include_self=True)
        hi.scatter_reduce_(0, idx, pos, reduce="amax", include_self=True)
        lo = torch.where(occupied[:, None] > 0, lo, 0)
        hi = torch.where(occupied[:, None] > 0, hi, 0)

    origin = (lo - 1e-5).contiguous()
    extent = hi - lo + 2e-5
    vol = extent.prod(dim=1).clamp_min(1e-12)
    rho = occupied.to(dtype) / vol
    ideal_w = (16.0 / rho.clamp_min(1e-12)).pow(1.0 / 3.0)
    bw = ideal_w.clamp(min=cutoff / 3.0, max=cutoff)[:, None]

    dims = (extent / bw).floor().clamp_min(1).long()
    axis_cap = (occupied.long() * 8 + 64).double().pow(1 / 3).ceil().long()
    dims = torch.minimum(dims, axis_cap[:, None])
    width = (extent / dims).contiguous()

    grid_sizes = dims.prod(dim=1)
    offsets = (grid_sizes.cumsum(0) - grid_sizes).int()
    total_cells = int(grid_sizes.sum())
    if total_cells > torch.iinfo(torch.int32).max:
        raise ValueError("Spatial grid exceeds int32 bin index range")

    dims32 = dims.int().contiguous()
    atom_bin = torch.empty((n, 3), device=device, dtype=torch.int32)
    keys = torch.empty(n, device=device, dtype=torch.int32)
    bin_counts = torch.zeros(total_cells, device=device, dtype=torch.int32)

    with torch.cuda.device(device):
        _assign_obc[(triton.cdiv(n, 256),)](
            pos, batch32, origin, width, dims32, offsets, atom_bin, keys, bin_counts, n, 256
        )
        order = torch.argsort(keys, stable=False).int()
        ends = bin_counts.cumsum(0, dtype=torch.int32)
        starts = ends - bin_counts

        s_pos = torch.empty_like(pos)
        s_batch = torch.empty_like(batch32)
        s_bin = torch.empty_like(atom_bin)
        _gather_obc[(triton.cdiv(n, 256),)](order, pos, batch32, atom_bin, s_pos, s_batch, s_bin, n, 256)

        K = triton.next_power_of_2(cap)
        B = max(64, 2 * K)
        M = 8 if B <= 64 else 4
        out_src = torch.empty((n, K), device=device, dtype=torch.int32)
        counts = torch.empty(n, device=device, dtype=torch.int32)
        _query_obc_2d[(triton.cdiv(n, M),)](
            s_pos,
            s_batch,
            s_bin,
            order,
            width,
            dims32,
            offsets,
            starts,
            ends,
            pos.new_tensor(cutoff),
            pos.new_tensor(cutoff_squared_scalar(cutoff, pos.dtype)),
            cap,
            n,
            out_src,
            counts,
            M,
            K,
            B,
            num_warps=4,
        )
        sliced = out_src[:, :cap]
        if fill_value != -1:
            sliced = torch.where(sliced >= 0, sliced, fill_value)
        if cap == k_out:
            return sliced.contiguous(), counts
        out = torch.full((n, k_out), fill_value, device=device, dtype=torch.int32)
        out[:, :cap] = sliced
        return out, counts


@torch.no_grad()
def open_grid_csr(
    pos: torch.Tensor,
    cutoff: float,
    batch: torch.Tensor,
    cap: int,
    *,
    known_bounds: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """O(N) CUDA FP32 spatial-grid radius search returning direct target-major CSR."""
    device, dtype = pos.device, pos.dtype
    n = len(pos)
    if known_bounds is not None:
        first, last = known_bounds
    else:
        bmin, bmax = torch.aminmax(batch)
        first, last = torch.stack((bmin, bmax)).tolist()
    if first < 0:
        raise ValueError("Expected nonnegative batch IDs")
    graphs = last + 1
    _check_obc_grid_index_bounds(n, graphs)

    pos = pos.contiguous()
    batch32 = batch.int().contiguous()
    occupied = torch.zeros(graphs, device=device, dtype=torch.int32)
    if graphs == 1:
        occupied.fill_(n)
        lo = pos.amin(dim=0, keepdim=True)
        hi = pos.amax(dim=0, keepdim=True)
    else:
        occupied.scatter_add_(0, batch, torch.ones(1, dtype=torch.int32, device=device).expand_as(batch))
        idx = batch[:, None].expand(-1, 3)
        lo = torch.full((graphs, 3), float("inf"), device=device, dtype=dtype)
        hi = -lo
        lo.scatter_reduce_(0, idx, pos, reduce="amin", include_self=True)
        hi.scatter_reduce_(0, idx, pos, reduce="amax", include_self=True)
        lo = torch.where(occupied[:, None] > 0, lo, 0)
        hi = torch.where(occupied[:, None] > 0, hi, 0)

    origin = (lo - 1e-5).contiguous()
    extent = hi - lo + 2e-5
    vol = extent.prod(dim=1).clamp_min(1e-12)
    rho = occupied.to(dtype) / vol
    ideal_w = (16.0 / rho.clamp_min(1e-12)).pow(1.0 / 3.0)
    bw = ideal_w.clamp(min=cutoff / 3.0, max=cutoff)[:, None]

    dims = (extent / bw).floor().clamp_min(1).long()
    axis_cap = (occupied.long() * 8 + 64).double().pow(1 / 3).ceil().long()
    dims = torch.minimum(dims, axis_cap[:, None])
    width = (extent / dims).contiguous()

    grid_sizes = dims.prod(dim=1)
    offsets = (grid_sizes.cumsum(0) - grid_sizes).int()
    total_cells = int(grid_sizes.sum())
    if total_cells > torch.iinfo(torch.int32).max:
        raise ValueError("Spatial grid exceeds int32 bin index range")

    dims32 = dims.int().contiguous()
    atom_bin = torch.empty((n, 3), device=device, dtype=torch.int32)
    keys = torch.empty(n, device=device, dtype=torch.int32)
    bin_counts = torch.zeros(total_cells, device=device, dtype=torch.int32)

    with torch.cuda.device(device):
        _assign_obc[(triton.cdiv(n, 256),)](
            pos, batch32, origin, width, dims32, offsets, atom_bin, keys, bin_counts, n, 256
        )
        order = torch.argsort(keys, stable=False).int()
        ends = bin_counts.cumsum(0, dtype=torch.int32)
        starts = ends - bin_counts

        s_pos = torch.empty_like(pos)
        s_batch = torch.empty_like(batch32)
        s_bin = torch.empty_like(atom_bin)
        _gather_obc[(triton.cdiv(n, 256),)](order, pos, batch32, atom_bin, s_pos, s_batch, s_bin, n, 256)

        K = triton.next_power_of_2(cap)
        if n * K >= 2**31:
            raise ValueError("Edge capacity exceeds Triton index limit")
        B = max(64, 2 * K)
        M = 8 if B <= 64 else (4 if B <= 128 else 2)
        out_src = torch.empty((n, K), device=device, dtype=torch.int32)
        counts = torch.empty(n, device=device, dtype=torch.int32)
        _query_obc_2d[(triton.cdiv(n, M),)](
            s_pos,
            s_batch,
            s_bin,
            order,
            width,
            dims32,
            offsets,
            starts,
            ends,
            pos.new_tensor(cutoff),
            pos.new_tensor(cutoff_squared_scalar(cutoff, pos.dtype)),
            cap,
            n,
            out_src,
            counts,
            M,
            K,
            B,
            num_warps=4,
        )
        row_ptr = torch.empty(n + 1, device=device, dtype=torch.long)
        row_ptr[0] = 0
        torch.cumsum(counts, dim=0, dtype=torch.long, out=row_ptr[1:])
        total = int(row_ptr[-1])
        edge_src = batch.new_empty(total)
        if total:
            pack_m = max(1, min(16, 256 // K))
            _pack_obc_csr[(triton.cdiv(n, pack_m),)](
                out_src, row_ptr, edge_src, n, cap, pack_m, K, num_warps=4 if pack_m * K >= 256 else 2
            )
        return row_ptr, edge_src


@triton.jit
def _clamped_radius(cutoff_f64, margin_f64, width_f64, dim):
    dim_f = dim.to(tl.float64)
    span = tl.ceil((cutoff_f64 + margin_f64) / width_f64)
    bounded = tl.minimum(tl.maximum(span, 0.0), (dim - 1).to(tl.float64))
    return tl.where(span >= dim_f, dim - 1, bounded.to(tl.int32))


@triton.jit
def _query_obc_uncapped(
    s_pos,
    s_batch,
    s_bin,
    order,
    width,
    dims,
    grid_offset,
    starts,
    ends,
    cutoff_ptr,
    r2_ptr,
    row_ptr,
    counts,
    out_src,
    out_dst,
    mismatch,
    TILE_S: tl.constexpr,
    IS_FILL: tl.constexpr,
    WRITE_COO: tl.constexpr,
):
    tid = tl.program_id(0).to(tl.int64)
    t_orig = tl.load(order + tid)
    t_orig64 = t_orig.to(tl.int64)
    g = tl.load(s_batch + tid).to(tl.int64)
    tx = tl.load(s_pos + tid * 3 + 0)
    ty = tl.load(s_pos + tid * 3 + 1)
    tz = tl.load(s_pos + tid * 3 + 2)
    bx = tl.load(s_bin + tid * 3 + 0)
    by = tl.load(s_bin + tid * 3 + 1)
    bz = tl.load(s_bin + tid * 3 + 2)

    sx = tl.load(dims + g * 3 + 0)
    sy = tl.load(dims + g * 3 + 1)
    sz = tl.load(dims + g * 3 + 2)
    goff = tl.load(grid_offset + g)

    cutoff_f64 = tl.load(cutoff_ptr)
    margin_f64 = cutoff_f64 * 1e-5
    r2 = tl.load(r2_ptr)
    rx = _clamped_radius(cutoff_f64, margin_f64, tl.load(width + g * 3 + 0), sx)
    ry = _clamped_radius(cutoff_f64, margin_f64, tl.load(width + g * 3 + 1), sy)
    rz = _clamped_radius(cutoff_f64, margin_f64, tl.load(width + g * 3 + 2), sz)

    nx_lo = tl.maximum(0, bx - rx)
    nx_hi = tl.minimum(sx - 1, bx + rx)
    ny_lo = tl.maximum(0, by - ry)
    ny_hi = tl.minimum(sy - 1, by + ry)
    nz_lo = tl.maximum(0, bz - rz)
    nz_hi = tl.minimum(sz - 1, bz + rz)

    cursor = tl.load(row_ptr + t_orig64) if IS_FILL else tl.zeros((), tl.int64)
    row_end = tl.load(row_ptr + t_orig64 + 1) if IS_FILL else tl.zeros((), tl.int64)
    count = tl.zeros((), tl.int64)

    for nx in range(nx_lo, nx_hi + 1):
        for ny in range(ny_lo, ny_hi + 1):
            col = goff.to(tl.int64) + (nx.to(tl.int64) * sy.to(tl.int64) + ny.to(tl.int64)) * sz.to(tl.int64)
            first = tl.load(starts + col + nz_lo).to(tl.int64)
            stop = tl.load(ends + col + nz_hi).to(tl.int64)
            for base in range(first, stop, TILE_S):
                j = base + tl.arange(0, TILE_S)
                active = j < stop
                src = tl.load(order + j, active, 0)
                dx = tx - tl.load(s_pos + j * 3 + 0, active, 0.0)
                dy = ty - tl.load(s_pos + j * 3 + 1, active, 0.0)
                dz = tz - tl.load(s_pos + j * 3 + 2, active, 0.0)
                d2 = tl.fma(dz, dz, tl.fma(dx, dx, dy * dy))
                valid = active & (src != t_orig) & (d2 < r2)
                if IS_FILL:
                    valid_i64 = valid.to(tl.int64)
                    tile_count = tl.sum(valid_i64, 0)
                    if tile_count > 0:
                        if cursor + tile_count > row_end:
                            tl.atomic_max(mismatch, 1)
                        rank = tl.cumsum(valid_i64, 0) - 1
                        slot = cursor + rank
                        write_mask = valid & (slot < row_end)
                        tl.store(out_src + slot, src.to(tl.int64), write_mask)
                        if WRITE_COO:
                            tl.store(out_dst + slot, t_orig64, write_mask)
                        cursor += tile_count
                else:
                    count += tl.sum(valid.to(tl.int64), 0)

    if IS_FILL:
        if cursor < row_end:
            tl.atomic_max(mismatch, 2)
    else:
        tl.store(counts + t_orig64, count)


class _ObcUncappedState(NamedTuple):
    s_pos: torch.Tensor
    s_batch: torch.Tensor
    s_bin: torch.Tensor
    order: torch.Tensor
    width: torch.Tensor
    dims32: torch.Tensor
    offsets: torch.Tensor
    starts: torch.Tensor
    ends: torch.Tensor
    cutoff_t: torch.Tensor
    r2_t: torch.Tensor
    n: int
    device: torch.device


def _prepare_obc_uncapped(
    pos: torch.Tensor,
    cutoff: float,
    batch: torch.Tensor,
    *,
    known_bounds: tuple[int, int] | None = None,
) -> _ObcUncappedState:
    device, dtype = pos.device, pos.dtype
    n = len(pos)
    if known_bounds is not None:
        first, last = known_bounds
    else:
        bmin, bmax = torch.aminmax(batch)
        first, last = torch.stack((bmin, bmax)).tolist()
    if first < 0:
        raise ValueError("Expected nonnegative batch IDs")
    graphs = last + 1
    _check_obc_grid_index_bounds(n, graphs)

    pos = pos.contiguous()
    batch32 = batch.int().contiguous()
    occupied = torch.zeros(graphs, device=device, dtype=torch.int32)
    if graphs == 1:
        occupied.fill_(n)
        lo = pos.amin(dim=0, keepdim=True)
        hi = pos.amax(dim=0, keepdim=True)
    else:
        occupied.scatter_add_(0, batch, torch.ones(1, dtype=torch.int32, device=device).expand_as(batch))
        idx = batch[:, None].expand(-1, 3)
        lo = torch.full((graphs, 3), float("inf"), device=device, dtype=dtype)
        hi = -lo
        lo.scatter_reduce_(0, idx, pos, reduce="amin", include_self=True)
        hi.scatter_reduce_(0, idx, pos, reduce="amax", include_self=True)
        lo = torch.where(occupied[:, None] > 0, lo, 0)
        hi = torch.where(occupied[:, None] > 0, hi, 0)

    lo_d = lo.double()
    hi_d = hi.double()
    eps = torch.clamp(torch.maximum(lo_d.abs(), hi_d.abs()) * 1e-12, min=1e-5)
    origin = (lo_d - eps).contiguous()
    extent = (hi_d - lo_d + 2.0 * eps).clamp_min(1e-12)
    vol = extent.prod(dim=1).clamp_min(1e-12)
    rho = occupied.double() / vol
    ideal_w = (16.0 / rho.clamp_min(1e-12)).pow(1.0 / 3.0)
    cutoff_d = float(cutoff)
    bw = ideal_w.clamp(min=cutoff_d / 3.0, max=cutoff_d)[:, None]

    dims = (extent / bw).floor().clamp_min(1).long()
    axis_cap = (occupied.long() * 8 + 64).double().pow(1 / 3).ceil().long()
    dims = torch.minimum(dims, axis_cap[:, None])
    width = (extent / dims).contiguous()

    grid_sizes = dims.prod(dim=1)
    offsets = (grid_sizes.cumsum(0) - grid_sizes).int()
    total_cells = int(grid_sizes.sum())
    if total_cells > torch.iinfo(torch.int32).max:
        raise ValueError("Spatial grid exceeds int32 bin index range")

    dims32 = dims.int().contiguous()
    atom_bin = torch.empty((n, 3), device=device, dtype=torch.int32)
    keys = torch.empty(n, device=device, dtype=torch.int32)
    bin_counts = torch.zeros(total_cells, device=device, dtype=torch.int32)

    with torch.cuda.device(device):
        _assign_obc[(triton.cdiv(n, 256),)](
            pos, batch32, origin, width, dims32, offsets, atom_bin, keys, bin_counts, n, 256
        )
        order = torch.argsort(keys, stable=True).int()
        ends = bin_counts.cumsum(0, dtype=torch.int32)
        starts = ends - bin_counts
        s_pos = torch.empty_like(pos)
        s_batch = torch.empty_like(batch32)
        s_bin = torch.empty_like(atom_bin)
        _gather_obc[(triton.cdiv(n, 256),)](order, pos, batch32, atom_bin, s_pos, s_batch, s_bin, n, 256)

    cutoff_t = torch.tensor(cutoff_d, device=device, dtype=torch.float64)
    r2_t = pos.new_tensor(cutoff_squared_scalar(cutoff, pos.dtype))
    return _ObcUncappedState(
        s_pos, s_batch, s_bin, order, width, dims32, offsets, starts, ends, cutoff_t, r2_t, n, device
    )


def _fill_obc_uncapped(
    state: _ObcUncappedState,
    row_ptr: torch.Tensor,
    total_edges: int,
    *,
    write_coo: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    dummy = torch.empty(1, device=state.device, dtype=torch.int64)
    mismatch = torch.zeros(1, device=state.device, dtype=torch.int32)
    if write_coo:
        edges = torch.empty((2, total_edges), device=state.device, dtype=torch.int64)
        out_src, out_dst = edges[0], edges[1]
    else:
        edges = None
        out_src = torch.empty(total_edges, device=state.device, dtype=torch.int64)
        out_dst = dummy
    with torch.cuda.device(state.device):
        _query_obc_uncapped[(state.n,)](
            state.s_pos,
            state.s_batch,
            state.s_bin,
            state.order,
            state.width,
            state.dims32,
            state.offsets,
            state.starts,
            state.ends,
            state.cutoff_t,
            state.r2_t,
            row_ptr,
            dummy,
            out_src,
            out_dst,
            mismatch,
            128,
            True,
            write_coo,
            num_warps=4,
        )
    code = int(mismatch.item())
    if code != 0:
        raise RuntimeError(f"Uncapped OBC fill mismatch (code={code})")
    return edges if write_coo else (row_ptr, out_src)


@torch.no_grad()
def open_grid_uncapped(
    pos: torch.Tensor,
    cutoff: float,
    batch: torch.Tensor,
    *,
    return_csr: bool,
    known_bounds: tuple[int, int] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Deterministic two-pass uncapped FP32/FP64 OBC spatial-grid radius search."""
    state = _prepare_obc_uncapped(pos, cutoff, batch, known_bounds=known_bounds)
    counts = torch.empty(state.n, device=state.device, dtype=torch.int64)
    dummy = torch.empty(1, device=state.device, dtype=torch.int64)
    mismatch = torch.zeros(1, device=state.device, dtype=torch.int32)
    with torch.cuda.device(state.device):
        _query_obc_uncapped[(state.n,)](
            state.s_pos,
            state.s_batch,
            state.s_bin,
            state.order,
            state.width,
            state.dims32,
            state.offsets,
            state.starts,
            state.ends,
            state.cutoff_t,
            state.r2_t,
            dummy,
            counts,
            dummy,
            dummy,
            mismatch,
            128,
            False,
            False,
            num_warps=4,
        )
    row_ptr, total_edges = checked_uncapped_row_ptr(counts, has_offsets=False)
    if total_edges == 0:
        if return_csr:
            return row_ptr, batch.new_empty(0)
        return batch.new_empty((2, 0))
    return _fill_obc_uncapped(state, row_ptr, total_edges, write_coo=not return_csr)
