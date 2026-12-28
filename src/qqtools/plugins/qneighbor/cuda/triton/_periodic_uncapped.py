"""Deterministic two-pass uncapped Triton periodic radius search."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from ..._boundary import checked_uncapped_row_ptr, cutoff_squared_scalar
from ..._knn_pbc import _U64
from ._periodic_bounded import _bins
from ._periodic_geometry import PeriodicGeometry, prepare_image_bounds
from ._periodic_whole import _image_translation, _images


@triton.jit
def _scan_pbc_uncapped(
    pos,
    cell,
    g,
    target,
    tx,
    ty,
    tz,
    owners,
    trans,
    shifts,
    perm,
    start,
    stop,
    r2,
    cursor,
    row_end,
    count,
    out_src,
    out_dst,
    out_off,
    mismatch,
    TILE_S: tl.constexpr,
    SORTED: tl.constexpr,
    IS_FILL: tl.constexpr,
    WRITE_COO: tl.constexpr,
):
    for base in range(start, stop, TILE_S):
        j = base + tl.arange(0, TILE_S)
        active = j < stop
        ghost = tl.load(perm + j, active, 0) if SORTED else tl.where(active, j, 0)
        src = tl.load(owners + ghost, active, 0)
        sx, sy, sz = _image_translation(trans, shifts, None, cell, g, target, src, ghost, active)
        dx = tx - tl.load(pos + src * 3 + 0, active, 0.0) + sx
        dy = ty - tl.load(pos + src * 3 + 1, active, 0.0) + sy
        dz = tz - tl.load(pos + src * 3 + 2, active, 0.0) + sz
        identity = src == target
        check_shift = active & identity
        for a in tl.static_range(3):
            identity &= tl.load(shifts + 3 * ghost + a, check_shift, 0) == 0
        d2 = tl.fma(dz, dz, tl.fma(dx, dx, dy * dy))
        valid = active & ~identity & (d2 < r2)
        if IS_FILL:
            valid_i64 = valid.to(tl.int64)
            tile_count = tl.sum(valid_i64, 0)
            if tile_count > 0:
                if cursor + tile_count > row_end:
                    tl.atomic_max(mismatch, 1)
                slot = cursor + tl.cumsum(valid_i64, 0) - 1
                write_mask = valid & (slot < row_end)
                tl.store(out_src + slot, src.to(tl.int64), write_mask)
                if WRITE_COO:
                    tl.store(out_dst + slot, target.to(tl.int64), write_mask)
                for a in tl.static_range(3):
                    sh = tl.load(shifts + 3 * ghost + a, write_mask, 0).to(tl.int64)
                    tl.store(out_off + slot * 3 + a, sh, write_mask)
                cursor += tile_count
        else:
            count += tl.sum(valid.to(tl.int64), 0)
    return cursor, count


@triton.jit
def _query_pbc_uncapped(
    pos,
    cell,
    batch,
    ends,
    owners,
    trans,
    shifts,
    perm,
    cell_ends,
    base,
    shape,
    target_bins,
    radius,
    row_ptr,
    counts,
    out_src,
    out_dst,
    out_off,
    mismatch,
    TILE_S: tl.constexpr,
    SORTED: tl.constexpr,
    IS_FILL: tl.constexpr,
    WRITE_COO: tl.constexpr,
):
    target = tl.program_id(0)
    g = tl.load(batch + target)
    tx = tl.load(pos + target * 3 + 0)
    ty = tl.load(pos + target * 3 + 1)
    tz = tl.load(pos + target * 3 + 2)
    r2 = tl.load(radius)
    cursor = tl.load(row_ptr + target) if IS_FILL else tl.zeros((), tl.int64)
    row_end = tl.load(row_ptr + target + 1) if IS_FILL else tl.zeros((), tl.int64)
    count = tl.zeros((), tl.int64)

    if SORTED:
        sx = tl.load(shape + g * 3 + 0)
        sy = tl.load(shape + g * 3 + 1)
        sz = tl.load(shape + g * 3 + 2)
        bx = tl.load(target_bins + 3 * target + 0)
        by = tl.load(target_bins + 3 * target + 1)
        bz = tl.load(target_bins + 3 * target + 2)
        off = tl.load(base + g)
        for xx in range(tl.maximum(0, bx - 1), tl.minimum(sx, bx + 2)):
            for yy in range(tl.maximum(0, by - 1), tl.minimum(sy, by + 2)):
                col = off + (xx * sy + yy) * sz
                begin = col + tl.maximum(0, bz - 1)
                last = col + tl.minimum(sz - 1, bz + 1)
                first = tl.load(cell_ends + begin - 1, begin > 0, 0)
                stop = tl.load(cell_ends + last)
                if stop > first:
                    cursor, count = _scan_pbc_uncapped(
                        pos,
                        cell,
                        g,
                        target,
                        tx,
                        ty,
                        tz,
                        owners,
                        trans,
                        shifts,
                        perm,
                        first,
                        stop,
                        r2,
                        cursor,
                        row_end,
                        count,
                        out_src,
                        out_dst,
                        out_off,
                        mismatch,
                        TILE_S,
                        SORTED,
                        IS_FILL,
                        WRITE_COO,
                    )
    else:
        first = tl.load(ends + g - 1, g > 0, 0).to(tl.int32)
        stop = tl.load(ends + g).to(tl.int32)
        cursor, count = _scan_pbc_uncapped(
            pos,
            cell,
            g,
            target,
            tx,
            ty,
            tz,
            owners,
            trans,
            shifts,
            perm,
            first,
            stop,
            r2,
            cursor,
            row_end,
            count,
            out_src,
            out_dst,
            out_off,
            mismatch,
            TILE_S,
            SORTED,
            IS_FILL,
            WRITE_COO,
        )

    if IS_FILL:
        if cursor < row_end:
            tl.atomic_max(mismatch, 2)
    else:
        tl.store(counts + target, count)


class _PbcUncappedState(NamedTuple):
    pos: torch.Tensor
    cell: torch.Tensor
    batch: torch.Tensor
    ends: torch.Tensor
    owners: torch.Tensor
    trans: torch.Tensor
    shifts: torch.Tensor
    perm: torch.Tensor
    cell_ends: torch.Tensor
    base: torch.Tensor
    dims: torch.Tensor
    target_bins: torch.Tensor
    r2_t: torch.Tensor
    has_spatial_bins: bool
    n: int
    device: torch.device


def _prepare_pbc_uncapped(
    pos: torch.Tensor,
    cell: torch.Tensor,
    mask: torch.Tensor | None,
    batch: torch.Tensor,
    cutoff: float,
    geometry: PeriodicGeometry,
) -> _PbcUncappedState:
    low, shape, starts, ends, total, atom_max, graph_max = prepare_image_bounds(geometry, mask, allow_chunked=False)
    owners = low.new_empty(total)
    shifts = low.new_empty(total, 3)
    trans = pos.new_empty(total, 3)
    with torch.cuda.device(pos.device):
        _images[(len(pos),)](
            cell,
            batch,
            geometry.order,
            starts,
            low,
            shape,
            owners,
            shifts,
            trans,
            min(1024, triton.next_power_of_2(atom_max)),
        )
        has_spatial_bins = graph_max > 2048
        if has_spatial_bins:
            if len(cell) == 1:
                origins = pos.amin(dim=0, keepdim=True).double()
                hi = pos.amax(dim=0, keepdim=True).double()
            else:
                origins = pos.new_full((len(cell), 3), torch.inf)
                hi = -origins
                idx = batch[:, None].expand_as(pos)
                origins.scatter_reduce_(0, idx, pos, reduce="amin")
                hi.scatter_reduce_(0, idx, pos, reduce="amax")
                origins = torch.where(origins.isfinite(), origins, 0).double()
                hi = torch.where(hi.isfinite(), hi, 0).double()
            extent = (hi - origins).clamp_min(0)
            pad = (extent + cutoff) * (16.0 * _U64)
            width = cutoff + geometry.wrap_abs + geometry.cart_rel * cutoff + pad
            axis_cap = (
                (batch.new_zeros(len(cell)).scatter_add_(0, batch, torch.ones_like(batch)) * 8 + 64)
                .double()
                .pow(1 / 3)
                .ceil()
            )
            width = torch.maximum(width, extent / axis_cap[:, None]).contiguous()
            dims = (extent / width).floor().int() + 1
            volumes = dims.prod(1)
            base = (volumes.cumsum(0) - volumes).int()
            count = int(volumes.sum())
            if count >= 2**31:
                raise ValueError("Too many spatial bins")
            target_bins = low.new_empty(len(pos), 3)
            keys = low.new_empty(total)
            counts_bin = low.new_zeros(count)
            for ghost, n_items in ((False, len(pos)), (True, total)):
                _bins[(triton.cdiv(n_items, 128),)](
                    pos,
                    owners,
                    trans,
                    batch,
                    origins,
                    dims,
                    base,
                    width,
                    keys,
                    counts_bin,
                    target_bins,
                    n_items,
                    128,
                    ghost,
                )
            perm = torch.argsort(keys, stable=True).int()
            cell_ends = counts_bin.cumsum(0, dtype=torch.int32)
        else:
            perm = cell_ends = base = dims = target_bins = owners
    r2_t = pos.new_tensor(cutoff_squared_scalar(cutoff, pos.dtype))
    return _PbcUncappedState(
        pos,
        cell,
        batch,
        ends,
        owners,
        trans,
        shifts,
        perm,
        cell_ends,
        base,
        dims,
        target_bins,
        r2_t,
        has_spatial_bins,
        len(pos),
        pos.device,
    )


def _launch_pbc_uncapped(
    state: _PbcUncappedState, row_ptr, counts, out_src, out_dst, out_off, mismatch, *, is_fill: bool, write_coo: bool
):
    with torch.cuda.device(state.device):
        _query_pbc_uncapped[(state.n,)](
            state.pos,
            state.cell,
            state.batch,
            state.ends,
            state.owners,
            state.trans,
            state.shifts,
            state.perm,
            state.cell_ends,
            state.base,
            state.dims,
            state.target_bins,
            state.r2_t,
            row_ptr,
            counts,
            out_src,
            out_dst,
            out_off,
            mismatch,
            128,
            state.has_spatial_bins,
            is_fill,
            write_coo,
            num_warps=4,
        )


def _fill_pbc_uncapped(state: _PbcUncappedState, row_ptr: torch.Tensor, total_edges: int, *, write_coo: bool):
    dummy = torch.empty(1, device=state.device, dtype=torch.int64)
    mismatch = torch.zeros(1, device=state.device, dtype=torch.int32)
    offsets = torch.empty((total_edges, 3), device=state.device, dtype=torch.int64)
    if write_coo:
        edges = torch.empty((2, total_edges), device=state.device, dtype=torch.int64)
        out_src, out_dst = edges[0], edges[1]
    else:
        edges = None
        out_src = torch.empty(total_edges, device=state.device, dtype=torch.int64)
        out_dst = dummy
    _launch_pbc_uncapped(state, row_ptr, dummy, out_src, out_dst, offsets, mismatch, is_fill=True, write_coo=write_coo)
    code = int(mismatch.item())
    if code != 0:
        raise RuntimeError(f"Uncapped PBC fill mismatch (code={code})")
    return (edges, offsets) if write_coo else (row_ptr, out_src, offsets)


def _search_uncapped_impl(pos, cell, mask, batch, cutoff, geometry: PeriodicGeometry, *, write_coo: bool):
    state = _prepare_pbc_uncapped(pos, cell, mask, batch, cutoff, geometry)
    counts = torch.empty(state.n, device=state.device, dtype=torch.int64)
    dummy = torch.empty(1, device=state.device, dtype=torch.int64)
    mismatch = torch.zeros(1, device=state.device, dtype=torch.int32)
    _launch_pbc_uncapped(state, dummy, counts, dummy, dummy, dummy, mismatch, is_fill=False, write_coo=False)
    row_ptr, total_edges = checked_uncapped_row_ptr(counts, has_offsets=True)
    if total_edges == 0:
        empty_off = batch.new_empty((0, 3))
        return (batch.new_empty((2, 0)), empty_off) if write_coo else (row_ptr, batch.new_empty(0), empty_off)
    return _fill_pbc_uncapped(state, row_ptr, total_edges, write_coo=write_coo)


@torch.no_grad()
def search_uncapped(pos, cell, mask, batch, cutoff, geometry: PeriodicGeometry):
    """Deterministic two-pass uncapped Triton periodic search returning COO."""
    return _search_uncapped_impl(pos, cell, mask, batch, cutoff, geometry, write_coo=True)


@torch.no_grad()
def search_uncapped_csr(pos, cell, mask, batch, cutoff, geometry: PeriodicGeometry):
    """Deterministic two-pass uncapped Triton periodic search returning CSR."""
    return _search_uncapped_impl(pos, cell, mask, batch, cutoff, geometry, write_coo=False)
