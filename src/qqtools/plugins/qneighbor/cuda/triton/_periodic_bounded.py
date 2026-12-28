"""Periodic radius graph with automatic whole, streaming or spatial queries."""

import torch
import triton
import triton.language as tl

from ..._boundary import cutoff_squared_scalar
from ..._knn_pbc import _U64
from ._periodic_geometry import PeriodicGeometry, prepare_image_bounds
from ._periodic_whole import (
    _image_translation,
    _images,
    _nearest,
    _nearest_csr,
    _pack_csr,
    _ranked_images,
    _search_radius_chunked,
    _search_radius_chunked_csr,
)


@triton.jit
def _visit(
    pos,
    winding,
    cell,
    graph,
    target,
    tx,
    ty,
    tz,
    owners,
    trans,
    shifts,
    order,
    start,
    end,
    r2,
    best,
    best_id,
    threshold,
    K: tl.constexpr,
    B: tl.constexpr,
    SORTED: tl.constexpr,
):
    lane = tl.arange(0, B)
    for cursor in range(start, end, B - K):
        j = cursor + lane - K
        active = (lane >= K) & (j < end)
        if SORTED:
            ghost = tl.load(order + j, active, 0)
        else:
            ghost = tl.where(active, j, 0)
        src = tl.load(owners + ghost, active, 0)
        sx, sy, sz = _image_translation(trans, shifts, winding, cell, graph, target, src, ghost, active)
        dx = tx - tl.load(pos + src * 3) + sx
        dy = ty - tl.load(pos + src * 3 + 1) + sy
        dz = tz - tl.load(pos + src * 3 + 2) + sz
        identity = src == target
        check_shift = active & identity
        for a in tl.static_range(3):
            identity &= tl.load(shifts + 3 * ghost + a, check_shift, 0) == 0
        d = tl.fma(dz, dz, tl.fma(dx, dx, dy * dy))
        valid = active & ~identity & (d < r2)
        if pos.dtype.element_ty == tl.float32:
            score = ~((d.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | ghost.to(tl.uint64))
            score = tl.where(valid, score, 0)
            if tl.max(score, 0) > threshold:
                best = tl.sort(tl.where(lane < K, best, score), descending=True)
                threshold = tl.max(tl.where(lane == K - 1, best, 0), 0)
        else:
            score = tl.where(valid, ~d.to(tl.uint64, bitcast=True), 0)
            highest = tl.max(score, 0)
            if (highest != 0) & (highest >= threshold):
                best = tl.where(lane < K, best, score)
                best_id = tl.where(lane < K, best_id, tl.where(valid, ghost, -1))
                for level in tl.static_range(1, tl.constexpr(B.bit_length())):
                    for step in tl.static_range(level):
                        partner = lane ^ (1 << (level - 1 - step))
                        other = tl.gather(best, partner, 0)
                        ids = tl.gather(best_id, partner, 0)
                        high = ((lane & (1 << level)) == 0) == ((lane & (1 << (level - 1 - step))) == 0)
                        better = (other > best) | ((other == best) & (ids < best_id))
                        worse = (other < best) | ((other == best) & (ids > best_id))
                        swap = tl.where(high, better, worse)
                        best = tl.where(swap, other, best)
                        best_id = tl.where(swap, ids, best_id)
                threshold = tl.max(tl.where(lane == K - 1, best, 0), 0)
    return best, best_id, threshold


@triton.jit
def _query(
    pos,
    winding,
    cell,
    batch,
    ends,
    owners,
    trans,
    shifts,
    order,
    cell_ends,
    base,
    shape,
    target_bins,
    radius,
    selected,
    degrees,
    cap,
    K: tl.constexpr,
    B: tl.constexpr,
    SORTED: tl.constexpr,
):
    target = tl.program_id(0)
    g = tl.load(batch + target)
    tx = tl.load(pos + target * 3)
    ty = tl.load(pos + target * 3 + 1)
    tz = tl.load(pos + target * 3 + 2)
    best = tl.full((B,), 0, tl.uint64)
    best_id = tl.full((B,), -1, tl.int32)
    threshold = tl.full((), 0, tl.uint64)
    r2 = tl.load(radius)
    if SORTED:
        sx = tl.load(shape + g * 3)
        sy = tl.load(shape + g * 3 + 1)
        sz = tl.load(shape + g * 3 + 2)
        x = tl.load(target_bins + 3 * target)
        y = tl.load(target_bins + 3 * target + 1)
        z = tl.load(target_bins + 3 * target + 2)
        off = tl.load(base + g)
        for xx in range(tl.maximum(0, x - 1), tl.minimum(sx, x + 2)):
            for yy in range(tl.maximum(0, y - 1), tl.minimum(sy, y + 2)):
                col = off + (xx * sy + yy) * sz
                begin = col + tl.maximum(0, z - 1)
                last = col + tl.minimum(sz - 1, z + 1)
                first = tl.load(cell_ends + begin - 1, begin > 0, 0)
                stop = tl.load(cell_ends + last)
                best, best_id, threshold = _visit(
                    pos,
                    winding,
                    cell,
                    g,
                    target,
                    tx,
                    ty,
                    tz,
                    owners,
                    trans,
                    shifts,
                    order,
                    first,
                    stop,
                    r2,
                    best,
                    best_id,
                    threshold,
                    K,
                    B,
                    SORTED,
                )
    else:
        first = tl.load(ends + g - 1, g > 0, 0).to(tl.int32)
        stop = tl.load(ends + g).to(tl.int32)
        best, best_id, threshold = _visit(
            pos,
            winding,
            cell,
            g,
            target,
            tx,
            ty,
            tz,
            owners,
            trans,
            shifts,
            order,
            first,
            stop,
            r2,
            best,
            best_id,
            threshold,
            K,
            B,
            SORTED,
        )
    if pos.dtype.element_ty == tl.float32:
        winners = tl.gather(best, tl.arange(0, K), 0)
        chosen = tl.where(winners != 0, (~winners).to(tl.uint32).to(tl.int32), -1)
    else:
        chosen = tl.gather(best_id, tl.arange(0, K), 0)
    tl.store(selected + target * K + tl.arange(0, K), chosen)
    tl.store(degrees + target, tl.sum(((tl.arange(0, K) < cap) & (chosen >= 0)).to(tl.int32), 0))


@triton.jit
def _pack(selected, owners, shifts, ends, edge, offset, nedges, cap, K: tl.constexpr):
    target = tl.program_id(0)
    lane = tl.arange(0, K)
    idx = tl.load(selected + target * K + lane)
    valid = (lane < cap) & (idx >= 0)
    start = tl.load(ends + target - 1, target > 0, 0)
    j = start + lane
    src = tl.load(owners + idx, valid, 0)
    tl.store(edge + j, src, valid)
    tl.store(edge + nedges + j, target, valid)
    for a in tl.static_range(3):
        v = tl.load(shifts + 3 * idx + a, valid, 0)
        tl.store(offset + 3 * j + a, v, valid)


@triton.jit
def _bins(
    pos,
    owners,
    trans,
    batch,
    origin,
    dims,
    base,
    width,
    keys,
    counts,
    target_bins,
    n,
    B: tl.constexpr,
    GHOST: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < n
    if GHOST:
        src = tl.load(owners + i, valid, 0)
    else:
        src = i
    g = tl.load(batch + src, valid, 0)
    key = tl.load(base + g)
    rel = tl.full((B,), 0, tl.int32)
    for a in tl.static_range(3):
        origin_a = tl.load(origin + g * 3 + a)
        # Subtract the per-graph bin origin before ghost translation so large
        # rigid translations cancel cleanly in FP64 instead of truncating `trans`.
        p = tl.load(pos + src * 3 + a, valid, 0.0).to(tl.float64) - origin_a
        if GHOST:
            p -= tl.load(trans + i * 3 + a, valid, 0.0).to(tl.float64)
        dim = tl.load(dims + g * 3 + a)
        b = tl.minimum(tl.maximum(tl.floor(p / tl.load(width + g * 3 + a)), 0.0), (dim - 1).to(tl.float64)).to(tl.int32)
        rel = rel * dim + b
        if not GHOST:
            tl.store(target_bins + i * 3 + a, b, valid)
    if GHOST:
        tl.store(keys + i, key + rel, valid)
        tl.atomic_add(counts + key + rel, 1, valid, sem="relaxed")


def search_bounded(pos, cell, mask, batch, cutoff, cap, geometry: PeriodicGeometry, *, ranking=None, image_bounds=None):
    low, shape, starts, ends, total, atom_max, graph_max = (
        prepare_image_bounds(geometry, mask, allow_chunked=(ranking is None)) if image_bounds is None else image_bounds
    )
    K = triton.next_power_of_2(cap)
    if ranking is None and (total >= 2**31 // 3 or atom_max > 1048576 or len(pos) * K >= 2**31):
        return _search_radius_chunked(pos, cell, batch, cutoff, cap, geometry, low, shape)
    if len(pos) * K >= 2**31:
        raise ValueError("Expansion exceeds the supported index or image tile budget")
    owners = low.new_empty(total)
    shifts = low.new_empty(total, 3)
    trans = pos.new_empty(total, 3)
    selected = low.new_empty(len(pos), K)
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
        coordinates, winding = (pos, None) if ranking is None else ranking
        has_spatial_bins = graph_max > 2048
        if graph_max <= 1024:
            B = triton.next_power_of_2(max(graph_max, K))
            _nearest[(len(pos),)](
                coordinates,
                batch,
                ends,
                owners,
                shifts,
                trans,
                winding,
                cell,
                pos.new_tensor(cutoff_squared_scalar(cutoff, pos.dtype)),
                selected,
                K,
                B,
                B.bit_length() - 1,
            )
        else:
            perm = cell_ends = base = dims = target_bins = owners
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
                # Pad each Cartesian bin width by the unified coordinate-rounding bound so
                # every ghost within cutoff in original-frame arithmetic stays within +/-1 bin.
                extent = (hi - origins).clamp_min(0)
                pad = (extent + cutoff) * (16.0 * _U64)
                width = cutoff + geometry.wrap_abs + geometry.cart_rel * cutoff + pad
                # A larger width on elongated/sparse graphs bounds metadata.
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
                counts = low.new_zeros(count)
                for ghost, n in ((False, len(pos)), (True, total)):
                    _bins[(triton.cdiv(n, 128),)](
                        pos, owners, trans, batch, origins, dims, base, width, keys, counts, target_bins, n, 128, ghost
                    )
                perm = keys.argsort().int()
                cell_ends = counts.cumsum(0, dtype=torch.int32)
            B = max(256, 2 * K)
            degrees = low.new_empty(len(pos))
            _query[(len(pos),)](
                coordinates,
                winding,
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
                pos.new_tensor(cutoff_squared_scalar(cutoff, pos.dtype)),
                selected,
                degrees,
                cap,
                K,
                B,
                has_spatial_bins,
            )
            if ranking is not None:
                return _ranked_images(selected, owners, shifts, cap)
            edge_ends = degrees.cumsum(0)
            edge_count = int(edge_ends[-1])
            edge = batch.new_empty((2, edge_count))
            offsets = batch.new_empty((edge_count, 3))
            if edge_count:
                _pack[(len(pos),)](selected, owners, shifts, edge_ends, edge, offsets, edge_count, cap, K)
            return edge, offsets
    if ranking is not None:
        return _ranked_images(selected, owners, shifts, cap)
    selected = selected[:, :cap]
    target, slot = (selected >= 0).nonzero(as_tuple=True)
    chosen = selected[target, slot].long()
    return torch.stack((owners[chosen].long(), target)), shifts[chosen].long()


def search_bounded_csr(pos, cell, mask, batch, cutoff, cap, geometry: PeriodicGeometry, *, image_bounds=None):
    """Bounded periodic search returning direct target-major CSR."""
    low, shape, starts, ends, total, atom_max, graph_max = (
        prepare_image_bounds(geometry, mask, allow_chunked=True) if image_bounds is None else image_bounds
    )
    K = triton.next_power_of_2(cap)
    if total >= 2**31 // 3 or atom_max > 1048576 or len(pos) * K >= 2**31:
        return _search_radius_chunked_csr(pos, cell, batch, cutoff, cap, geometry, low, shape)
    owners = low.new_empty(total)
    shifts = low.new_empty(total, 3)
    trans = pos.new_empty(total, 3)
    selected = low.new_empty(len(pos), K)
    degrees = low.new_empty(len(pos))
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
        if graph_max <= 1024:
            B = triton.next_power_of_2(max(graph_max, K))
            _nearest_csr[(len(pos),)](
                pos,
                batch,
                ends,
                owners,
                shifts,
                trans,
                None,
                cell,
                pos.new_tensor(cutoff_squared_scalar(cutoff, pos.dtype)),
                selected,
                degrees,
                cap,
                K,
                B,
                B.bit_length() - 1,
            )
        else:
            perm = cell_ends = base = dims = target_bins = owners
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
                counts = low.new_zeros(count)
                for ghost, n in ((False, len(pos)), (True, total)):
                    _bins[(triton.cdiv(n, 128),)](
                        pos, owners, trans, batch, origins, dims, base, width, keys, counts, target_bins, n, 128, ghost
                    )
                perm = keys.argsort().int()
                cell_ends = counts.cumsum(0, dtype=torch.int32)
            B = max(256, 2 * K)
            _query[(len(pos),)](
                pos,
                None,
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
                pos.new_tensor(cutoff_squared_scalar(cutoff, pos.dtype)),
                selected,
                degrees,
                cap,
                K,
                B,
                has_spatial_bins,
            )
        row_ptr = torch.empty(len(pos) + 1, device=pos.device, dtype=torch.long)
        row_ptr[0] = 0
        torch.cumsum(degrees, dim=0, dtype=torch.long, out=row_ptr[1:])
        edge_count = int(row_ptr[-1])
        edge_src = batch.new_empty(edge_count)
        offsets = batch.new_empty((edge_count, 3))
        if edge_count:
            pack_m = max(1, min(16, 256 // K))
            _pack_csr[(triton.cdiv(len(pos), pack_m),)](
                selected,
                owners,
                shifts,
                row_ptr,
                edge_src,
                offsets,
                len(pos),
                cap,
                pack_m,
                K,
                num_warps=4 if pack_m * K >= 256 else 2,
            )
    return row_ptr, edge_src, offsets
