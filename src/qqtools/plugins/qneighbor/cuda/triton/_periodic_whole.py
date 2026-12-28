"""Whole-graph Triton periodic query and fallback for large neighbor caps."""

import torch
import triton
import triton.language as tl

from ..._boundary import cutoff_squared_scalar
from ._periodic_geometry import PeriodicGeometry, prepare_image_bounds
from .obc import _select


@triton.jit
def _images(cell, batch, order, starts, low, shape, owners, shifts, translation, B: tl.constexpr):
    atom = tl.program_id(0)
    src = tl.load(order + atom)
    graph = tl.load(batch + src)
    ny = tl.load(shape + 3 * atom + 1)
    nz = tl.load(shape + 3 * atom + 2)
    total_atom = tl.load(shape + 3 * atom) * ny * nz
    base_start = tl.load(starts + atom)
    low_x = tl.load(low + 3 * atom)
    low_y = tl.load(low + 3 * atom + 1)
    low_z = tl.load(low + 3 * atom + 2)
    for offset in range(0, total_atom, B):
        lane = offset + tl.arange(0, B)
        active = lane < total_atom
        sx = low_x + lane // (ny * nz)
        sy = low_y + lane // nz % ny
        sz = low_z + lane % nz
        ghost = base_start + lane
        tl.store(owners + ghost, src, active)
        tl.store(shifts + ghost * 3, sx, active)
        tl.store(shifts + ghost * 3 + 1, sy, active)
        tl.store(shifts + ghost * 3 + 2, sz, active)
        for axis in tl.static_range(3):
            base = cell + graph * 9 + axis
            t = tl.fma(
                sz.to(cell.dtype.element_ty),
                tl.load(base + 6),
                tl.fma(sy.to(cell.dtype.element_ty), tl.load(base + 3), sx.to(cell.dtype.element_ty) * tl.load(base)),
            )
            tl.store(translation + ghost * 3 + axis, t, active)


@triton.jit
def _image_translation(translation, shifts, winding, cell, graph, target, src, ghost, mask):
    if winding is None:
        return (
            tl.load(translation + ghost * 3, mask, 0),
            tl.load(translation + ghost * 3 + 1, mask, 0),
            tl.load(translation + ghost * 3 + 2, mask, 0),
        )
    else:
        # Combine integer windings before conversion. A zero net offset must
        # leave even sub-ulp separations across a bin boundary untouched.
        offset = ()
        for a in tl.static_range(3):
            w = tl.load(winding + src * 3 + a) - tl.load(winding + target * 3 + a)
            offset += ((w + tl.load(shifts + ghost * 3 + a, mask, 0)).to(cell.dtype.element_ty),)
        xyz = ()
        for a in tl.static_range(3):
            base = cell + graph * 9 + a
            xyz += (offset[0] * tl.load(base) + offset[1] * tl.load(base + 3) + offset[2] * tl.load(base + 6),)
        return xyz


@triton.jit
def _nearest(
    pos,
    batch,
    ends,
    owners,
    shifts,
    translation,
    winding,
    cell,
    radius_sq,
    output,
    K: tl.constexpr,
    B: tl.constexpr,
    LOG: tl.constexpr,
):
    target = tl.program_id(0)
    graph = tl.load(batch + target)
    start = tl.load(ends + graph - 1, graph > 0, 0)
    stop = tl.load(ends + graph)
    ghost = start + tl.arange(0, B)
    mask = ghost < stop
    src = tl.load(owners + ghost, mask, 0)
    identity = src == target
    sx, sy, sz = _image_translation(translation, shifts, winding, cell, graph, target, src, ghost, mask)
    dx = tl.load(pos + target * 3) - tl.load(pos + src * 3) + sx
    dy = tl.load(pos + target * 3 + 1) - tl.load(pos + src * 3 + 1) + sy
    dz = tl.load(pos + target * 3 + 2) - tl.load(pos + src * 3 + 2) + sz
    for axis in tl.static_range(3):
        identity = identity & (tl.load(shifts + ghost * 3 + axis, mask, 0) == 0)
    d2 = tl.fma(dz, dz, tl.fma(dx, dx, dy * dy))
    # The low word orders equally distant ghosts by source and integer offset.
    selected = _select(d2, ghost, mask & ~identity & (d2 < tl.load(radius_sq)), K, B, LOG)
    tl.store(output + target * K + tl.arange(0, K), selected)


@triton.jit
def _nearest_csr(
    pos,
    batch,
    ends,
    owners,
    shifts,
    translation,
    winding,
    cell,
    radius_sq,
    output,
    degrees,
    cap,
    K: tl.constexpr,
    B: tl.constexpr,
    LOG: tl.constexpr,
):
    target = tl.program_id(0)
    graph = tl.load(batch + target)
    start = tl.load(ends + graph - 1, graph > 0, 0)
    stop = tl.load(ends + graph)
    ghost = start + tl.arange(0, B)
    mask = ghost < stop
    src = tl.load(owners + ghost, mask, 0)
    identity = src == target
    sx, sy, sz = _image_translation(translation, shifts, winding, cell, graph, target, src, ghost, mask)
    dx = tl.load(pos + target * 3) - tl.load(pos + src * 3) + sx
    dy = tl.load(pos + target * 3 + 1) - tl.load(pos + src * 3 + 1) + sy
    dz = tl.load(pos + target * 3 + 2) - tl.load(pos + src * 3 + 2) + sz
    for axis in tl.static_range(3):
        identity = identity & (tl.load(shifts + ghost * 3 + axis, mask, 0) == 0)
    d2 = tl.fma(dz, dz, tl.fma(dx, dx, dy * dy))
    selected = _select(d2, ghost, mask & ~identity & (d2 < tl.load(radius_sq)), K, B, LOG)
    lane = tl.arange(0, K)
    tl.store(output + target.to(tl.int64) * K + lane, selected)
    tl.store(degrees + target, tl.sum(((lane < cap) & (selected >= 0)).to(tl.int32), 0))


@triton.jit
def _pack_csr(selected, owners, shifts, row_ptr, edge_src, offset, n, cap, M: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    t = pid * M + tl.arange(0, M)
    t_valid = t < n
    lane = tl.arange(0, K)
    idx = tl.load(selected + t[:, None].to(tl.int64) * K + lane[None, :], t_valid[:, None], -1)
    valid = t_valid[:, None] & (lane[None, :] < cap) & (idx >= 0)
    start = tl.load(row_ptr + t, t_valid, 0)
    j = start[:, None] + lane[None, :].to(tl.int64)
    idx64 = tl.where(valid, idx.to(tl.int64), 0)
    src = tl.load(owners + idx64, valid, 0)
    tl.store(edge_src + j, src.to(tl.int64), valid)
    for a in tl.static_range(3):
        v = tl.load(shifts + 3 * idx64 + a, valid, 0)
        tl.store(offset + 3 * j + a, v.to(tl.int64), valid)


def _ranked_images(selected, owners, shifts, cap):
    """Decode fixed-width ghost IDs directly, before any COO compaction."""
    slots = selected[:, :cap]
    valid = slots >= 0
    chosen = slots.clamp_min(0).long()
    return owners[chosen], shifts[chosen], valid.sum(1, dtype=torch.int32)


@triton.jit
def _chunk_distances(pos, cell_g, atoms, t_start, s_loc, sx, sy, sz, out_d2, m, B: tl.constexpr):
    t_rel = tl.program_id(0)
    j = tl.program_id(1) * B + tl.arange(0, B)
    valid = j < m
    t_atom = tl.load(atoms + t_start + t_rel)
    tx = tl.load(pos + t_atom * 3)
    ty = tl.load(pos + t_atom * 3 + 1)
    tz = tl.load(pos + t_atom * 3 + 2)
    sl = tl.load(s_loc + j, valid, 0)
    s_atom = tl.load(atoms + sl, valid, 0)
    ix = tl.load(sx + j, valid, 0)
    iy = tl.load(sy + j, valid, 0)
    iz = tl.load(sz + j, valid, 0)
    fx = ix.to(cell_g.dtype.element_ty)
    fy = iy.to(cell_g.dtype.element_ty)
    fz = iz.to(cell_g.dtype.element_ty)
    # Match _images and _visit/_nearest FMA order bit-for-bit.
    cx = tl.fma(fz, tl.load(cell_g + 6), tl.fma(fy, tl.load(cell_g + 3), fx * tl.load(cell_g)))
    cy = tl.fma(fz, tl.load(cell_g + 7), tl.fma(fy, tl.load(cell_g + 4), fx * tl.load(cell_g + 1)))
    cz = tl.fma(fz, tl.load(cell_g + 8), tl.fma(fy, tl.load(cell_g + 5), fx * tl.load(cell_g + 2)))
    dx = tx - tl.load(pos + s_atom * 3, valid, 0) + cx
    dy = ty - tl.load(pos + s_atom * 3 + 1, valid, 0) + cy
    dz = tz - tl.load(pos + s_atom * 3 + 2, valid, 0) + cz
    d2 = tl.fma(dz, dz, tl.fma(dx, dx, dy * dy))
    is_self = (s_atom == t_atom) & (ix == 0) & (iy == 0) & (iz == 0)
    tl.store(out_d2 + t_rel * m + j, tl.where(is_self, float("inf"), d2), valid)


def _collect_radius_chunked_per_target(
    pos: torch.Tensor,
    cell: torch.Tensor,
    batch: torch.Tensor,
    cutoff: float,
    cap: int,
    geometry: PeriodicGeometry,
    low: torch.Tensor,
    shape: torch.Tensor,
) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None]]:
    """Collect exact per-target nearest neighbors and offsets via chunked GPU distances."""
    device = pos.device
    n = len(pos)
    r2 = pos.new_tensor(cutoff_squared_scalar(cutoff, pos.dtype))
    inv_order = torch.empty_like(geometry.order)
    inv_order[geometry.order] = torch.arange(n, device=device, dtype=torch.long)

    per_target_src: list[torch.Tensor | None] = [None] * n
    per_target_off: list[torch.Tensor | None] = [None] * n

    for g in range(len(cell)):
        atoms = (batch == g).nonzero(as_tuple=True)[0]
        ng = len(atoms)
        if ng == 0:
            continue
        c_g = cell[g].contiguous()
        order_g = inv_order[atoms]
        low_g = low[order_g].long()
        shape_g = shape[order_g].long()
        src_counts = shape_g.prod(dim=1)
        src_ends = src_counts.cumsum(0)
        total_g = int(src_ends[-1])
        if total_g == 0:
            continue
        src_starts = src_ends - src_counts

        best_d2: list[torch.Tensor | None] = [None] * ng
        best_gid: list[torch.Tensor | None] = [None] * ng
        g_chunk = max(1024, min(65536, 2_000_000 // max(1, ng)))

        for g0 in range(0, total_g, g_chunk):
            g1 = min(total_g, g0 + g_chunk)
            idx = torch.arange(g0, g1, device=device, dtype=torch.long)
            m = len(idx)
            s_loc = torch.searchsorted(src_ends, idx, right=True)
            lane = idx - src_starts[s_loc]
            ny = shape_g[s_loc, 1]
            nz = shape_g[s_loc, 2]
            sx = (low_g[s_loc, 0] + lane // (ny * nz)).contiguous()
            sy = (low_g[s_loc, 1] + (lane // nz) % ny).contiguous()
            sz = (low_g[s_loc, 2] + lane % nz).contiguous()
            t_chunk = max(1, min(ng, 2_000_000 // max(1, m)))
            for t0 in range(0, ng, t_chunk):
                t1 = min(ng, t0 + t_chunk)
                nt = t1 - t0
                d2 = torch.empty((nt, m), device=device, dtype=pos.dtype)
                with torch.cuda.device(device):
                    _chunk_distances[(nt, triton.cdiv(m, 256))](pos, c_g, atoms, t0, s_loc, sx, sy, sz, d2, m, 256)
                valid = d2 < r2
                if not bool(valid.any()):
                    continue
                for rel_t in valid.any(dim=1).nonzero(as_tuple=True)[0].tolist():
                    ti = t0 + rel_t
                    cols = valid[rel_t].nonzero(as_tuple=True)[0]
                    cand_d2 = d2[rel_t, cols]
                    cand_gid = idx[cols]
                    if best_d2[ti] is not None:
                        cand_d2 = torch.cat((best_d2[ti], cand_d2))
                        cand_gid = torch.cat((best_gid[ti], cand_gid))
                    if len(cand_d2) > cap:
                        p1 = cand_gid.argsort(stable=True)
                        cand_d2, cand_gid = cand_d2[p1], cand_gid[p1]
                        p2 = cand_d2.argsort(stable=True)[:cap]
                        cand_d2, cand_gid = cand_d2[p2], cand_gid[p2]
                    best_d2[ti] = cand_d2
                    best_gid[ti] = cand_gid

        atoms_cpu = atoms.cpu().tolist()
        for ti in range(ng):
            gids = best_gid[ti]
            if gids is None or len(gids) == 0:
                continue
            d2_t = best_d2[ti]
            p1 = gids.argsort(stable=True)
            d2_t, gids = d2_t[p1], gids[p1]
            p2 = d2_t.argsort(stable=True)
            gids = gids[p2]
            s_loc = torch.searchsorted(src_ends, gids, right=True)
            lane = gids - src_starts[s_loc]
            ny = shape_g[s_loc, 1]
            nz = shape_g[s_loc, 2]
            sx = low_g[s_loc, 0] + lane // (ny * nz)
            sy = low_g[s_loc, 1] + (lane // nz) % ny
            sz = low_g[s_loc, 2] + lane % nz
            dst_id = atoms_cpu[ti]
            per_target_src[dst_id] = atoms[s_loc]
            per_target_off[dst_id] = torch.stack((sx, sy, sz), dim=1)

    return per_target_src, per_target_off


def _search_radius_chunked(
    pos: torch.Tensor,
    cell: torch.Tensor,
    batch: torch.Tensor,
    cutoff: float,
    cap: int,
    geometry: PeriodicGeometry,
    low: torch.Tensor,
    shape: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact chunked GPU radius fallback for large caps or heavily padded shift boxes."""
    device = pos.device
    n = len(pos)
    per_target_src, per_target_off = _collect_radius_chunked_per_target(
        pos, cell, batch, cutoff, cap, geometry, low, shape
    )
    src_parts: list[torch.Tensor] = []
    dst_parts: list[torch.Tensor] = []
    off_parts: list[torch.Tensor] = []
    for dst_id in range(n):
        src_t = per_target_src[dst_id]
        if src_t is not None:
            src_parts.append(src_t)
            dst_parts.append(torch.full((len(src_t),), dst_id, device=device, dtype=torch.long))
            off_parts.append(per_target_off[dst_id])
    if not src_parts:
        return batch.new_empty((2, 0)), batch.new_empty((0, 3))
    return torch.stack((torch.cat(src_parts), torch.cat(dst_parts))), torch.cat(off_parts, dim=0)


def _search_radius_chunked_csr(
    pos: torch.Tensor,
    cell: torch.Tensor,
    batch: torch.Tensor,
    cutoff: float,
    cap: int,
    geometry: PeriodicGeometry,
    low: torch.Tensor,
    shape: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact chunked GPU radius fallback returning direct target-major CSR."""
    device = pos.device
    n = len(pos)
    per_target_src, per_target_off = _collect_radius_chunked_per_target(
        pos, cell, batch, cutoff, cap, geometry, low, shape
    )
    counts = [0] * n
    src_parts: list[torch.Tensor] = []
    off_parts: list[torch.Tensor] = []
    for dst_id in range(n):
        src_t = per_target_src[dst_id]
        if src_t is not None:
            counts[dst_id] = len(src_t)
            src_parts.append(src_t)
            off_parts.append(per_target_off[dst_id])
    row_ptr = torch.zeros(n + 1, device=device, dtype=torch.long)
    if not src_parts:
        return row_ptr, batch.new_empty(0), batch.new_empty((0, 3))
    row_ptr[1:] = torch.tensor(counts, device=device, dtype=torch.long).cumsum(0)
    return row_ptr, torch.cat(src_parts), torch.cat(off_parts, dim=0)


def search_whole_csr(pos, cell, mask, batch, cutoff, cap, geometry: PeriodicGeometry):
    """Whole-graph Triton periodic search returning direct target-major CSR."""
    image_bounds = prepare_image_bounds(geometry, mask, allow_chunked=True)
    low, shape, starts, ends, total, atom_max, graph_max = image_bounds
    K = triton.next_power_of_2(cap)
    B = triton.next_power_of_2(max(graph_max, K))
    if total >= 2**31 // 3 or atom_max > 1048576 or len(pos) * K >= 2**31:
        return _search_radius_chunked_csr(pos, cell, batch, cutoff, cap, geometry, low, shape)
    if B > 65536:
        max_stream_b = 4096 if pos.dtype == torch.float32 else 1024
        if max(256, 2 * K) <= max_stream_b:
            from ._periodic_bounded import search_bounded_csr

            return search_bounded_csr(pos, cell, mask, batch, cutoff, cap, geometry, image_bounds=image_bounds)
        return _search_radius_chunked_csr(pos, cell, batch, cutoff, cap, geometry, low, shape)
    owners = low.new_empty(total)
    shifts = low.new_empty(total, 3)
    translation = pos.new_empty(total, 3)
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
            translation,
            min(1024, triton.next_power_of_2(atom_max)),
        )
        _nearest_csr[(len(pos),)](
            pos,
            batch,
            ends,
            owners,
            shifts,
            translation,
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


def search_whole(pos, cell, mask, batch, cutoff, cap, geometry: PeriodicGeometry, *, ranking=None):
    image_bounds = prepare_image_bounds(geometry, mask, allow_chunked=(ranking is None))
    low, shape, starts, ends, total, atom_max, graph_max = image_bounds
    K = triton.next_power_of_2(cap)
    B = triton.next_power_of_2(max(graph_max, K))
    # FP64 sorting unrolls the full comparison network. Large kNN probes
    # can retry with a tighter bound or use the exact tiled search instead.
    if ranking is not None and pos.dtype == torch.float64 and B > 4096:
        raise ValueError("Periodic kNN probe exceeds the FP64 sorting tile budget")
    if ranking is None and (total >= 2**31 // 3 or atom_max > 1048576 or len(pos) * K >= 2**31):
        return _search_radius_chunked(pos, cell, batch, cutoff, cap, geometry, low, shape)
    if len(pos) * K >= 2**31:
        raise ValueError("Expanded batch exceeds Triton indexing/tile limit")
    if B > 65536:
        if ranking is None:
            max_stream_b = 4096 if pos.dtype == torch.float32 else 1024
            if max(256, 2 * K) <= max_stream_b:
                from ._periodic_bounded import search_bounded

                return search_bounded(
                    pos, cell, mask, batch, cutoff, cap, geometry, ranking=ranking, image_bounds=image_bounds
                )
            return _search_radius_chunked(pos, cell, batch, cutoff, cap, geometry, low, shape)
        raise ValueError("Expanded batch exceeds Triton indexing/tile limit")
    owners = low.new_empty(total)
    shifts = low.new_empty(total, 3)
    translation = pos.new_empty(total, 3)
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
            translation,
            min(1024, triton.next_power_of_2(atom_max)),
        )
        coordinates, winding = (pos, None) if ranking is None else ranking
        _nearest[(len(pos),)](
            coordinates,
            batch,
            ends,
            owners,
            shifts,
            translation,
            winding,
            cell,
            pos.new_tensor(cutoff_squared_scalar(cutoff, pos.dtype)),
            selected,
            K,
            B,
            B.bit_length() - 1,
        )
    if ranking is not None:
        return _ranked_images(selected, owners, shifts, cap)
    selected = selected[:, :cap]
    target, slot = (selected >= 0).nonzero(as_tuple=True)
    chosen = selected[target, slot].long()
    return torch.stack((owners[chosen].long(), target)), shifts[chosen].long()
