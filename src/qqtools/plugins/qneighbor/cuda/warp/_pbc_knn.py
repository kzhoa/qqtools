"""Batched Warp expanding-shell spatial-grid exact periodic kNN."""

import math
from functools import lru_cache

import torch
import warp as wp

from ..._knn_pbc import _MAX_IMAGES
from .._knn_pbc import PreparedPeriodicBatch
from ._grid_io import assign_kernel, gather_sorted_kernel


def _compute_grid_dims(
    extent: torch.Tensor,
    heights: torch.Tensor,
    active_axes: torch.Tensor,
    occupied: torch.Tensor,
) -> torch.Tensor:
    """Compute density-adaptive bin counts in FP64 log space across active axes."""
    phys_extent = extent.double() * heights.double()
    occ_f64 = occupied.clamp_min(1).double()
    axis_cap = (occupied * 8 + 64).double().pow(1.0 / 3.0).ceil().long()
    safe_phys = torch.where(active_axes, phys_extent.clamp_min(1e-300), torch.ones_like(phys_extent))
    log_phys = torch.where(active_axes, safe_phys.log(), torch.zeros_like(safe_phys))
    log_cap = axis_cap[:, None].double().log()
    target_log_cells = (occ_f64.log() - math.log(16.0))[:, None]
    # Water-fill across at most 3 axes so ultra-thin axes that clamp to 1 bin do not
    # distort the bin width of remaining axes (zero host-device syncs).
    free = active_axes.clone()
    log_dims = torch.zeros_like(log_phys)
    for _ in range(3):
        dim_count = free.sum(dim=1, keepdim=True)
        has_free = dim_count > 0
        free_sum = torch.where(free, log_phys, torch.zeros_like(log_phys)).sum(dim=1, keepdim=True)
        log_bw = (free_sum - target_log_cells) / dim_count.clamp_min(1).double()
        raw = torch.where(free, log_phys - log_bw, torch.zeros_like(log_phys))
        log_dims = torch.where(has_free & free, torch.minimum(raw.clamp_min(0.0), log_cap), torch.zeros_like(log_phys))
        free = free & (raw > 0.0)
    dims = torch.where(active_axes, log_dims.exp().floor().clamp_min(1.0), torch.ones_like(log_dims)).long()
    return torch.minimum(dims, axis_cap[:, None])


@lru_cache(maxsize=8)
def _pbc_knn_query_kernel(dtype, full_pbc: bool, has_winding: bool):
    scalar = wp.float64 if dtype == torch.float64 else wp.float32
    vec = wp.types.vector(length=3, dtype=scalar)
    mat = wp.types.matrix(shape=(3, 3), dtype=scalar)
    half_extent_scale = 1.0 + 16.0 * (0.5 * torch.finfo(dtype).eps)

    @wp.func
    def worse(d1: scalar, a1: int, s1: wp.vec3i, d2: scalar, a2: int, s2: wp.vec3i):
        return d1 > d2 or (
            d1 == d2
            and (
                a1 > a2
                or (
                    a1 == a2
                    and (s1[0] > s2[0] or (s1[0] == s2[0] and (s1[1] > s2[1] or (s1[1] == s2[1] and s1[2] > s2[2]))))
                )
            )
        )

    @wp.func
    def visit_bin(
        tid: int,
        target: int,
        p_target: vec,
        f: vec,
        c: mat,
        pbc: wp.vec3i,
        shape: wp.vec3i,
        org: vec,
        step: vec,
        height: vec,
        half_extent: vec,
        p_abs: vec,
        p_rel: vec,
        c_abs: vec,
        c_rel: vec,
        g_offset: int,
        ijk: wp.vec3i,
        s_pos: wp.array(dtype=vec),
        winding: wp.array(dtype=wp.vec3l),
        order: wp.array(dtype=wp.int32),
        starts: wp.array(dtype=wp.int32),
        ends: wp.array(dtype=wp.int32),
        k: int,
        count: int,
        limit2: scalar,
        rad: scalar,
        indices: wp.array2d(dtype=wp.int32),
        shifts_arr: wp.array2d(dtype=wp.vec3i),
        distances: wp.array2d(dtype=scalar),
    ):
        valid = bool(True)
        image = wp.vec3i(0)
        wrapped = ijk
        for axis in range(3):
            if pbc[axis] == 0 and (ijk[axis] < 0 or ijk[axis] >= shape[axis]):
                valid = False
            if pbc[axis] != 0:
                image[axis] = int(wp.floor(scalar(ijk[axis]) / scalar(shape[axis])))
                wrapped[axis] = ijk[axis] - image[axis] * shape[axis]
                if wrapped[axis] < 0:
                    wrapped[axis] += shape[axis]
                    image[axis] -= 1
                elif wrapped[axis] >= shape[axis]:
                    wrapped[axis] -= shape[axis]
                    image[axis] += 1
        if not valid:
            return count, limit2, rad
        if count == k:
            for axis in range(3):
                lo = org[axis] + scalar(ijk[axis]) * step[axis]
                hi = lo + step[axis]
                gap = wp.max(scalar(0.0), wp.max(lo - f[axis], f[axis] - hi))
                axis_err = p_abs[axis] + p_rel[axis] * rad
                relaxed = wp.max(scalar(0.0), gap * height[axis] - axis_err)
                if relaxed * relaxed > limit2:
                    return count, limit2, rad
            # Compute box center in Cartesian space for tight L2 pruning.
            bin_center = org + wp.cw_mul(vec(scalar(ijk[0]), scalar(ijk[1]), scalar(ijk[2])) + vec(scalar(0.5)), step)
            box_delta = (bin_center - f) * c
            box_gap = vec(scalar(0.0))
            for axis in range(3):
                c_err = c_abs[axis] + c_rel[axis] * rad
                box_gap[axis] = wp.max(scalar(0.0), wp.abs(box_delta[axis]) - half_extent[axis] - c_err)
            if wp.dot(box_gap, box_gap) > limit2:
                return count, limit2, rad

        key = g_offset + (wrapped[0] * shape[1] + wrapped[1]) * shape[2] + wrapped[2]
        b_start = starts[key]
        b_end = ends[key]
        if b_start >= b_end:
            return count, limit2, rad

        rel_shift = wp.vec3i(-image[0], -image[1], -image[2])
        is_zero_img = image[0] == 0 and image[1] == 0 and image[2] == 0
        if wp.static(has_winding):
            base_shift = wp.vec3l(rel_shift) - winding[target]
        else:
            translation = vec(rel_shift) * c
        for cursor in range(b_start, b_end):
            source = order[cursor]
            if source == target and is_zero_img:
                continue
            # Subtract the original positions before adding the full translation.
            # Subtracting opposite sides of a wrapped cell loses close neighbors.
            if wp.static(has_winding):
                translation = vec(base_shift + winding[source]) * c
            delta = p_target - s_pos[cursor] + translation
            d2 = wp.dot(delta, delta)
            if count == k and d2 > limit2:
                continue
            if count < k:
                at = count
                count += 1
                while at > 0:
                    parent = (at - 1) >> 1
                    p_d = distances[parent, tid]
                    p_i = indices[parent, tid]
                    p_s = shifts_arr[parent, tid]
                    if not worse(d2, source, rel_shift, p_d, p_i, p_s):
                        break
                    distances[at, tid] = p_d
                    indices[at, tid] = p_i
                    shifts_arr[at, tid] = p_s
                    at = parent
                distances[at, tid] = d2
                indices[at, tid] = source
                shifts_arr[at, tid] = rel_shift
                if count == k:
                    limit2 = distances[0, tid]
                    rad = wp.sqrt(limit2)
            else:
                r_d = distances[0, tid]
                r_i = indices[0, tid]
                r_s = shifts_arr[0, tid]
                if worse(r_d, r_i, r_s, d2, source, rel_shift):
                    at = int(0)
                    while 2 * at + 1 < k:
                        child = 2 * at + 1
                        right = child + 1
                        c_d = distances[child, tid]
                        c_i = indices[child, tid]
                        c_s = shifts_arr[child, tid]
                        if right < k:
                            rt_d = distances[right, tid]
                            rt_i = indices[right, tid]
                            rt_s = shifts_arr[right, tid]
                            if worse(rt_d, rt_i, rt_s, c_d, c_i, c_s):
                                child = right
                                c_d = rt_d
                                c_i = rt_i
                                c_s = rt_s
                        if not worse(c_d, c_i, c_s, d2, source, rel_shift):
                            break
                        distances[at, tid] = c_d
                        indices[at, tid] = c_i
                        shifts_arr[at, tid] = c_s
                        at = child
                    distances[at, tid] = d2
                    indices[at, tid] = source
                    shifts_arr[at, tid] = rel_shift
                    limit2 = distances[0, tid]
                    rad = wp.sqrt(limit2)
        return count, limit2, rad

    @wp.func
    def scan_box(
        tid: int,
        target: int,
        p_target: vec,
        f: vec,
        c: mat,
        pbc: wp.vec3i,
        shape: wp.vec3i,
        org: vec,
        step: vec,
        height: vec,
        half_extent: vec,
        p_abs: vec,
        p_rel: vec,
        c_abs: vec,
        c_rel: vec,
        g_offset: int,
        center: wp.vec3i,
        x0: int,
        x1: int,
        y0: int,
        y1: int,
        z0: int,
        z1: int,
        s_pos: wp.array(dtype=vec),
        winding: wp.array(dtype=wp.vec3l),
        order: wp.array(dtype=wp.int32),
        starts: wp.array(dtype=wp.int32),
        ends: wp.array(dtype=wp.int32),
        k: int,
        count: int,
        limit2: scalar,
        rad: scalar,
        indices: wp.array2d(dtype=wp.int32),
        shifts_arr: wp.array2d(dtype=wp.vec3i),
        distances: wp.array2d(dtype=scalar),
    ):
        for dx in range(x0, x1 + 1):
            for dy in range(y0, y1 + 1):
                for dz in range(z0, z1 + 1):
                    count, limit2, rad = visit_bin(
                        tid,
                        target,
                        p_target,
                        f,
                        c,
                        pbc,
                        shape,
                        org,
                        step,
                        height,
                        half_extent,
                        p_abs,
                        p_rel,
                        c_abs,
                        c_rel,
                        g_offset,
                        center + wp.vec3i(dx, dy, dz),
                        s_pos,
                        winding,
                        order,
                        starts,
                        ends,
                        k,
                        count,
                        limit2,
                        rad,
                        indices,
                        shifts_arr,
                        distances,
                    )
        return count, limit2, rad

    @wp.kernel(enable_backward=False)
    def query(
        s_pos: wp.array(dtype=vec),
        winding: wp.array(dtype=wp.vec3l),
        s_frac: wp.array(dtype=vec),
        s_batch: wp.array(dtype=wp.int32),
        s_bin: wp.array(dtype=wp.vec3i),
        order: wp.array(dtype=wp.int32),
        cell: wp.array(dtype=mat),
        periodic: wp.array(dtype=wp.vec3i),
        origin: wp.array(dtype=vec),
        width: wp.array(dtype=vec),
        heights: wp.array(dtype=vec),
        plane_abs: wp.array(dtype=vec),
        plane_rel: wp.array(dtype=vec),
        box_abs: wp.array(dtype=vec),
        cart_rel: wp.array(dtype=vec),
        dims: wp.array(dtype=wp.vec3i),
        grid_offset: wp.array(dtype=wp.int32),
        max_rings: wp.array(dtype=wp.int32),
        starts: wp.array(dtype=wp.int32),
        ends: wp.array(dtype=wp.int32),
        k: int,
        indices: wp.array2d(dtype=wp.int32),
        shifts_arr: wp.array2d(dtype=wp.vec3i),
        distances: wp.array2d(dtype=scalar),
        out_idx: wp.array2d(dtype=wp.int32),
        out_shifts: wp.array2d(dtype=wp.vec3i),
        overflow: wp.array(dtype=wp.int32),
    ):
        tid = wp.tid()
        target = order[tid]
        graph = s_batch[tid]
        p_target = s_pos[tid]
        f = s_frac[tid]
        c = cell[graph]
        shape = dims[graph]
        center = s_bin[tid]
        step = width[graph]
        org = origin[graph]
        height = heights[graph]
        p_abs = plane_abs[graph]
        p_rel = plane_rel[graph]
        c_abs = box_abs[graph]
        c_rel = cart_rel[graph]
        g_offset = grid_offset[graph]
        ring_limit = max_rings[graph]
        pbc = wp.vec3i(1) if wp.static(full_pbc) else periodic[graph]

        count = int(0)
        ring = int(0)
        limit2 = scalar(wp.inf)
        rad = scalar(wp.inf)
        is_converged = bool(False)

        half_extent = vec(scalar(0.0))
        for axis in range(3):
            for comp in range(3):
                half_extent[comp] += wp.abs(step[axis] * c[axis, comp]) * scalar(0.5)
        # Pad half_extent by a few ulps to cover its own FP summation rounding.
        half_extent = half_extent * scalar(wp.static(half_extent_scale))

        # Clamp the number of bins, never the physical spacing of a small cell.
        step_h0 = step[0] * height[0]
        step_h1 = step[1] * height[1]
        step_h2 = step[2] * height[2]
        max_dx = int(0x3FFFFFFF)
        max_dy = int(0x3FFFFFFF)
        max_dz = int(0x3FFFFFFF)

        while ring < ring_limit:
            if ring == 0:
                count, limit2, rad = visit_bin(
                    tid,
                    target,
                    p_target,
                    f,
                    c,
                    pbc,
                    shape,
                    org,
                    step,
                    height,
                    half_extent,
                    p_abs,
                    p_rel,
                    c_abs,
                    c_rel,
                    g_offset,
                    center,
                    s_pos,
                    winding,
                    order,
                    starts,
                    ends,
                    k,
                    count,
                    limit2,
                    rad,
                    indices,
                    shifts_arr,
                    distances,
                )
            else:
                # Track non-negative per-side reach bounds and negate only when forming
                # loop limits; this stays compact and avoids nvcc miscompiling nested
                # `max(max(-ring, -max_d), -ring + 1)`.
                x_neg = wp.min(ring, max_dx)
                x_pos = x_neg
                y_neg = wp.min(ring, max_dy)
                y_pos = y_neg
                z_neg = wp.min(ring, max_dz)
                z_pos = z_neg
                if not wp.static(full_pbc):
                    if pbc[0] == 0:
                        x_neg = wp.min(x_neg, center[0])
                        x_pos = wp.min(x_pos, shape[0] - 1 - center[0])
                    if pbc[1] == 0:
                        y_neg = wp.min(y_neg, center[1])
                        y_pos = wp.min(y_pos, shape[1] - 1 - center[1])
                    if pbc[2] == 0:
                        z_neg = wp.min(z_neg, center[2])
                        z_pos = wp.min(z_pos, shape[2] - 1 - center[2])
                inner = ring - 1
                x_in_lo = -wp.min(x_neg, inner)
                x_in_hi = wp.min(x_pos, inner)
                y_in_lo = -wp.min(y_neg, inner)
                y_in_hi = wp.min(y_pos, inner)
                # Visit only the active faces of shell `ring` so 1D/2D partial PBC
                # stays O(1)/O(ring) per shell instead of scanning empty interior axes.
                if x_neg == ring:
                    count, limit2, rad = scan_box(
                        tid,
                        target,
                        p_target,
                        f,
                        c,
                        pbc,
                        shape,
                        org,
                        step,
                        height,
                        half_extent,
                        p_abs,
                        p_rel,
                        c_abs,
                        c_rel,
                        g_offset,
                        center,
                        -ring,
                        -ring,
                        -y_neg,
                        y_pos,
                        -z_neg,
                        z_pos,
                        s_pos,
                        winding,
                        order,
                        starts,
                        ends,
                        k,
                        count,
                        limit2,
                        rad,
                        indices,
                        shifts_arr,
                        distances,
                    )
                if x_pos == ring:
                    count, limit2, rad = scan_box(
                        tid,
                        target,
                        p_target,
                        f,
                        c,
                        pbc,
                        shape,
                        org,
                        step,
                        height,
                        half_extent,
                        p_abs,
                        p_rel,
                        c_abs,
                        c_rel,
                        g_offset,
                        center,
                        ring,
                        ring,
                        -y_neg,
                        y_pos,
                        -z_neg,
                        z_pos,
                        s_pos,
                        winding,
                        order,
                        starts,
                        ends,
                        k,
                        count,
                        limit2,
                        rad,
                        indices,
                        shifts_arr,
                        distances,
                    )
                if y_neg == ring:
                    count, limit2, rad = scan_box(
                        tid,
                        target,
                        p_target,
                        f,
                        c,
                        pbc,
                        shape,
                        org,
                        step,
                        height,
                        half_extent,
                        p_abs,
                        p_rel,
                        c_abs,
                        c_rel,
                        g_offset,
                        center,
                        x_in_lo,
                        x_in_hi,
                        -ring,
                        -ring,
                        -z_neg,
                        z_pos,
                        s_pos,
                        winding,
                        order,
                        starts,
                        ends,
                        k,
                        count,
                        limit2,
                        rad,
                        indices,
                        shifts_arr,
                        distances,
                    )
                if y_pos == ring:
                    count, limit2, rad = scan_box(
                        tid,
                        target,
                        p_target,
                        f,
                        c,
                        pbc,
                        shape,
                        org,
                        step,
                        height,
                        half_extent,
                        p_abs,
                        p_rel,
                        c_abs,
                        c_rel,
                        g_offset,
                        center,
                        x_in_lo,
                        x_in_hi,
                        ring,
                        ring,
                        -z_neg,
                        z_pos,
                        s_pos,
                        winding,
                        order,
                        starts,
                        ends,
                        k,
                        count,
                        limit2,
                        rad,
                        indices,
                        shifts_arr,
                        distances,
                    )
                if z_neg == ring:
                    count, limit2, rad = scan_box(
                        tid,
                        target,
                        p_target,
                        f,
                        c,
                        pbc,
                        shape,
                        org,
                        step,
                        height,
                        half_extent,
                        p_abs,
                        p_rel,
                        c_abs,
                        c_rel,
                        g_offset,
                        center,
                        x_in_lo,
                        x_in_hi,
                        y_in_lo,
                        y_in_hi,
                        -ring,
                        -ring,
                        s_pos,
                        winding,
                        order,
                        starts,
                        ends,
                        k,
                        count,
                        limit2,
                        rad,
                        indices,
                        shifts_arr,
                        distances,
                    )
                if z_pos == ring:
                    count, limit2, rad = scan_box(
                        tid,
                        target,
                        p_target,
                        f,
                        c,
                        pbc,
                        shape,
                        org,
                        step,
                        height,
                        half_extent,
                        p_abs,
                        p_rel,
                        c_abs,
                        c_rel,
                        g_offset,
                        center,
                        x_in_lo,
                        x_in_hi,
                        y_in_lo,
                        y_in_hi,
                        ring,
                        ring,
                        s_pos,
                        winding,
                        order,
                        starts,
                        ends,
                        k,
                        count,
                        limit2,
                        rad,
                        indices,
                        shifts_arr,
                        distances,
                    )

            if count == k:
                if not wp.isfinite(limit2):
                    break
                e0 = p_abs[0] + p_rel[0] * rad
                e1 = p_abs[1] + p_rel[1] * rad
                e2 = p_abs[2] + p_rel[2] * rad
                if step_h0 > scalar(0.0):
                    max_dx = int(wp.min(scalar(ring_limit), wp.ceil((rad + e0) / step_h0))) + 1
                else:
                    max_dx = int(0)
                if step_h1 > scalar(0.0):
                    max_dy = int(wp.min(scalar(ring_limit), wp.ceil((rad + e1) / step_h1))) + 1
                else:
                    max_dy = int(0)
                if step_h2 > scalar(0.0):
                    max_dz = int(wp.min(scalar(ring_limit), wp.ceil((rad + e2) / step_h2))) + 1
                else:
                    max_dz = int(0)
                remaining = scalar(wp.inf)
                for axis in range(3):
                    lower_bin = center[axis] - ring
                    upper_bin = center[axis] + ring + 1
                    axis_err = p_abs[axis] + p_rel[axis] * rad
                    if pbc[axis] != 0 or lower_bin > 0:
                        gap = (f[axis] - (org[axis] + scalar(lower_bin) * step[axis])) * height[axis]
                        remaining = wp.min(remaining, gap - axis_err)
                    if pbc[axis] != 0 or upper_bin < shape[axis]:
                        gap = (org[axis] + scalar(upper_bin) * step[axis] - f[axis]) * height[axis]
                        remaining = wp.min(remaining, gap - axis_err)
                relaxed_remaining = wp.max(scalar(0.0), remaining)
                if relaxed_remaining * relaxed_remaining > limit2:
                    is_converged = True
                    break
            ring += 1

        if not is_converged or count < k or not wp.isfinite(limit2):
            wp.atomic_max(overflow, 0, 1)

        # In-place heapsort and direct scatter to output rows.
        for i in range(count):
            last = count - 1 - i
            d_top = distances[0, tid]
            if not wp.isfinite(d_top):
                wp.atomic_max(overflow, 0, 1)
            out_idx[target, last] = indices[0, tid]
            out_shifts[target, last] = shifts_arr[0, tid]
            if last > 0:
                d_last = distances[last, tid]
                i_last = indices[last, tid]
                s_last = shifts_arr[last, tid]
                at = int(0)
                while 2 * at + 1 < last:
                    child = 2 * at + 1
                    right = child + 1
                    c_d = distances[child, tid]
                    c_i = indices[child, tid]
                    c_s = shifts_arr[child, tid]
                    if right < last:
                        rt_d = distances[right, tid]
                        rt_i = indices[right, tid]
                        rt_s = shifts_arr[right, tid]
                        if worse(rt_d, rt_i, rt_s, c_d, c_i, c_s):
                            child = right
                            c_d = rt_d
                            c_i = rt_i
                            c_s = rt_s
                    if not worse(c_d, c_i, c_s, d_last, i_last, s_last):
                        break
                    distances[at, tid] = c_d
                    indices[at, tid] = c_i
                    shifts_arr[at, tid] = c_s
                    at = child
                distances[at, tid] = d_last
                indices[at, tid] = i_last
                shifts_arr[at, tid] = s_last

    return query


def warp_search_periodic(prep: PreparedPeriodicBatch, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    wp.init()
    n = len(prep.wrapped)
    graphs = len(prep.cells)
    device = prep.wrapped.device
    dtype = prep.wrapped.dtype
    scalar = wp.float64 if dtype == torch.float64 else wp.float32
    vec = wp.types.vector(length=3, dtype=scalar)
    mat = wp.types.matrix(shape=(3, 3), dtype=scalar)

    def desc(tensor, warp_dtype=None):
        return wp.from_torch(tensor, dtype=warp_dtype, requires_grad=False, return_ctype=True)

    stream = wp.stream_from_torch(torch.cuda.current_stream(device))
    batch32 = prep.batch.int().contiguous()
    mask_i32 = None if prep.full_pbc else prep.masks.int().contiguous()

    if prep.full_pbc:
        origin = torch.zeros((graphs, 3), device=device, dtype=dtype)
        extent = torch.ones((graphs, 3), device=device, dtype=dtype)
        active_axes = torch.ones((graphs, 3), device=device, dtype=torch.bool)
    else:
        if graphs == 1:
            lo = prep.frac.amin(dim=0, keepdim=True)
            hi = prep.frac.amax(dim=0, keepdim=True)
        else:
            eb = prep.batch[:, None].expand(-1, 3)
            lo = torch.full((graphs, 3), float("inf"), device=device, dtype=dtype)
            hi = -lo
            lo.scatter_reduce_(0, eb, prep.frac, reduce="amin", include_self=True)
            hi.scatter_reduce_(0, eb, prep.frac, reduce="amax", include_self=True)
            occ_mask = (prep.occupied > 0)[:, None]
            lo = torch.where(occ_mask, lo, 0.0)
            hi = torch.where(occ_mask, hi, 0.0)
        span = (hi - lo).clamp_min(0.0)
        u_grid = 0.5 * torch.finfo(dtype).eps
        pad = torch.where(
            span > 0.0,
            torch.maximum(span * 1e-6, (lo.abs() + hi.abs()) * (16.0 * u_grid)),
            torch.zeros_like(span),
        )
        origin = torch.where(prep.masks, torch.zeros_like(lo), lo - pad)
        extent = torch.where(prep.masks, torch.ones_like(lo), span + 2.0 * pad)
        active_axes = prep.masks | (span > 0.0)

    # Compute density-adaptive bin counts in log space across active axes so thin
    # positive spans never underflow product volume and zero-span axes stay at dims == 1.
    dims = _compute_grid_dims(extent, prep.heights, active_axes, prep.occupied)
    assign_width = torch.where(active_axes, extent / dims, torch.ones_like(extent)).contiguous()
    query_width = torch.where(active_axes, extent / dims, torch.zeros_like(extent)).contiguous()

    grid_sizes = dims.prod(dim=1)
    offsets = grid_sizes.cumsum(0) - grid_sizes
    total_cells = int(grid_sizes.sum())
    if total_cells > torch.iinfo(torch.int32).max:
        raise ValueError("Periodic grid exceeds the supported int32 bin index range")

    dims32 = dims.int().contiguous()
    offsets32 = offsets.int().contiguous()
    # Invert the kernel convergence inequality `(ring * step * h) - (p_abs + p_rel * rad) > rad`
    # using the validated image-box ceiling `_MAX_IMAGES // 2` and the exact same error bounds.
    rel_mult = (1.0 + prep.bounds.plane_rel) * (1.0 + prep.bounds.cart_rel.amax(dim=1, keepdim=True)) * (1.0 + 1e-5)
    abs_phys = (1.0 + prep.bounds.plane_rel) * prep.bounds.wrap_abs.norm(dim=1, keepdim=True) + prep.bounds.plane_abs
    abs_imgs = (abs_phys * (1.0 + 1e-5)) / prep.heights.double().clamp_min(1e-300)
    img_budget = torch.ceil((_MAX_IMAGES // 2) * rel_mult + abs_imgs).clamp_max(0x3FFFFFFF).long() + 4
    max_rings32 = (
        torch.where(prep.masks, (dims * img_budget).clamp_max(0x3FFFFFFF - 2) + 2, dims + 1)
        .amax(dim=1)
        .clamp_max(0x3FFFFFFF)
        .int()
        .contiguous()
    )
    origin = origin.contiguous()
    atom_bin = torch.empty((n, 3), device=device, dtype=torch.int32)
    keys = torch.empty(n, device=device, dtype=torch.int32)
    bin_counts = torch.zeros(total_cells, device=device, dtype=torch.int32)

    wp.launch(
        assign_kernel(dtype),
        dim=n,
        inputs=[
            desc(prep.frac, vec),
            desc(batch32),
            desc(origin, vec),
            desc(assign_width, vec),
            desc(dims32, wp.vec3i),
            desc(offsets32),
            desc(atom_bin, wp.vec3i),
            desc(keys),
            desc(bin_counts),
        ],
        stream=stream,
    )

    order = torch.argsort(keys, stable=False).int()
    ends = bin_counts.cumsum(0, dtype=torch.int32)
    starts = ends - bin_counts

    s_pos = torch.empty_like(prep.wrapped)
    s_frac = torch.empty_like(prep.frac)
    dummy_wraps = torch.empty((n, 3), device=device, dtype=torch.int32)
    s_wraps = torch.empty_like(dummy_wraps)
    s_batch = torch.empty_like(batch32)
    s_bin = torch.empty_like(atom_bin)
    inv_order = torch.empty(n, device=device, dtype=torch.int32)
    wp.launch(
        gather_sorted_kernel(dtype, True),
        dim=n,
        inputs=[
            desc(order),
            desc(prep.positions, vec),
            desc(prep.frac, vec),
            desc(dummy_wraps, wp.vec3i),
            desc(batch32),
            desc(atom_bin, wp.vec3i),
            desc(s_pos, vec),
            desc(s_frac, vec),
            desc(s_wraps, wp.vec3i),
            desc(s_batch),
            desc(s_bin, wp.vec3i),
            desc(inv_order),
        ],
        stream=stream,
    )

    indices = torch.empty((k, n), device=device, dtype=torch.int32)
    shifts_arr = torch.empty((k, n, 3), device=device, dtype=torch.int32)
    distances = torch.empty((k, n), device=device, dtype=dtype)
    out_idx = torch.empty((n, k), device=device, dtype=torch.int32)
    out_shifts = torch.empty((n, k, 3), device=device, dtype=torch.int32)
    overflow = torch.zeros(1, device=device, dtype=torch.int32)

    if dtype == torch.float32:
        plane_abs_in = (prep.bounds.plane_abs * (1.0 + 1e-6)).float().contiguous()
        plane_rel_in = (prep.bounds.plane_rel * (1.0 + 1e-6)).float().contiguous()
        box_abs_in = (prep.bounds.box_abs * (1.0 + 1e-6)).float().contiguous()
        cart_rel_in = (prep.bounds.cart_rel * (1.0 + 1e-6)).float().contiguous()
    else:
        plane_abs_in = prep.bounds.plane_abs
        plane_rel_in = prep.bounds.plane_rel
        box_abs_in = prep.bounds.box_abs
        cart_rel_in = prep.bounds.cart_rel

    wp.launch(
        _pbc_knn_query_kernel(dtype, prep.full_pbc, prep.winding is not None),
        dim=n,
        inputs=[
            desc(s_pos, vec),
            desc(prep.winding, wp.vec3l) if prep.winding is not None else None,
            desc(s_frac, vec),
            desc(s_batch),
            desc(s_bin, wp.vec3i),
            desc(order),
            desc(prep.cells, mat),
            desc(mask_i32, wp.vec3i) if mask_i32 is not None else None,
            desc(origin, vec),
            desc(query_width, vec),
            desc(prep.heights, vec),
            desc(plane_abs_in, vec),
            desc(plane_rel_in, vec),
            desc(box_abs_in, vec),
            desc(cart_rel_in, vec),
            desc(dims32, wp.vec3i),
            desc(offsets32),
            desc(max_rings32),
            desc(starts),
            desc(ends),
            k,
            desc(indices),
            desc(shifts_arr, wp.vec3i),
            desc(distances),
            desc(out_idx),
            desc(out_shifts, wp.vec3i),
            desc(overflow),
        ],
        stream=stream,
        block_dim=128,
    )

    if prep.check_overflow and int(overflow.item()):
        raise OverflowError("Periodic squared distance overflow")
    return out_idx, out_shifts
