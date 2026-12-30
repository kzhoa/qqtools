"""Exact radius-limited top-k OBC/PBC neighbors using a Warp branch-and-bound grid.

No radius graph is materialized. A spatial cell grid indexes real atoms once;
periodic images are visited implicitly. Targets are processed in spatial-bin
order with contiguous neighbor coordinates, a coalesced (k, N) max-heap,
packed int32 image codes, shell-only cube traversal, and density-adaptive bins.
"""

import math
import operator
from functools import lru_cache

import torch
from torch import Tensor

from ._dependency import require_warp

_MAX_RANKED_CAP = (1 << 30) - 1
_ADAPTIVE_MIN_CAP = 256
_ADAPTIVE_MIN_HEAP_BYTES = 16 * 1024 * 1024


@lru_cache(maxsize=256)
def _query_kernel(
    dtype,
    periodic_images: bool,
    full_pbc: bool = False,
    sort_output: bool = False,
    packed_img: bool = True,
    use_hash: bool = False,
    count_only: bool = False,
):
    wp = require_warp()
    from ._grid_io import hash_cell

    scalar = wp.float64 if dtype == torch.float64 else wp.float32
    vec = wp.types.vector(length=3, dtype=scalar)
    mat = wp.types.matrix(shape=(3, 3), dtype=scalar)

    @wp.func
    def worse(d1: scalar, a1: int, img1: int, d2: scalar, a2: int, img2: int):
        # Deterministic lexicographic ordering for exact distance ties.
        return d1 > d2 or (d1 == d2 and (a1 > a2 or (a1 == a2 and img1 > img2)))

    @wp.func
    def worse_vec3(d1: scalar, a1: int, s1: wp.vec3i, d2: scalar, a2: int, s2: wp.vec3i):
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
        graph: int,
        p_target: vec,
        f: vec,
        w_target: wp.vec3i,
        c: mat,
        pbc: wp.vec3i,
        shape: wp.vec3i,
        org: vec,
        step: vec,
        height: vec,
        half_extent: vec,
        margin: scalar,
        g_offset: int,
        table_mask: int,
        ijk: wp.vec3i,
        s_pos: wp.array(dtype=vec),
        s_wraps: wp.array(dtype=wp.vec3i),
        s_batch: wp.array(dtype=wp.int32),
        s_bin: wp.array(dtype=wp.vec3i),
        order: wp.array(dtype=wp.int32),
        starts: wp.array(dtype=wp.int32),
        ends: wp.array(dtype=wp.int32),
        cutoff2: scalar,
        k: int,
        count: int,
        limit2: scalar,
        indices: wp.array2d(dtype=wp.int32),
        img_codes: wp.array2d(dtype=wp.int32),
        shifts_arr: wp.array2d(dtype=wp.vec3i),
        distances: wp.array2d(dtype=scalar),
    ):
        valid = bool(True)
        image = wp.vec3i(0)
        wrapped = ijk
        bound = scalar(0)
        for axis in range(3):
            if pbc[axis] == 0 and (ijk[axis] < 0 or ijk[axis] >= shape[axis]):
                valid = False
            if wp.static(periodic_images):
                image[axis] = int(wp.floor(scalar(ijk[axis]) / scalar(shape[axis])))
                wrapped[axis] = ijk[axis] - image[axis] * shape[axis]
            lo = org[axis] + scalar(ijk[axis]) * step[axis]
            hi = lo + step[axis]
            gap = wp.max(scalar(0), wp.max(lo - f[axis], f[axis] - hi))
            bound = wp.max(bound, gap * height[axis])
        if not valid:
            return count, limit2
        relaxed_bound = wp.max(scalar(0), bound - margin)
        if relaxed_bound * relaxed_bound > limit2:
            return count, limit2
        bin_center = org + wp.cw_mul(vec(scalar(ijk[0]), scalar(ijk[1]), scalar(ijk[2])) + vec(scalar(0.5)), step)
        box_delta = bin_center - f
        if wp.static(periodic_images):
            box_delta = box_delta * c
        box_gap = vec()
        for axis in range(3):
            box_gap[axis] = wp.max(scalar(0), wp.abs(box_delta[axis]) - half_extent[axis] - margin)
        # Strict rejection preserves equal-distance tie candidates.
        if wp.dot(box_gap, box_gap) > limit2:
            return count, limit2

        if wp.static(use_hash):
            key = hash_cell(graph, wrapped[0], wrapped[1], wrapped[2], table_mask)
        else:
            key = g_offset + (wrapped[0] * shape[1] + wrapped[1]) * shape[2] + wrapped[2]
        b_start = starts[key]
        b_end = ends[key]
        img_code = int(0)
        if wp.static(not count_only and periodic_images and packed_img):
            img_code = ((512 - image[0]) << 20) | ((512 - image[1]) << 10) | (512 - image[2])
        is_zero_img = image[0] == 0 and image[1] == 0 and image[2] == 0

        for cursor in range(b_start, b_end):
            if wp.static(use_hash):
                sb = s_bin[cursor]
                if s_batch[cursor] != graph or sb[0] != wrapped[0] or sb[1] != wrapped[1] or sb[2] != wrapped[2]:
                    continue
            source = order[cursor]
            if source == target and is_zero_img:
                continue
            delta = p_target - s_pos[cursor]
            shift = wp.vec3i(0)
            if wp.static(periodic_images):
                shift = s_wraps[cursor] - w_target - image
                delta += vec(scalar(shift[0]), scalar(shift[1]), scalar(shift[2])) * c
            d2 = wp.dot(delta, delta)
            if d2 >= cutoff2:
                continue
            if wp.static(count_only):
                count += 1
                if count >= k:
                    return count, limit2
            else:
                if count == k and d2 > limit2:
                    continue
                if wp.static(packed_img):
                    if count < k:
                        at = count
                        count += 1
                        while at > 0:
                            parent = (at - 1) // 2
                            p_d = distances[parent, tid]
                            p_i = indices[parent, tid]
                            p_m = img_codes[parent, tid] if wp.static(periodic_images) else int(0)
                            if not worse(d2, source, img_code, p_d, p_i, p_m):
                                break
                            distances[at, tid] = p_d
                            indices[at, tid] = p_i
                            if wp.static(periodic_images):
                                img_codes[at, tid] = p_m
                            at = parent
                        distances[at, tid] = d2
                        indices[at, tid] = source
                        if wp.static(periodic_images):
                            img_codes[at, tid] = img_code
                    else:
                        r_d = distances[0, tid]
                        r_i = indices[0, tid]
                        r_m = img_codes[0, tid] if wp.static(periodic_images) else int(0)
                        if worse(r_d, r_i, r_m, d2, source, img_code):
                            at = int(0)
                            while 2 * at + 1 < k:
                                child = 2 * at + 1
                                right = child + 1
                                c_d = distances[child, tid]
                                c_i = indices[child, tid]
                                c_m = img_codes[child, tid] if wp.static(periodic_images) else int(0)
                                if right < k:
                                    rt_d = distances[right, tid]
                                    rt_i = indices[right, tid]
                                    rt_m = img_codes[right, tid] if wp.static(periodic_images) else int(0)
                                    if worse(rt_d, rt_i, rt_m, c_d, c_i, c_m):
                                        child = right
                                        c_d = rt_d
                                        c_i = rt_i
                                        c_m = rt_m
                                if not worse(c_d, c_i, c_m, d2, source, img_code):
                                    break
                                distances[at, tid] = c_d
                                indices[at, tid] = c_i
                                if wp.static(periodic_images):
                                    img_codes[at, tid] = c_m
                                at = child
                            distances[at, tid] = d2
                            indices[at, tid] = source
                            if wp.static(periodic_images):
                                img_codes[at, tid] = img_code
                else:
                    if count < k:
                        at = count
                        count += 1
                        while at > 0:
                            parent = (at - 1) // 2
                            p_d = distances[parent, tid]
                            p_i = indices[parent, tid]
                            p_s = shifts_arr[parent, tid]
                            if not worse_vec3(d2, source, shift, p_d, p_i, p_s):
                                break
                            distances[at, tid] = p_d
                            indices[at, tid] = p_i
                            shifts_arr[at, tid] = p_s
                            at = parent
                        distances[at, tid] = d2
                        indices[at, tid] = source
                        shifts_arr[at, tid] = shift
                    else:
                        r_d = distances[0, tid]
                        r_i = indices[0, tid]
                        r_s = shifts_arr[0, tid]
                        if worse_vec3(r_d, r_i, r_s, d2, source, shift):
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
                                    if worse_vec3(rt_d, rt_i, rt_s, c_d, c_i, c_s):
                                        child = right
                                        c_d = rt_d
                                        c_i = rt_i
                                        c_s = rt_s
                                if not worse_vec3(c_d, c_i, c_s, d2, source, shift):
                                    break
                                distances[at, tid] = c_d
                                indices[at, tid] = c_i
                                shifts_arr[at, tid] = c_s
                                at = child
                            distances[at, tid] = d2
                            indices[at, tid] = source
                            shifts_arr[at, tid] = shift
                if count == k:
                    limit2 = distances[0, tid]
        return count, limit2

    @wp.kernel(enable_backward=False)
    def query(
        s_pos: wp.array(dtype=vec),
        s_frac: wp.array(dtype=vec),
        s_wraps: wp.array(dtype=wp.vec3i),
        s_batch: wp.array(dtype=wp.int32),
        s_bin: wp.array(dtype=wp.vec3i),
        order: wp.array(dtype=wp.int32),
        cell: wp.array(dtype=mat),
        periodic: wp.array(dtype=wp.vec3i),
        origin: wp.array(dtype=vec),
        width: wp.array(dtype=vec),
        heights: wp.array(dtype=vec),
        dims: wp.array(dtype=wp.vec3i),
        grid_offset: wp.array(dtype=wp.int32),
        starts: wp.array(dtype=wp.int32),
        ends: wp.array(dtype=wp.int32),
        cutoff: scalar,
        k: int,
        table_mask: int,
        indices: wp.array2d(dtype=wp.int32),
        img_codes: wp.array2d(dtype=wp.int32),
        shifts_arr: wp.array2d(dtype=wp.vec3i),
        distances: wp.array2d(dtype=scalar),
        counts: wp.array(dtype=wp.int32),
    ):
        tid = wp.tid()
        target = order[tid]
        graph = s_batch[tid]
        p_target = s_pos[tid]
        f = s_frac[tid] if wp.static(periodic_images) else p_target
        w_target = s_wraps[tid] if wp.static(periodic_images) else wp.vec3i(0)
        c = cell[graph] if wp.static(periodic_images) else mat()
        shape = dims[graph]
        center = s_bin[tid]
        step = width[graph]
        org = origin[graph]
        height = heights[graph]
        g_offset = int(0) if wp.static(use_hash) else grid_offset[graph]
        pbc = wp.vec3i(1) if wp.static(full_pbc) else (periodic[graph] if wp.static(periodic_images) else wp.vec3i(0))
        count = int(0)
        ring = int(0)
        cutoff2 = cutoff * cutoff
        limit2 = cutoff2

        geometry_scale = cutoff
        if wp.static(periodic_images):
            for a in range(3):
                for b in range(3):
                    geometry_scale = wp.max(geometry_scale, wp.abs(c[a, b]))
        else:
            for axis in range(3):
                geometry_scale = wp.max(geometry_scale, wp.abs(f[axis]) + wp.abs(org[axis]))
        margin = scalar(0.00001) * geometry_scale

        half_extent = step * scalar(0.5)
        if wp.static(periodic_images):
            half_extent = vec()
            for axis in range(3):
                for component in range(3):
                    half_extent[component] += wp.abs(step[axis] * c[axis, component]) * scalar(0.5)

        # Clamp float search extents before int32 conversion (2147483520.0 is exact in FP32 and < 2^31 - 1).
        max_int = scalar(2147483520.0)
        dx_cap = wp.min(scalar(shape[0]), max_int) if pbc[0] == 0 else max_int
        dy_cap = wp.min(scalar(shape[1]), max_int) if pbc[1] == 0 else max_int
        dz_cap = wp.min(scalar(shape[2]), max_int) if pbc[2] == 0 else max_int
        dx_f = wp.ceil((cutoff + margin) / wp.max(step[0] * height[0], scalar(1.0e-12)))
        dy_f = wp.ceil((cutoff + margin) / wp.max(step[1] * height[1], scalar(1.0e-12)))
        dz_f = wp.ceil((cutoff + margin) / wp.max(step[2] * height[2], scalar(1.0e-12)))
        max_dx = int(wp.min(dx_f, dx_cap)) + 1
        max_dy = int(wp.min(dy_f, dy_cap)) + 1
        max_dz = int(wp.min(dz_f, dz_cap)) + 1

        while True:
            if ring == 0:
                count, limit2 = visit_bin(
                    tid,
                    target,
                    graph,
                    p_target,
                    f,
                    w_target,
                    c,
                    pbc,
                    shape,
                    org,
                    step,
                    height,
                    half_extent,
                    margin,
                    g_offset,
                    table_mask,
                    center,
                    s_pos,
                    s_wraps,
                    s_batch,
                    s_bin,
                    order,
                    starts,
                    ends,
                    cutoff2,
                    k,
                    count,
                    limit2,
                    indices,
                    img_codes,
                    shifts_arr,
                    distances,
                )
                if wp.static(count_only):
                    if count >= k:
                        counts[target] = count
                        return
            else:
                x_lo = wp.max(-ring, -max_dx)
                x_hi = wp.min(ring, max_dx)
                y_lo = wp.max(-ring, -max_dy)
                y_hi = wp.min(ring, max_dy)
                z_lo = wp.max(-ring, -max_dz)
                z_hi = wp.min(ring, max_dz)
                if pbc[0] == 0:
                    x_lo = wp.max(x_lo, -center[0])
                    x_hi = wp.min(x_hi, shape[0] - 1 - center[0])
                if pbc[1] == 0:
                    y_lo = wp.max(y_lo, -center[1])
                    y_hi = wp.min(y_hi, shape[1] - 1 - center[1])
                if pbc[2] == 0:
                    z_lo = wp.max(z_lo, -center[2])
                    z_hi = wp.min(z_hi, shape[2] - 1 - center[2])
                for dx in range(x_lo, x_hi + 1):
                    for dy in range(y_lo, y_hi + 1):
                        if dx == -ring or dx == ring or dy == -ring or dy == ring:
                            for dz in range(z_lo, z_hi + 1):
                                count, limit2 = visit_bin(
                                    tid,
                                    target,
                                    graph,
                                    p_target,
                                    f,
                                    w_target,
                                    c,
                                    pbc,
                                    shape,
                                    org,
                                    step,
                                    height,
                                    half_extent,
                                    margin,
                                    g_offset,
                                    table_mask,
                                    center + wp.vec3i(dx, dy, dz),
                                    s_pos,
                                    s_wraps,
                                    s_batch,
                                    s_bin,
                                    order,
                                    starts,
                                    ends,
                                    cutoff2,
                                    k,
                                    count,
                                    limit2,
                                    indices,
                                    img_codes,
                                    shifts_arr,
                                    distances,
                                )
                                if wp.static(count_only):
                                    if count >= k:
                                        counts[target] = count
                                        return
                        else:
                            if -ring >= z_lo and -ring <= z_hi:
                                count, limit2 = visit_bin(
                                    tid,
                                    target,
                                    graph,
                                    p_target,
                                    f,
                                    w_target,
                                    c,
                                    pbc,
                                    shape,
                                    org,
                                    step,
                                    height,
                                    half_extent,
                                    margin,
                                    g_offset,
                                    table_mask,
                                    center + wp.vec3i(dx, dy, -ring),
                                    s_pos,
                                    s_wraps,
                                    s_batch,
                                    s_bin,
                                    order,
                                    starts,
                                    ends,
                                    cutoff2,
                                    k,
                                    count,
                                    limit2,
                                    indices,
                                    img_codes,
                                    shifts_arr,
                                    distances,
                                )
                                if wp.static(count_only):
                                    if count >= k:
                                        counts[target] = count
                                        return
                            if ring >= z_lo and ring <= z_hi:
                                count, limit2 = visit_bin(
                                    tid,
                                    target,
                                    graph,
                                    p_target,
                                    f,
                                    w_target,
                                    c,
                                    pbc,
                                    shape,
                                    org,
                                    step,
                                    height,
                                    half_extent,
                                    margin,
                                    g_offset,
                                    table_mask,
                                    center + wp.vec3i(dx, dy, ring),
                                    s_pos,
                                    s_wraps,
                                    s_batch,
                                    s_bin,
                                    order,
                                    starts,
                                    ends,
                                    cutoff2,
                                    k,
                                    count,
                                    limit2,
                                    indices,
                                    img_codes,
                                    shifts_arr,
                                    distances,
                                )
                                if wp.static(count_only):
                                    if count >= k:
                                        counts[target] = count
                                        return

            has_more = int(0)
            remaining = scalar(0)
            for axis in range(3):
                lower_bin = center[axis] - ring
                upper_bin = center[axis] + ring + 1
                if pbc[axis] != 0 or lower_bin > 0:
                    gap = (f[axis] - (org[axis] + scalar(lower_bin) * step[axis])) * height[axis]
                    remaining = gap if has_more == 0 else wp.min(remaining, gap)
                    has_more = int(1)
                if pbc[axis] != 0 or upper_bin < shape[axis]:
                    gap = (org[axis] + scalar(upper_bin) * step[axis] - f[axis]) * height[axis]
                    remaining = gap if has_more == 0 else wp.min(remaining, gap)
                    has_more = int(1)
            if has_more == 0:
                break
            relaxed_remaining = wp.max(scalar(0), remaining - margin)
            if relaxed_remaining * relaxed_remaining > limit2:
                break
            ring += 1

        if wp.static(sort_output and not count_only):
            # In-place heapsort to yield ascending (d2, source, img_code) order.
            for end_idx in range(count - 1, 0, -1):
                d_last = distances[end_idx, tid]
                i_last = indices[end_idx, tid]
                m_last = img_codes[end_idx, tid] if wp.static(periodic_images) else int(0)
                distances[end_idx, tid] = distances[0, tid]
                indices[end_idx, tid] = indices[0, tid]
                if wp.static(periodic_images):
                    img_codes[end_idx, tid] = img_codes[0, tid]
                at = int(0)
                while 2 * at + 1 < end_idx:
                    child = 2 * at + 1
                    right = child + 1
                    c_d = distances[child, tid]
                    c_i = indices[child, tid]
                    c_m = img_codes[child, tid] if wp.static(periodic_images) else int(0)
                    if right < end_idx:
                        rt_d = distances[right, tid]
                        rt_i = indices[right, tid]
                        rt_m = img_codes[right, tid] if wp.static(periodic_images) else int(0)
                        if worse(rt_d, rt_i, rt_m, c_d, c_i, c_m):
                            child = right
                            c_d = rt_d
                            c_i = rt_i
                            c_m = rt_m
                    if not worse(c_d, c_i, c_m, d_last, i_last, m_last):
                        break
                    distances[at, tid] = c_d
                    indices[at, tid] = c_i
                    if wp.static(periodic_images):
                        img_codes[at, tid] = c_m
                    at = child
                distances[at, tid] = d_last
                indices[at, tid] = i_last
                if wp.static(periodic_images):
                    img_codes[at, tid] = m_last

        counts[target] = count

    return query


def _wp_descriptor(wp, tensor, warp_dtype=None):
    return wp.from_torch(tensor, dtype=warp_dtype, requires_grad=False, return_ctype=True)


@lru_cache(maxsize=32)
def _uncapped_csr_kernel(
    dtype,
    periodic_images: bool,
    full_pbc: bool = False,
    is_fill: bool = False,
    write_coo: bool = False,
):
    wp = require_warp()
    scalar = wp.float64 if dtype == torch.float64 else wp.float32
    vec = wp.types.vector(length=3, dtype=scalar)
    mat = wp.types.matrix(shape=(3, 3), dtype=scalar)

    @wp.kernel(enable_backward=False)
    def uncapped_query(
        s_pos: wp.array(dtype=vec),
        s_frac: wp.array(dtype=vec),
        s_wraps: wp.array(dtype=wp.vec3i),
        s_batch: wp.array(dtype=wp.int32),
        s_bin: wp.array(dtype=wp.vec3i),
        order: wp.array(dtype=wp.int32),
        cell: wp.array(dtype=mat),
        periodic: wp.array(dtype=wp.vec3i),
        origin: wp.array(dtype=vec),
        width: wp.array(dtype=vec),
        heights: wp.array(dtype=vec),
        dims: wp.array(dtype=wp.vec3i),
        grid_offset: wp.array(dtype=wp.int32),
        starts: wp.array(dtype=wp.int32),
        ends: wp.array(dtype=wp.int32),
        axis_margins: wp.array(dtype=wp.vec3d),
        cart_margins: wp.array(dtype=wp.vec3d),
        cutoff: scalar,
        cutoff2: scalar,
        counts: wp.array(dtype=wp.int64),
        row_ptr: wp.array(dtype=wp.int64),
        edge_src: wp.array(dtype=wp.int64),
        edge_dst: wp.array(dtype=wp.int64),
        out_offsets: wp.array(dtype=wp.vec3l),
        mismatch: wp.array(dtype=wp.int32),
    ):
        tid = wp.tid()
        target = order[tid]
        graph = s_batch[tid]
        p_target = s_pos[tid]
        f = wp.vec3d(
            wp.float64((s_frac[tid] if wp.static(periodic_images) else p_target)[0]),
            wp.float64((s_frac[tid] if wp.static(periodic_images) else p_target)[1]),
            wp.float64((s_frac[tid] if wp.static(periodic_images) else p_target)[2]),
        )
        w_target = s_wraps[tid] if wp.static(periodic_images) else wp.vec3i(0)
        c = cell[graph] if wp.static(periodic_images) else mat()
        shape, center = dims[graph], s_bin[tid]
        org = wp.vec3d(wp.float64(origin[graph][0]), wp.float64(origin[graph][1]), wp.float64(origin[graph][2]))
        step = wp.vec3d(wp.float64(width[graph][0]), wp.float64(width[graph][1]), wp.float64(width[graph][2]))
        height = wp.vec3d(wp.float64(heights[graph][0]), wp.float64(heights[graph][1]), wp.float64(heights[graph][2]))
        g_offset = grid_offset[graph]
        pbc = wp.vec3i(1) if wp.static(full_pbc) else (periodic[graph] if wp.static(periodic_images) else wp.vec3i(0))

        axis_margin = axis_margins[graph]
        cart_margin = cart_margins[graph]
        half_extent = step * wp.float64(0.5)
        if wp.static(periodic_images):
            half_extent = wp.vec3d()
            for axis in range(3):
                for comp in range(3):
                    half_extent[comp] += wp.abs(step[axis] * wp.float64(c[axis, comp])) * wp.float64(0.5)

        cutoff_d = wp.float64(cutoff)
        cutoff2_f64 = wp.float64(cutoff2)
        max_int_d = wp.float64(1073741820.0)
        lo_b = wp.vec3i()
        hi_b = wp.vec3i()
        for axis in range(3):
            cap = wp.float64(shape[axis]) if pbc[axis] == 0 else max_int_d
            span = (
                int(
                    wp.min(
                        wp.ceil((cutoff_d + axis_margin[axis]) / wp.max(step[axis] * height[axis], wp.float64(1e-300))),
                        cap,
                    )
                )
                + 1
            )
            lo_b[axis] = wp.max(-span, -center[axis]) if pbc[axis] == 0 else -span
            hi_b[axis] = wp.min(span, shape[axis] - 1 - center[axis]) if pbc[axis] == 0 else span

        count = wp.int64(0)
        write_cursor = row_ptr[target] if wp.static(is_fill) else wp.int64(0)
        row_end = row_ptr[target + 1] if wp.static(is_fill) else wp.int64(0)
        for dx in range(lo_b[0], hi_b[0] + 1):
            for dy in range(lo_b[1], hi_b[1] + 1):
                for dz in range(lo_b[2], hi_b[2] + 1):
                    ijk = center + wp.vec3i(dx, dy, dz)
                    image = wp.vec3i(0)
                    wrapped = ijk
                    bound = wp.float64(0.0)
                    for axis in range(3):
                        if wp.static(periodic_images):
                            image[axis] = int(wp.floor(wp.float64(ijk[axis]) / wp.float64(shape[axis])))
                            wrapped[axis] = ijk[axis] - image[axis] * shape[axis]
                        lo = org[axis] + wp.float64(ijk[axis]) * step[axis]
                        gap = wp.max(wp.float64(0.0), wp.max(lo - f[axis], f[axis] - (lo + step[axis])))
                        bound = wp.max(bound, wp.max(wp.float64(0.0), gap * height[axis] - axis_margin[axis]))
                    if bound * bound > cutoff2_f64:
                        continue
                    bx = org[0] + (wp.float64(ijk[0]) + wp.float64(0.5)) * step[0] - f[0]
                    by = org[1] + (wp.float64(ijk[1]) + wp.float64(0.5)) * step[1] - f[1]
                    bz = org[2] + (wp.float64(ijk[2]) + wp.float64(0.5)) * step[2] - f[2]
                    if wp.static(periodic_images):
                        dcx = bx * wp.float64(c[0, 0]) + by * wp.float64(c[1, 0]) + bz * wp.float64(c[2, 0])
                        dcy = bx * wp.float64(c[0, 1]) + by * wp.float64(c[1, 1]) + bz * wp.float64(c[2, 1])
                        dcz = bx * wp.float64(c[0, 2]) + by * wp.float64(c[1, 2]) + bz * wp.float64(c[2, 2])
                        bx, by, bz = dcx, dcy, dcz
                    gx = wp.max(wp.float64(0.0), wp.abs(bx) - half_extent[0] - cart_margin[0])
                    gy = wp.max(wp.float64(0.0), wp.abs(by) - half_extent[1] - cart_margin[1])
                    gz = wp.max(wp.float64(0.0), wp.abs(bz) - half_extent[2] - cart_margin[2])
                    if gx * gx + gy * gy + gz * gz > cutoff2_f64:
                        continue
                    key = g_offset + (wrapped[0] * shape[1] + wrapped[1]) * shape[2] + wrapped[2]
                    is_zero_img = image[0] == 0 and image[1] == 0 and image[2] == 0
                    for cursor in range(starts[key], ends[key]):
                        source = order[cursor]
                        if source == target and is_zero_img:
                            continue
                        delta = p_target - s_pos[cursor]
                        shift = wp.vec3l(wp.int64(0), wp.int64(0), wp.int64(0))
                        if wp.static(periodic_images):
                            ws = s_wraps[cursor]
                            shift = wp.vec3l(
                                wp.int64(ws[0]) - wp.int64(w_target[0]) - wp.int64(image[0]),
                                wp.int64(ws[1]) - wp.int64(w_target[1]) - wp.int64(image[1]),
                                wp.int64(ws[2]) - wp.int64(w_target[2]) - wp.int64(image[2]),
                            )
                            delta += vec(scalar(shift[0]), scalar(shift[1]), scalar(shift[2])) * c
                        d2 = wp.dot(delta, delta)
                        if not wp.isfinite(d2) or not (d2 < cutoff2):
                            continue
                        if wp.static(is_fill):
                            if write_cursor < row_end:
                                edge_src[write_cursor] = wp.int64(source)
                                if wp.static(write_coo):
                                    edge_dst[write_cursor] = wp.int64(target)
                                if wp.static(periodic_images):
                                    out_offsets[write_cursor] = shift
                                write_cursor += wp.int64(1)
                            else:
                                wp.atomic_or(mismatch, 0, 1)
                        else:
                            count += wp.int64(1)

        if wp.static(is_fill):
            if write_cursor != row_end:
                wp.atomic_or(mismatch, 0, 2)
        else:
            counts[target] = count

    return uncapped_query


def _uncapped_pruning_margins(
    *,
    positions: Tensor,
    frac: Tensor,
    wraps: Tensor | None,
    batch: Tensor,
    occupied: Tensor,
    cell: Tensor | None,
    inv_t_f64: Tensor | None,
    periodic: Tensor | None,
    open_axes: bool,
    origin: Tensor,
    width: Tensor,
    cutoff: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute per-graph, per-axis pruning margins for uncapped Warp queries via shared Bauer-Skeel bounds."""
    from ..._knn_pbc import periodic_error_bounds

    device = positions.device
    graphs = len(occupied)
    u = 0.5 * torch.finfo(positions.dtype).eps
    fmax = float(torch.finfo(positions.dtype).max)
    cutoff_d = float(cutoff)
    occ_g = occupied > 0
    occ_mask = occ_g[:, None]

    pos_d = positions.double()
    pos_abs = pos_d.abs()
    if graphs == 1:
        pos_abs_max = pos_abs.amax(dim=0, keepdim=True)
        pos_lo, pos_hi = torch.aminmax(pos_d, dim=0)
        pos_span = (pos_hi - pos_lo).clamp_min(0.0).unsqueeze(0)
    else:
        eb = batch[:, None].expand(-1, 3)
        pos_abs_max = torch.zeros((graphs, 3), device=device, dtype=torch.float64)
        pos_abs_max.scatter_reduce_(0, eb, pos_abs, reduce="amax", include_self=True)
        pos_lo = torch.full((graphs, 3), float("inf"), device=device, dtype=torch.float64)
        pos_hi = -pos_lo
        pos_lo.scatter_reduce_(0, eb, pos_d, reduce="amin", include_self=True)
        pos_hi.scatter_reduce_(0, eb, pos_d, reduce="amax", include_self=True)
        pos_span = torch.where(occ_mask, (pos_hi - pos_lo).clamp_min(0.0), 0.0)

    if cell is None:
        margin = 8.0 * u * (pos_abs_max + origin.double().abs() + width.double().abs()) + (6.0 * u + 1.0e-12) * cutoff_d
        axis_margin = torch.where(occ_mask, margin, 0.0).contiguous()
        prec_ovf_t = ((~torch.isfinite(axis_margin)).any(dim=1) & occ_g).any().long()
        return axis_margin, axis_margin, prec_ovf_t

    cells_f64 = cell.double()
    inv = inv_t_f64.transpose(-1, -2)
    inv_norms = inv.norm(dim=1)
    heights_f64 = 1.0 / inv_norms.clamp_min(1e-300)
    mask_g = periodic if open_axes else torch.ones((graphs, 3), dtype=torch.bool, device=device)
    mask_f = mask_g.double()

    if graphs == 1:
        w_lo, w_hi = torch.aminmax(wraps, dim=0)
        w_span = (w_hi.double() - w_lo.double()).clamp_min(0.0).unsqueeze(0)
        frac_abs_max = frac.double().abs().amax(dim=0, keepdim=True)
    else:
        eb = batch[:, None].expand(-1, 3)
        w_d = wraps.double()
        w_lo = torch.full((graphs, 3), float("inf"), device=device, dtype=torch.float64)
        w_hi = -w_lo
        w_lo.scatter_reduce_(0, eb, w_d, reduce="amin", include_self=True)
        w_hi.scatter_reduce_(0, eb, w_d, reduce="amax", include_self=True)
        w_span = torch.where(occ_mask, (w_hi - w_lo).clamp_min(0.0), 0.0)
        frac_abs_max = torch.zeros((graphs, 3), device=device, dtype=torch.float64)
        frac_abs_max.scatter_reduce_(0, eb, frac.double().abs(), reduce="amax", include_self=True)

    c_abs = cells_f64.abs()
    eye = torch.eye(3, dtype=torch.float64, device=device)
    inv_res = (torch.bmm(cells_f64, inv) - eye).abs()
    p_inv_abs = torch.einsum("ga,gab->gb", pos_abs_max, inv.abs())
    w_bound = torch.where(mask_g, torch.ones_like(width, dtype=torch.float64), width.double().abs())
    frac_overshoot = (2.0 * u) * (origin.double().abs() + w_bound) + torch.einsum("gc,gca->ga", p_inv_abs, inv_res)
    zeros = torch.zeros((graphs, 3), device=device, dtype=torch.float64)
    bounds = periodic_error_bounds(
        cells_f64=cells_f64,
        inv=inv,
        inv_norms=inv_norms,
        heights_f64=heights_f64,
        masks=mask_g,
        base_shift_bound=2.0 * (w_span + 1.0),
        max_winding=zeros,
        max_wrapped=pos_abs_max,
        frac_abs_max=frac_abs_max,
        anchor_span=zeros,
        is_wrapped_modified=torch.zeros((graphs, 3), device=device, dtype=torch.bool),
        frac_overshoot=frac_overshoot,
        unit_roundoff=u,
        index_roundoff=u,
    )

    cart_skew = torch.einsum("gc,gca->ga", mask_f * inv_norms, c_abs)
    # Bound candidate shift magnitudes using original-frame separation so a tiny
    # pair straddling zero in a huge cell is not rejected by the +1 winding slack.
    orig_shift_bound = torch.ceil(torch.einsum("ga,gab->gb", pos_span, inv.abs()) + cutoff_d * inv_norms)
    tight_shift_bound = torch.minimum(w_span + 1.0 + cutoff_d * inv_norms, orig_shift_bound)
    shift_cart_max = torch.einsum("gc,gca->ga", mask_f * tight_shift_bound, c_abs)
    disp_ovf = (pos_span > fmax).any(dim=1) | (shift_cart_max > fmax).any(dim=1)
    prec_bad = (
        ((8.0 * u) * (1.0 + cart_skew.norm(dim=1)) >= 0.5) | (inv_res.amax(dim=(1, 2)) >= 1.0e-3) | disp_ovf
    ) & mask_g.any(dim=1)

    axis_margin_raw = bounds.plane_abs + (2.0 * bounds.plane_rel + 1.0e-12) * cutoff_d
    cart_margin_raw = bounds.box_abs + (2.0 * bounds.cart_rel + 1.0e-12) * cutoff_d
    prec_ovf_t = (
        (
            (prec_bad | (~torch.isfinite(axis_margin_raw)).any(dim=1) | (~torch.isfinite(cart_margin_raw)).any(dim=1))
            & occ_g
        )
        .any()
        .long()
    )
    axis_margin = torch.where(occ_mask, axis_margin_raw, 0.0).contiguous()
    cart_margin = torch.where(occ_mask, cart_margin_raw, 0.0).contiguous()
    return axis_margin, cart_margin, prec_ovf_t


def _prepare_grid_state(
    wp,
    positions: Tensor,
    cell: Tensor | None,
    pbc: Tensor | bool | None,
    batch: Tensor,
    cutoff: float,
    *,
    bin_width: float | None,
    num_graphs: int | None,
    validate: bool,
    zero_sync: bool,
    uncapped: bool = False,
    known_pbc_state: tuple[int, bool, bool] | None = None,
):
    """Prepare geometry, bins, stable/unstable sort order, and sorted atom buffers."""
    from ._grid_io import assign_kernel, gather_sorted_kernel, hash_assign_kernel

    n = positions.shape[0]
    device, dtype = positions.device, positions.dtype
    wp.init()
    batch = batch.to(device=device, dtype=torch.long)

    if zero_sync:
        graphs = operator.index(num_graphs)
        if graphs <= 0:
            raise ValueError("num_graphs must be positive")
        periodic_images = pbc is None
        open_axes = not periodic_images
        periodic = None
    elif known_pbc_state is not None:
        graphs, periodic_images, open_axes = known_pbc_state
        if pbc is None or isinstance(pbc, bool):
            periodic = None
        else:
            periodic = pbc.to(device=device, dtype=torch.bool).reshape(-1, 3)
            periodic = periodic.expand(graphs, -1) if periodic.shape[0] == 1 else periodic[:graphs]
            if periodic.shape[0] != graphs:
                raise ValueError("Missing PBC metadata for a batch graph")
    elif pbc is False or pbc is None:
        if num_graphs is not None and not validate:
            graphs = operator.index(num_graphs)
        else:
            bmin, bmax = torch.aminmax(batch)
            first, last = torch.stack((bmin, bmax)).tolist()
            if first < 0:
                raise ValueError("Expected nonnegative batch IDs")
            graphs = last + 1 if num_graphs is None else max(operator.index(num_graphs), last + 1)
        periodic_images = pbc is None
        open_axes = not periodic_images
        periodic = None
    else:
        periodic = pbc.to(device=device, dtype=torch.bool).reshape(-1, 3)
        bmin, bmax = torch.aminmax(batch)
        active = (torch.arange(len(periodic), device=device) <= bmax)[:, None]
        first, last, has_p, has_o = torch.stack(
            (bmin, bmax, (periodic & active).any().long(), (~periodic & active).any().long())
        ).tolist()
        if first < 0:
            raise ValueError("Expected nonnegative batch IDs")
        graphs = last + 1 if num_graphs is None else max(operator.index(num_graphs), last + 1)
        periodic_images = bool(has_p)
        open_axes = bool(has_o)
        periodic = periodic.expand(graphs, -1) if periodic.shape[0] == 1 else periodic[:graphs]
        if periodic.shape[0] != graphs:
            raise ValueError("Missing PBC metadata for a batch graph")

    scalar = wp.float64 if dtype == torch.float64 else wp.float32
    vec = wp.types.vector(length=3, dtype=scalar)
    mat = wp.types.matrix(shape=(3, 3), dtype=scalar)

    def desc(tensor, warp_dtype=None):
        return _wp_descriptor(wp, tensor, warp_dtype)

    stream = wp.stream_from_torch(torch.cuda.current_stream(device))
    positions = positions.contiguous()
    batch32 = batch.int().contiguous()
    mask = periodic.int().contiguous() if (periodic_images and open_axes) else None
    occupied = torch.zeros(graphs, device=device, dtype=torch.long)
    invalid = torch.zeros(1, device=device, dtype=torch.int32)
    overflow = torch.zeros(1, device=device, dtype=torch.int32) if (uncapped and periodic_images) else None
    wraps = None
    inv_t_f64 = None

    if periodic_images:
        if cell is None:
            raise ValueError("Periodic graphs require cell metadata")
        cell = cell.reshape(-1, 3, 3)
        cell = cell.expand(graphs, -1, -1) if cell.shape[0] == 1 else cell[:graphs]
        if cell.shape[0] != graphs:
            raise ValueError("Missing cell metadata for a batch graph")
        cell = cell.to(device=device, dtype=dtype).contiguous()
        if open_axes:
            cell = torch.where(periodic.any(dim=1)[:, None, None], cell, torch.eye(3, device=device, dtype=dtype))
        height = torch.empty((graphs, 3), device=device, dtype=dtype)
        frac = torch.empty_like(positions)
        wraps = torch.empty((n, 3), device=device, dtype=torch.int32)
        if uncapped:
            from ._grid_geometry import cell_inverse_f64_kernel, uncapped_geometry_kernel

            inv_t_f64 = torch.empty((graphs, 3, 3), device=device, dtype=torch.float64)
            wp.launch(
                cell_inverse_f64_kernel(dtype),
                dim=graphs,
                inputs=[desc(cell, mat), desc(inv_t_f64, wp.mat33d), desc(height, vec), desc(invalid)],
                stream=stream,
            )
            wp.launch(
                uncapped_geometry_kernel(dtype),
                dim=n,
                inputs=[
                    desc(positions, vec),
                    desc(batch32),
                    desc(inv_t_f64, wp.mat33d),
                    desc(mask, wp.vec3i) if open_axes else None,
                    int(open_axes),
                    desc(frac, vec),
                    desc(wraps, wp.vec3i),
                    desc(occupied),
                    desc(invalid),
                    desc(overflow),
                ],
                stream=stream,
            )
        else:
            from ._grid_geometry import cell_inverse_kernel, geometry_kernel

            inv_t = torch.empty_like(cell)
            wp.launch(
                cell_inverse_kernel(dtype),
                dim=graphs,
                inputs=[desc(cell, mat), desc(inv_t, mat), desc(height, vec), desc(invalid)],
                stream=stream,
            )
            wp.launch(
                geometry_kernel(dtype),
                dim=n,
                inputs=[
                    desc(positions, vec),
                    desc(batch32),
                    desc(inv_t, mat),
                    desc(mask, wp.vec3i) if open_axes else None,
                    int(open_axes),
                    desc(frac, vec),
                    desc(wraps, wp.vec3i),
                    desc(occupied),
                    desc(invalid),
                ],
                stream=stream,
            )
    else:
        if validate:
            invalid = (~torch.isfinite(positions)).any().to(torch.int32).view(1)
        cell = None
        frac = positions
        height = positions.new_ones((graphs, 3))
        if graphs == 1:
            occupied.fill_(n)
        else:
            occupied.scatter_add_(0, batch, torch.ones(1, dtype=torch.long, device=device).expand_as(batch))

    if open_axes:
        if graphs == 1:
            lo = frac.amin(dim=0, keepdim=True)
            hi = frac.amax(dim=0, keepdim=True)
        else:
            expanded_batch = batch[:, None].expand(-1, 3)
            lo = torch.full((graphs, 3), float("inf"), device=device, dtype=dtype)
            hi = -lo
            lo.scatter_reduce_(0, expanded_batch, frac, reduce="amin", include_self=True)
            hi.scatter_reduce_(0, expanded_batch, frac, reduce="amax", include_self=True)
            lo = torch.where(occupied[:, None] > 0, lo, 0)
            hi = torch.where(occupied[:, None] > 0, hi, 0)
        origin = lo - 1e-5
        extent = hi - lo + 2e-5
        if periodic_images:
            origin = torch.where(periodic, 0, origin)
            extent = torch.where(periodic, 1, extent)
    else:
        origin = torch.zeros_like(height)
        extent = torch.ones_like(height)

    phys_extent = extent * height
    if bin_width is None:
        vol = phys_extent.double().prod(dim=1).clamp_min(1e-12)
        rho = occupied.double() / vol
        ideal_w = (16.0 / rho.clamp_min(1e-12)).pow(1.0 / 3.0)
        bw = ideal_w.clamp(min=cutoff / 3.0, max=cutoff)[:, None]
    else:
        bw = float(bin_width)
        if not math.isfinite(bw) or bw <= 0:
            raise ValueError("bin_width must be positive")

    axis_cap = (occupied * 8 + 64).double().pow(1 / 3).ceil()
    dims = torch.minimum((phys_extent.double() / bw).floor().clamp_min(1.0), axis_cap[:, None]).long()
    width = extent / dims

    dims32 = dims.int().contiguous()
    frac, origin, width = frac.contiguous(), origin.contiguous(), width.contiguous()
    atom_bin = torch.empty((n, 3), device=device, dtype=torch.int32)
    keys = torch.empty(n, device=device, dtype=torch.int32)

    axis_margins = None
    cart_margins = None
    if zero_sync:
        table_size = 1 << max(8, (4 * n).bit_length())
        table_mask = table_size - 1
        offsets32 = None
        bin_counts = torch.zeros(table_size, device=device, dtype=torch.int32)
        wp.launch(
            hash_assign_kernel(dtype),
            dim=n,
            inputs=[
                desc(frac, vec),
                desc(batch32),
                desc(origin, vec),
                desc(width, vec),
                desc(dims32, wp.vec3i),
                table_mask,
                desc(atom_bin, wp.vec3i),
                desc(keys),
                desc(bin_counts),
            ],
            stream=stream,
        )
        use_packed = not periodic_images
        use_hash = True
    else:
        grid_sizes = dims.prod(dim=1)
        offsets = grid_sizes.cumsum(0) - grid_sizes
        if periodic_images:
            h_check = torch.where(periodic, height, torch.full_like(height, float("inf"))) if open_axes else height
            packed_ok_t = (h_check * 500.0 > cutoff).all().long()
        else:
            packed_ok_t = torch.ones((), device=device, dtype=torch.long)
        if uncapped:
            axis_margins, cart_margins, prec_ovf_t = _uncapped_pruning_margins(
                positions=positions,
                frac=frac,
                wraps=wraps,
                batch=batch,
                occupied=occupied,
                cell=cell,
                inv_t_f64=inv_t_f64,
                periodic=periodic,
                open_axes=open_axes,
                origin=origin,
                width=width,
                cutoff=cutoff,
            )
            p_mask = (
                periodic
                if (periodic_images and open_axes)
                else (
                    torch.ones_like(dims, dtype=torch.bool)
                    if periodic_images
                    else torch.zeros_like(dims, dtype=torch.bool)
                )
            )
            occ_g = occupied > 0
            bin_phys = (width.double() * height.double()).clamp_min(1e-300)
            padded_span = torch.ceil((float(cutoff) + axis_margins) / bin_phys) + 1.0
            visited_axis = torch.where(
                p_mask,
                2.0 * padded_span + 1.0,
                torch.minimum(2.0 * padded_span + 1.0, dims.double()),
            )
            visited_total = visited_axis.prod(dim=1)
            if bin_width is None and periodic_images:
                # Fall back to single-bin periodic axes when large pruning margins blow up auto-grid visits.
                over_budget = occ_g & (visited_total > 16_777_216.0)
                dims = torch.where(over_budget[:, None] & p_mask, 1, dims)
                width = (extent / dims).contiguous()
                dims32 = dims.int().contiguous()
                grid_sizes = dims.prod(dim=1)
                offsets = grid_sizes.cumsum(0) - grid_sizes
                bin_phys = (width.double() * height.double()).clamp_min(1e-300)
                padded_span = torch.ceil((float(cutoff) + axis_margins) / bin_phys) + 1.0
                visited_axis = torch.where(
                    p_mask,
                    2.0 * padded_span + 1.0,
                    torch.minimum(2.0 * padded_span + 1.0, dims.double()),
                )
                visited_total = visited_axis.prod(dim=1)
            axis_ext_ovf = (
                p_mask
                & (
                    (~torch.isfinite(padded_span))
                    | (padded_span > (1 << 29))
                    | (padded_span / dims.double() > (1 << 29))
                )
            ).any(dim=1)
            ext_ovf_t = (
                ((axis_ext_ovf | (~torch.isfinite(visited_total)) | (visited_total > 16_777_216.0)) & occ_g)
                .any()
                .long()
            )
        else:
            prec_ovf_t = torch.zeros((), device=device, dtype=torch.long)
            ext_ovf_t = torch.zeros((), device=device, dtype=torch.long)
        ovf_t = overflow[0].long() if overflow is not None else torch.zeros((), device=device, dtype=torch.long)
        is_invalid, is_overflow, is_prec_ovf, is_ext_ovf, total_cells, packed_ok = torch.stack(
            (invalid[0].long(), ovf_t, prec_ovf_t, ext_ovf_t, grid_sizes.sum(), packed_ok_t)
        ).tolist()
        if validate and is_invalid:
            if periodic_images:
                raise ValueError("Warp top-k requires finite positions and nonsingular finite periodic cells")
            raise ValueError("Warp top-k requires finite positions")
        if is_overflow:
            raise OverflowError("Periodic coordinates exceed supported int32 winding range")
        if is_prec_ovf:
            raise OverflowError("Periodic geometry exceeds supported floating-point precision envelope")
        if is_ext_ovf:
            raise OverflowError("Periodic cutoff search extent exceeds supported traversal range")
        if total_cells > torch.iinfo(torch.int32).max:
            raise ValueError("Periodic grid exceeds the supported int32 bin index range")
        use_packed = bool(packed_ok) or not periodic_images
        use_hash = False
        table_mask = 0
        offsets32 = offsets.int()
        bin_counts = torch.zeros(total_cells, device=device, dtype=torch.int32)
        wp.launch(
            assign_kernel(dtype),
            dim=n,
            inputs=[
                desc(frac, vec),
                desc(batch32),
                desc(origin, vec),
                desc(width, vec),
                desc(dims32, wp.vec3i),
                desc(offsets32),
                desc(atom_bin, wp.vec3i),
                desc(keys),
                desc(bin_counts),
            ],
            stream=stream,
        )

    order = torch.argsort(keys, stable=bool(uncapped)).int()
    ends = bin_counts.cumsum(0, dtype=torch.int32)
    starts = ends - bin_counts

    s_pos = torch.empty_like(positions)
    s_frac = torch.empty_like(frac) if periodic_images else s_pos
    s_wraps = torch.empty_like(wraps) if periodic_images else None
    s_batch = torch.empty_like(batch32)
    s_bin = torch.empty_like(atom_bin)
    inv_order = torch.empty(n, device=device, dtype=torch.int32)
    wp.launch(
        gather_sorted_kernel(dtype, periodic_images),
        dim=n,
        inputs=[
            desc(order),
            desc(positions, vec),
            desc(frac, vec),
            desc(wraps, wp.vec3i) if periodic_images else None,
            desc(batch32),
            desc(atom_bin, wp.vec3i),
            desc(s_pos, vec),
            desc(s_frac, vec),
            desc(s_wraps, wp.vec3i) if periodic_images else None,
            desc(s_batch),
            desc(s_bin, wp.vec3i),
            desc(inv_order),
        ],
        stream=stream,
    )
    arrays = [
        (s_pos, vec),
        (s_frac, vec),
        (s_wraps, wp.vec3i),
        (s_batch, wp.int32),
        (s_bin, wp.vec3i),
        (order, wp.int32),
        (cell, mat),
        (mask, wp.vec3i),
        (origin, vec),
        (width, vec),
        (height.contiguous(), vec),
        (dims32, wp.vec3i),
        (offsets32, wp.int32),
        (starts, wp.int32),
        (ends, wp.int32),
    ]
    if uncapped:
        arrays.extend([(axis_margins, wp.vec3d), (cart_margins, wp.vec3d)])
    return stream, periodic_images, open_axes, use_packed, use_hash, table_mask, inv_order, wraps, arrays


def _run_grid_query(
    wp,
    positions: Tensor,
    cell: Tensor | None,
    pbc: Tensor | None,
    batch: Tensor,
    cutoff: float,
    k: int,
    *,
    bin_width: float | None,
    num_graphs: int | None,
    validate: bool,
    sort_output: bool,
    zero_sync: bool,
    adaptive_cap: bool = False,
    known_pbc_state: tuple[int, bool, bool] | None = None,
):
    """Prepare grid/hash bins and run the top-k spatial query on the current CUDA stream."""
    device, dtype = positions.device, positions.dtype
    n = positions.shape[0]
    stream, periodic_images, open_axes, use_packed, use_hash, table_mask, inv_order, wraps, arrays = (
        _prepare_grid_state(
            wp,
            positions,
            cell,
            pbc,
            batch,
            cutoff,
            bin_width=bin_width,
            num_graphs=num_graphs,
            validate=validate,
            zero_sync=zero_sync,
            uncapped=False,
            known_pbc_state=known_pbc_state,
        )
    )

    def desc(tensor, warp_dtype=None):
        return _wp_descriptor(wp, tensor, warp_dtype)

    bytes_per_slot = 4 + positions.element_size() + ((4 if use_packed else 12) if periodic_images else 0)
    counts = None
    if adaptive_cap and k > _ADAPTIVE_MIN_CAP and n * k * bytes_per_slot >= _ADAPTIVE_MIN_HEAP_BYTES:
        sat_limit = min(k, _MAX_RANKED_CAP)
        counts = torch.empty(n, device=device, dtype=torch.int32)
        wp.launch(
            _query_kernel(dtype, periodic_images, periodic_images and not open_axes, False, use_packed, use_hash, True),
            dim=n,
            inputs=[desc(t, w) if t is not None else None for t, w in arrays] + [cutoff, sat_limit, table_mask],
            outputs=[None, None, None, None, desc(counts)],
            stream=stream,
            block_dim=128,
        )
        d_max = int(counts.max().item())
        if k > _MAX_RANKED_CAP and d_max == _MAX_RANKED_CAP:
            raise OverflowError("Neighbor degree exceeds supported Warp ranked heap capacity")
        if d_max == 0:
            return stream, periodic_images, use_packed, counts, inv_order, wraps, None, None, None
        k = min(k, d_max)
    if adaptive_cap and k > _MAX_RANKED_CAP:
        raise OverflowError("Neighbor cap exceeds supported Warp ranked heap capacity")

    indices = torch.empty((k, n), device=device, dtype=torch.int32)
    img_codes = torch.empty((k, n), device=device, dtype=torch.int32) if (periodic_images and use_packed) else None
    shifts_arr = (
        torch.empty((k, n, 3), device=device, dtype=torch.int32) if (periodic_images and not use_packed) else None
    )
    distances = torch.empty((k, n), device=device, dtype=dtype)
    if counts is None:
        counts = torch.empty(n, device=device, dtype=torch.int32)
    wp.launch(
        _query_kernel(dtype, periodic_images, periodic_images and not open_axes, sort_output, use_packed, use_hash),
        dim=n,
        inputs=[desc(t, w) if t is not None else None for t, w in arrays] + [cutoff, k, table_mask],
        outputs=[
            desc(indices),
            desc(img_codes) if img_codes is not None else None,
            desc(shifts_arr, wp.vec3i) if shifts_arr is not None else None,
            desc(distances),
            desc(counts),
        ],
        stream=stream,
        block_dim=128,
    )
    return stream, periodic_images, use_packed, counts, inv_order, wraps, indices, img_codes, shifts_arr


@torch.no_grad()
def grid_neighbors(
    positions: Tensor,
    cell: Tensor | None,
    pbc: Tensor | None,
    batch: Tensor,
    cutoff: float,
    max_neighbors: int,
    *,
    bin_width: float | None = None,
    sort_output: bool = False,
    return_offsets: bool = True,
) -> tuple[Tensor, Tensor] | Tensor:
    """Return incoming top-k edges inside cutoff; ties use (source, offset)."""
    wp = require_warp()

    if positions.device.type != "cuda" or positions.dtype not in (torch.float32, torch.float64):
        raise ValueError("Warp top-k requires CUDA float32 or float64 positions")
    k = operator.index(max_neighbors)
    if k <= 0 or not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Warp top-k requires a positive neighbor cap and cutoff")
    n = positions.shape[0]
    device = positions.device
    if n == 0:
        edges = torch.empty((2, 0), dtype=torch.long, device=device)
        if not return_offsets:
            return edges
        return edges, torch.empty((0, 3), dtype=torch.long, device=device)

    from ._grid_io import pack_obc, pack_pbc_img, pack_pbc_vec3i

    def desc(tensor, warp_dtype=None):
        return _wp_descriptor(wp, tensor, warp_dtype)

    with torch.cuda.device(device):
        stream, periodic_images, use_packed, counts, inv_order, wraps, indices, img_codes, shifts_arr = _run_grid_query(
            wp,
            positions,
            cell,
            pbc,
            batch,
            cutoff,
            k,
            bin_width=bin_width,
            num_graphs=None,
            validate=True,
            sort_output=sort_output,
            zero_sync=False,
            adaptive_cap=True,
        )
        if indices is None:
            edges = torch.empty((2, 0), dtype=torch.long, device=device)
            if periodic_images or return_offsets:
                return edges, torch.empty((0, 3), dtype=torch.long, device=device)
            return edges
        k_eff = indices.shape[0]
        edge_ends = counts.cumsum(0)
        total = int(edge_ends[-1])
        if total > torch.iinfo(torch.int32).max // edge_ends.element_size():
            row, slot = torch.nonzero(torch.arange(k_eff, device=device)[None] < counts[:, None], as_tuple=True)
            tids = inv_order[row].long()
            src = indices[slot, tids].long()
            edge_index = torch.stack((src, row))
            if not periodic_images:
                return edge_index if not return_offsets else (edge_index, edge_index.new_zeros((total, 3)))
            if use_packed:
                code = img_codes[slot, tids]
                ix = 512 - ((code >> 20) & 1023)
                iy = 512 - ((code >> 10) & 1023)
                iz = 512 - (code & 1023)
                img = torch.stack((ix, iy, iz), dim=1)
                cell_offsets = (wraps[src] - wraps[row] - img).long()
            else:
                cell_offsets = shifts_arr[slot, tids].long()
            return edge_index, cell_offsets

        edge_index = torch.empty((2, total), device=device, dtype=torch.long)
        if periodic_images:
            cell_offsets = torch.empty((total, 3), device=device, dtype=torch.long)
            if total:
                if use_packed:
                    wp.launch(
                        pack_pbc_img,
                        dim=(n, k_eff),
                        inputs=[
                            desc(edge_ends),
                            desc(counts),
                            desc(inv_order),
                            desc(wraps, wp.vec3i),
                            desc(indices),
                            desc(img_codes),
                            desc(edge_index),
                            desc(cell_offsets, wp.vec3l),
                        ],
                        stream=stream,
                    )
                else:
                    wp.launch(
                        pack_pbc_vec3i,
                        dim=(n, k_eff),
                        inputs=[
                            desc(edge_ends),
                            desc(counts),
                            desc(inv_order),
                            desc(indices),
                            desc(shifts_arr, wp.vec3i),
                            desc(edge_index),
                            desc(cell_offsets, wp.vec3l),
                        ],
                        stream=stream,
                    )
            return edge_index, cell_offsets

        if total:
            wp.launch(
                pack_obc,
                dim=(n, k_eff),
                inputs=[
                    desc(edge_ends),
                    desc(counts),
                    desc(inv_order),
                    desc(indices),
                    desc(edge_index),
                ],
                stream=stream,
            )
        if not return_offsets:
            return edge_index
        return edge_index, edge_index.new_zeros((total, 3))


@torch.no_grad()
def grid_csr(
    positions: Tensor,
    cell: Tensor | None,
    pbc: Tensor | bool | None,
    batch: Tensor,
    cutoff: float,
    max_neighbors: int,
    *,
    bin_width: float | None = None,
    num_graphs: int | None = None,
    validate: bool = True,
    sort_output: bool = False,
    return_offsets: bool = True,
    known_pbc_state: tuple[int, bool, bool] | None = None,
) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor]:
    """Return incoming top-k neighbors directly in target-major CSR format."""
    wp = require_warp()

    if positions.device.type != "cuda" or positions.dtype not in (torch.float32, torch.float64):
        raise ValueError("Warp top-k requires CUDA float32 or float64 positions")
    k = operator.index(max_neighbors)
    if k <= 0 or not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Warp top-k requires a positive neighbor cap and cutoff")
    n = positions.shape[0]
    device = positions.device
    if n == 0:
        row_ptr = torch.zeros(1, dtype=torch.long, device=device)
        edge_src = torch.empty(0, dtype=torch.long, device=device)
        if not return_offsets:
            return row_ptr, edge_src
        return row_ptr, edge_src, torch.empty((0, 3), dtype=torch.long, device=device)

    from ._grid_io import pack_csr_obc, pack_csr_pbc_img, pack_csr_pbc_vec3i

    def desc(tensor, warp_dtype=None):
        return _wp_descriptor(wp, tensor, warp_dtype)

    # For already-validated OBC grid calls (pbc is False, validate=False, num_graphs known),
    # use the power-of-2 spatial hash path to eliminate the dense grid_sizes.sum() D2H sync.
    use_hash_zero_sync = pbc is False and not validate and num_graphs is not None
    with torch.cuda.device(device):
        stream, periodic_images, use_packed, counts, inv_order, wraps, indices, img_codes, shifts_arr = _run_grid_query(
            wp,
            positions,
            cell,
            pbc,
            batch,
            cutoff,
            k,
            bin_width=bin_width,
            num_graphs=num_graphs,
            validate=validate,
            sort_output=sort_output,
            zero_sync=use_hash_zero_sync,
            adaptive_cap=True,
            known_pbc_state=known_pbc_state,
        )
        if indices is None:
            row_ptr = torch.zeros(n + 1, dtype=torch.long, device=device)
            edge_src = torch.empty(0, dtype=torch.long, device=device)
            if periodic_images or return_offsets:
                return row_ptr, edge_src, torch.empty((0, 3), dtype=torch.long, device=device)
            return row_ptr, edge_src
        k_eff = indices.shape[0]
        row_ptr = torch.empty(n + 1, device=device, dtype=torch.long)
        row_ptr[0] = 0
        torch.cumsum(counts, dim=0, dtype=torch.long, out=row_ptr[1:])
        total = int(row_ptr[-1])
        max_elem_bytes = 24 if periodic_images else 8
        if total > torch.iinfo(torch.int32).max // max_elem_bytes:
            row, slot = torch.nonzero(torch.arange(k_eff, device=device)[None] < counts[:, None], as_tuple=True)
            tids = inv_order[row].long()
            edge_src = indices[slot, tids].long()
            if not periodic_images:
                if not return_offsets:
                    return row_ptr, edge_src
                return row_ptr, edge_src, edge_src.new_zeros((total, 3))
            if use_packed:
                code = img_codes[slot, tids]
                ix = 512 - ((code >> 20) & 1023)
                iy = 512 - ((code >> 10) & 1023)
                iz = 512 - (code & 1023)
                img = torch.stack((ix, iy, iz), dim=1)
                cell_offsets = (wraps[edge_src] - wraps[row] - img).long()
            else:
                cell_offsets = shifts_arr[slot, tids].long()
            return row_ptr, edge_src, cell_offsets

        edge_src = torch.empty(total, device=device, dtype=torch.long)
        if periodic_images:
            cell_offsets = torch.empty((total, 3), device=device, dtype=torch.long)
            if total:
                if use_packed:
                    wp.launch(
                        pack_csr_pbc_img,
                        dim=(n, k_eff),
                        inputs=[
                            desc(row_ptr),
                            desc(counts),
                            desc(inv_order),
                            desc(wraps, wp.vec3i),
                            desc(indices),
                            desc(img_codes),
                            desc(edge_src),
                            desc(cell_offsets, wp.vec3l),
                        ],
                        stream=stream,
                    )
                else:
                    wp.launch(
                        pack_csr_pbc_vec3i,
                        dim=(n, k_eff),
                        inputs=[
                            desc(row_ptr),
                            desc(counts),
                            desc(inv_order),
                            desc(indices),
                            desc(shifts_arr, wp.vec3i),
                            desc(edge_src),
                            desc(cell_offsets, wp.vec3l),
                        ],
                        stream=stream,
                    )
            return row_ptr, edge_src, cell_offsets

        if total:
            wp.launch(
                pack_csr_obc,
                dim=(n, k_eff),
                inputs=[
                    desc(row_ptr),
                    desc(counts),
                    desc(inv_order),
                    desc(indices),
                    desc(edge_src),
                ],
                stream=stream,
            )
        if not return_offsets:
            return row_ptr, edge_src
        return row_ptr, edge_src, edge_src.new_zeros((total, 3))


@torch.no_grad()
def grid_matrix(
    positions: Tensor,
    cell: Tensor | None,
    pbc: Tensor | None,
    batch: Tensor,
    cutoff: float,
    max_neighbors: int,
    *,
    bin_width: float | None = None,
    fill_value: int = -1,
    num_graphs: int | None = None,
    validate: bool = True,
    sort_output: bool = False,
    return_shifts: bool = True,
) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor]:
    """Fixed-shape padded (N, K) neighbor matrix with zero-sync Spatial Hash path.

    When ``validate=False``, ``num_graphs`` is provided, and ``pbc`` is ``None``
    (full PBC) or all-open (``return_shifts=False``), this function performs
    zero host-device synchronizations and is CUDA Graph captureable.
    """
    wp = require_warp()

    if positions.device.type != "cuda" or positions.dtype not in (torch.float32, torch.float64):
        raise ValueError("Warp top-k requires CUDA float32 or float64 positions")
    from ..._boundary import validate_fill_value

    k = operator.index(max_neighbors)
    if k <= 0 or not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Warp top-k requires a positive neighbor cap and cutoff")
    fill_val = validate_fill_value(fill_value)
    n = positions.shape[0]
    device = positions.device
    if n == 0:
        idx = torch.empty((0, k), dtype=torch.int32, device=device)
        cnt = torch.empty(0, dtype=torch.int32, device=device)
        if not return_shifts:
            return idx, cnt
        return idx, torch.empty((0, k, 3), dtype=torch.int32, device=device), cnt

    from ._grid_io import scatter_matrix_obc, scatter_matrix_pbc_img, scatter_matrix_pbc_vec3i

    def desc(tensor, warp_dtype=None):
        return _wp_descriptor(wp, tensor, warp_dtype)

    zero_sync = not validate and num_graphs is not None and (pbc is None or not return_shifts)
    with torch.cuda.device(device):
        stream, periodic_images, use_packed, counts, inv_order, wraps, indices, img_codes, shifts_arr = _run_grid_query(
            wp,
            positions,
            cell,
            pbc,
            batch,
            cutoff,
            k,
            bin_width=bin_width,
            num_graphs=num_graphs,
            validate=validate,
            sort_output=sort_output,
            zero_sync=zero_sync,
            adaptive_cap=False,
        )
        out_idx = torch.empty((n, k), device=device, dtype=torch.int32)
        if periodic_images:
            out_shifts = torch.empty((n, k, 3), device=device, dtype=torch.int32)
            if use_packed:
                wp.launch(
                    scatter_matrix_pbc_img,
                    dim=(n, k),
                    inputs=[
                        desc(counts),
                        desc(inv_order),
                        desc(wraps, wp.vec3i),
                        desc(indices),
                        desc(img_codes),
                        fill_val,
                        desc(out_idx),
                        desc(out_shifts, wp.vec3i),
                    ],
                    stream=stream,
                )
            else:
                wp.launch(
                    scatter_matrix_pbc_vec3i,
                    dim=(n, k),
                    inputs=[
                        desc(counts),
                        desc(inv_order),
                        desc(indices),
                        desc(shifts_arr, wp.vec3i),
                        fill_val,
                        desc(out_idx),
                        desc(out_shifts, wp.vec3i),
                    ],
                    stream=stream,
                )
            return out_idx, out_shifts, counts

        wp.launch(
            scatter_matrix_obc,
            dim=(n, k),
            inputs=[
                desc(counts),
                desc(inv_order),
                desc(indices),
                fill_val,
                desc(out_idx),
            ],
            stream=stream,
        )
        if not return_shifts:
            return out_idx, counts
        return out_idx, out_idx.new_zeros((n, k, 3)), counts


def _empty_uncapped(device, write_coo: bool, return_offsets: bool, row_ptr: Tensor | None = None):
    off = torch.empty((0, 3), dtype=torch.long, device=device) if return_offsets else None
    if write_coo:
        edges = torch.empty((2, 0), dtype=torch.long, device=device)
        return (edges, off) if return_offsets else edges
    ptr = torch.zeros(1, dtype=torch.long, device=device) if row_ptr is None else row_ptr
    src = torch.empty(0, dtype=torch.long, device=device)
    return (ptr, src, off) if return_offsets else (ptr, src)


def _run_uncapped_fill_pass(
    wp,
    stream,
    dtype,
    device,
    n,
    periodic_images,
    full_pbc,
    arrays,
    cutoff,
    cutoff2,
    row_ptr,
    total_edges,
    *,
    write_coo: bool,
    return_offsets: bool,
):
    """Execute Pass 2 of the uncapped radius kernel with overfill/underfill verification."""
    desc = lambda t, w=None: _wp_descriptor(wp, t, w)  # noqa: E731
    edges = torch.empty((2, total_edges), device=device, dtype=torch.long) if write_coo else None
    edge_src = edges[0] if write_coo else torch.empty(total_edges, device=device, dtype=torch.long)
    edge_dst = edges[1] if write_coo else None
    out_offsets = torch.empty((total_edges, 3), device=device, dtype=torch.long) if periodic_images else None
    mismatch = torch.zeros(1, device=device, dtype=torch.int32)
    extra = [
        cutoff,
        cutoff2,
        None,
        desc(row_ptr),
        desc(edge_src),
        desc(edge_dst) if edge_dst is not None else None,
        desc(out_offsets, wp.vec3l) if out_offsets is not None else None,
        desc(mismatch),
    ]
    wp.launch(
        _uncapped_csr_kernel(dtype, periodic_images, full_pbc, is_fill=True, write_coo=write_coo),
        dim=n,
        inputs=[desc(t, w) if t is not None else None for t, w in arrays] + extra,
        stream=stream,
        block_dim=128,
    )
    code = int(mismatch.item())
    if code != 0:
        kind = {1: "overfill", 2: "underfill", 3: "overfill+underfill"}.get(code, "unknown")
        raise RuntimeError(f"Warp uncapped count/fill mismatch ({kind}, code={code})")
    if periodic_images:
        offsets = out_offsets
    elif return_offsets:
        offsets = torch.zeros((total_edges, 3), device=device, dtype=torch.long)
    else:
        return edges if write_coo else (row_ptr, edge_src)
    return (edges, offsets) if write_coo else (row_ptr, edge_src, offsets)


@torch.no_grad()
def _grid_uncapped(
    positions: Tensor,
    cell: Tensor | None,
    pbc: Tensor | bool | None,
    batch: Tensor,
    cutoff: float,
    *,
    bin_width: float | None = None,
    return_offsets: bool = True,
    write_coo: bool = False,
    known_pbc_state: tuple[int, bool, bool] | None = None,
):
    from ..._boundary import checked_uncapped_row_ptr, cutoff_squared_scalar, validate_empty_pbc_cells

    wp = require_warp()
    if positions.device.type != "cuda" or positions.dtype not in (torch.float32, torch.float64):
        raise ValueError("Warp top-k requires CUDA float32 or float64 positions")
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Warp top-k requires a positive cutoff")
    n, device, dtype = positions.shape[0], positions.device, positions.dtype
    if n == 0:
        if pbc is None or pbc is not False:
            validate_empty_pbc_cells(cell, True if pbc is None else pbc)
        return _empty_uncapped(device, write_coo, return_offsets)

    desc = lambda t, w=None: _wp_descriptor(wp, t, w)  # noqa: E731
    cutoff2 = cutoff_squared_scalar(cutoff, dtype)
    with torch.cuda.device(device):
        stream, periodic_images, open_axes, _, _, _, _, _, arrays = _prepare_grid_state(
            wp,
            positions,
            cell,
            pbc,
            batch,
            cutoff,
            bin_width=bin_width,
            num_graphs=None,
            validate=True,
            zero_sync=False,
            uncapped=True,
            known_pbc_state=known_pbc_state,
        )
        full_pbc = periodic_images and not open_axes
        counts = torch.empty(n, device=device, dtype=torch.long)
        extra = [cutoff, cutoff2, desc(counts), None, None, None, None, None]
        wp.launch(
            _uncapped_csr_kernel(dtype, periodic_images, full_pbc, is_fill=False, write_coo=False),
            dim=n,
            inputs=[desc(t, w) if t is not None else None for t, w in arrays] + extra,
            stream=stream,
            block_dim=128,
        )
        row_ptr, total_edges = checked_uncapped_row_ptr(
            counts, has_offsets=periodic_images or return_offsets, max_edges=torch.iinfo(torch.int32).max
        )
        if total_edges == 0:
            return _empty_uncapped(device, write_coo, return_offsets, row_ptr)
        return _run_uncapped_fill_pass(
            wp,
            stream,
            dtype,
            device,
            n,
            periodic_images,
            full_pbc,
            arrays,
            cutoff,
            cutoff2,
            row_ptr,
            total_edges,
            write_coo=write_coo,
            return_offsets=return_offsets,
        )


@torch.no_grad()
def grid_uncapped_neighbors(
    positions: Tensor, cell: Tensor | None, pbc: Tensor | bool | None, batch: Tensor, cutoff: float, **kw
):
    """Return all incoming edges inside cutoff via two-pass uncapped Warp grid."""
    return _grid_uncapped(positions, cell, pbc, batch, cutoff, write_coo=True, **kw)


@torch.no_grad()
def grid_uncapped_csr(
    positions: Tensor, cell: Tensor | None, pbc: Tensor | bool | None, batch: Tensor, cutoff: float, **kw
):
    """Return all incoming neighbors in CSR format via two-pass uncapped Warp grid."""
    return _grid_uncapped(positions, cell, pbc, batch, cutoff, write_coo=False, **kw)
