"""CUDA kernels for bin assignment, spatial reordering, and edge compaction."""

from functools import lru_cache

import torch
import warp as wp


@lru_cache(maxsize=2)
def assign_kernel(dtype):
    scalar = wp.float64 if dtype == torch.float64 else wp.float32
    vec = wp.types.vector(length=3, dtype=scalar)

    @wp.kernel(enable_backward=False)
    def assign(
        frac: wp.array(dtype=vec),
        batch: wp.array(dtype=wp.int32),
        origin: wp.array(dtype=vec),
        widths: wp.array(dtype=vec),
        shape: wp.array(dtype=wp.vec3i),
        offsets: wp.array(dtype=wp.int32),
        atom_bin: wp.array(dtype=wp.vec3i),
        keys: wp.array(dtype=wp.int32),
        bin_counts: wp.array(dtype=wp.int32),
    ):
        t = wp.tid()
        g = batch[t]
        dims = shape[g]
        coord = frac[t] - origin[g]
        w = widths[g]
        bins = wp.vec3i(
            wp.clamp(int(wp.floor(coord[0] / w[0])), 0, dims[0] - 1),
            wp.clamp(int(wp.floor(coord[1] / w[1])), 0, dims[1] - 1),
            wp.clamp(int(wp.floor(coord[2] / w[2])), 0, dims[2] - 1),
        )
        atom_bin[t] = bins
        key = offsets[g] + (bins[0] * dims[1] + bins[1]) * dims[2] + bins[2]
        keys[t] = key
        wp.atomic_add(bin_counts, key, 1)

    return assign


@lru_cache(maxsize=4)
def gather_sorted_kernel(dtype, periodic_images: bool):
    scalar = wp.float64 if dtype == torch.float64 else wp.float32
    vec = wp.types.vector(length=3, dtype=scalar)

    @wp.kernel(enable_backward=False)
    def gather_sorted(
        order: wp.array(dtype=wp.int32),
        pos: wp.array(dtype=vec),
        frac: wp.array(dtype=vec),
        wraps: wp.array(dtype=wp.vec3i),
        batch: wp.array(dtype=wp.int32),
        atom_bin: wp.array(dtype=wp.vec3i),
        s_pos: wp.array(dtype=vec),
        s_frac: wp.array(dtype=vec),
        s_wraps: wp.array(dtype=wp.vec3i),
        s_batch: wp.array(dtype=wp.int32),
        s_bin: wp.array(dtype=wp.vec3i),
        inv_order: wp.array(dtype=wp.int32),
    ):
        tid = wp.tid()
        orig = order[tid]
        inv_order[orig] = tid
        s_pos[tid] = pos[orig]
        if wp.static(periodic_images):
            s_frac[tid] = frac[orig]
            s_wraps[tid] = wraps[orig]
        s_batch[tid] = batch[orig]
        s_bin[tid] = atom_bin[orig]

    return gather_sorted


@wp.kernel(enable_backward=False)
def pack_pbc_img(
    ends: wp.array(dtype=wp.int64),
    counts: wp.array(dtype=wp.int32),
    inv_order: wp.array(dtype=wp.int32),
    wraps: wp.array(dtype=wp.vec3i),
    indices: wp.array2d(dtype=wp.int32),
    img_codes: wp.array2d(dtype=wp.int32),
    edges: wp.array2d(dtype=wp.int64),
    out_shifts: wp.array(dtype=wp.vec3l),
):
    target, slot = wp.tid()
    c = counts[target]
    if slot < c:
        tid = inv_order[target]
        dst = ends[target] - wp.int64(c) + wp.int64(slot)
        src = indices[slot, tid]
        edges[0, dst] = wp.int64(src)
        edges[1, dst] = wp.int64(target)
        code = img_codes[slot, tid]
        ix = 512 - ((code >> 20) & 1023)
        iy = 512 - ((code >> 10) & 1023)
        iz = 512 - (code & 1023)
        ws = wraps[src]
        wt = wraps[target]
        out_shifts[dst] = wp.vec3l(
            wp.int64(ws[0] - wt[0] - ix),
            wp.int64(ws[1] - wt[1] - iy),
            wp.int64(ws[2] - wt[2] - iz),
        )


@wp.kernel(enable_backward=False)
def pack_pbc_vec3i(
    ends: wp.array(dtype=wp.int64),
    counts: wp.array(dtype=wp.int32),
    inv_order: wp.array(dtype=wp.int32),
    indices: wp.array2d(dtype=wp.int32),
    shifts: wp.array2d(dtype=wp.vec3i),
    edges: wp.array2d(dtype=wp.int64),
    out_shifts: wp.array(dtype=wp.vec3l),
):
    target, slot = wp.tid()
    c = counts[target]
    if slot < c:
        tid = inv_order[target]
        dst = ends[target] - wp.int64(c) + wp.int64(slot)
        edges[0, dst] = wp.int64(indices[slot, tid])
        edges[1, dst] = wp.int64(target)
        s = shifts[slot, tid]
        out_shifts[dst] = wp.vec3l(wp.int64(s[0]), wp.int64(s[1]), wp.int64(s[2]))


@wp.func
def hash_cell(g: int, bx: int, by: int, bz: int, table_mask: int) -> int:
    h = (
        (wp.uint32(g) * wp.uint32(73856093))
        ^ (wp.uint32(bx) * wp.uint32(19349663))
        ^ (wp.uint32(by) * wp.uint32(83492791))
        ^ (wp.uint32(bz) * wp.uint32(224682251))
    )
    return wp.int32(h & wp.uint32(table_mask))


@lru_cache(maxsize=2)
def hash_assign_kernel(dtype):
    scalar = wp.float64 if dtype == torch.float64 else wp.float32
    vec = wp.types.vector(length=3, dtype=scalar)

    @wp.kernel(enable_backward=False)
    def hash_assign(
        frac: wp.array(dtype=vec),
        batch: wp.array(dtype=wp.int32),
        origin: wp.array(dtype=vec),
        widths: wp.array(dtype=vec),
        shape: wp.array(dtype=wp.vec3i),
        table_mask: int,
        atom_bin: wp.array(dtype=wp.vec3i),
        keys: wp.array(dtype=wp.int32),
        bucket_counts: wp.array(dtype=wp.int32),
    ):
        t = wp.tid()
        g = batch[t]
        dims = shape[g]
        coord = frac[t] - origin[g]
        w = widths[g]
        bins = wp.vec3i(
            wp.clamp(int(wp.floor(coord[0] / w[0])), 0, dims[0] - 1),
            wp.clamp(int(wp.floor(coord[1] / w[1])), 0, dims[1] - 1),
            wp.clamp(int(wp.floor(coord[2] / w[2])), 0, dims[2] - 1),
        )
        atom_bin[t] = bins
        key = hash_cell(g, bins[0], bins[1], bins[2], table_mask)
        keys[t] = key
        wp.atomic_add(bucket_counts, key, 1)

    return hash_assign


@wp.kernel(enable_backward=False)
def scatter_matrix_pbc_img(
    counts: wp.array(dtype=wp.int32),
    inv_order: wp.array(dtype=wp.int32),
    wraps: wp.array(dtype=wp.vec3i),
    indices: wp.array2d(dtype=wp.int32),
    img_codes: wp.array2d(dtype=wp.int32),
    fill_value: int,
    out_idx: wp.array2d(dtype=wp.int32),
    out_shifts: wp.array2d(dtype=wp.vec3i),
):
    target, slot = wp.tid()
    c = counts[target]
    if slot < c:
        tid = inv_order[target]
        src = indices[slot, tid]
        out_idx[target, slot] = src
        code = img_codes[slot, tid]
        ix = 512 - ((code >> 20) & 1023)
        iy = 512 - ((code >> 10) & 1023)
        iz = 512 - (code & 1023)
        ws = wraps[src]
        wt = wraps[target]
        out_shifts[target, slot] = wp.vec3i(ws[0] - wt[0] - ix, ws[1] - wt[1] - iy, ws[2] - wt[2] - iz)
    else:
        out_idx[target, slot] = fill_value
        out_shifts[target, slot] = wp.vec3i(0, 0, 0)


@wp.kernel(enable_backward=False)
def scatter_matrix_pbc_vec3i(
    counts: wp.array(dtype=wp.int32),
    inv_order: wp.array(dtype=wp.int32),
    indices: wp.array2d(dtype=wp.int32),
    shifts: wp.array2d(dtype=wp.vec3i),
    fill_value: int,
    out_idx: wp.array2d(dtype=wp.int32),
    out_shifts: wp.array2d(dtype=wp.vec3i),
):
    target, slot = wp.tid()
    c = counts[target]
    if slot < c:
        tid = inv_order[target]
        out_idx[target, slot] = indices[slot, tid]
        out_shifts[target, slot] = shifts[slot, tid]
    else:
        out_idx[target, slot] = fill_value
        out_shifts[target, slot] = wp.vec3i(0, 0, 0)


@wp.kernel(enable_backward=False)
def scatter_matrix_obc(
    counts: wp.array(dtype=wp.int32),
    inv_order: wp.array(dtype=wp.int32),
    indices: wp.array2d(dtype=wp.int32),
    fill_value: int,
    out_idx: wp.array2d(dtype=wp.int32),
):
    target, slot = wp.tid()
    c = counts[target]
    if slot < c:
        tid = inv_order[target]
        out_idx[target, slot] = indices[slot, tid]
    else:
        out_idx[target, slot] = fill_value


@wp.kernel(enable_backward=False)
def pack_obc(
    ends: wp.array(dtype=wp.int64),
    counts: wp.array(dtype=wp.int32),
    inv_order: wp.array(dtype=wp.int32),
    indices: wp.array2d(dtype=wp.int32),
    edges: wp.array2d(dtype=wp.int64),
):
    target, slot = wp.tid()
    c = counts[target]
    if slot < c:
        tid = inv_order[target]
        dst = ends[target] - wp.int64(c) + wp.int64(slot)
        edges[0, dst] = wp.int64(indices[slot, tid])
        edges[1, dst] = wp.int64(target)


@wp.kernel(enable_backward=False)
def pack_csr_pbc_img(
    row_ptr: wp.array(dtype=wp.int64),
    counts: wp.array(dtype=wp.int32),
    inv_order: wp.array(dtype=wp.int32),
    wraps: wp.array(dtype=wp.vec3i),
    indices: wp.array2d(dtype=wp.int32),
    img_codes: wp.array2d(dtype=wp.int32),
    edge_src: wp.array(dtype=wp.int64),
    out_shifts: wp.array(dtype=wp.vec3l),
):
    target, slot = wp.tid()
    c = counts[target]
    if slot < c:
        tid = inv_order[target]
        dst = row_ptr[target] + wp.int64(slot)
        src = indices[slot, tid]
        edge_src[dst] = wp.int64(src)
        code = img_codes[slot, tid]
        ix = 512 - ((code >> 20) & 1023)
        iy = 512 - ((code >> 10) & 1023)
        iz = 512 - (code & 1023)
        ws = wraps[src]
        wt = wraps[target]
        out_shifts[dst] = wp.vec3l(
            wp.int64(ws[0] - wt[0] - ix),
            wp.int64(ws[1] - wt[1] - iy),
            wp.int64(ws[2] - wt[2] - iz),
        )


@wp.kernel(enable_backward=False)
def pack_csr_pbc_vec3i(
    row_ptr: wp.array(dtype=wp.int64),
    counts: wp.array(dtype=wp.int32),
    inv_order: wp.array(dtype=wp.int32),
    indices: wp.array2d(dtype=wp.int32),
    shifts: wp.array2d(dtype=wp.vec3i),
    edge_src: wp.array(dtype=wp.int64),
    out_shifts: wp.array(dtype=wp.vec3l),
):
    target, slot = wp.tid()
    c = counts[target]
    if slot < c:
        tid = inv_order[target]
        dst = row_ptr[target] + wp.int64(slot)
        edge_src[dst] = wp.int64(indices[slot, tid])
        s = shifts[slot, tid]
        out_shifts[dst] = wp.vec3l(wp.int64(s[0]), wp.int64(s[1]), wp.int64(s[2]))


@wp.kernel(enable_backward=False)
def pack_csr_obc(
    row_ptr: wp.array(dtype=wp.int64),
    counts: wp.array(dtype=wp.int32),
    inv_order: wp.array(dtype=wp.int32),
    indices: wp.array2d(dtype=wp.int32),
    edge_src: wp.array(dtype=wp.int64),
):
    target, slot = wp.tid()
    c = counts[target]
    if slot < c:
        tid = inv_order[target]
        dst = row_ptr[target] + wp.int64(slot)
        edge_src[dst] = wp.int64(indices[slot, tid])
