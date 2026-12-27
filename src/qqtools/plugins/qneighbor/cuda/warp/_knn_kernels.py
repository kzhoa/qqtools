"""Cooperative shared-memory CUDA OBC kNN kernels for Warp (FP32 & FP64)."""

import torch
import warp as wp

from .._knn import BLOCK, SUPER


@wp.func_native("return __float_as_uint(distance2);")
def _float_bits(distance2: float) -> wp.uint32: ...


@wp.func_native("return __uint_as_float(bits);")
def _bits_to_float(bits: wp.uint32) -> float: ...


@wp.func_native("__syncthreads();")
def _sync(): ...


@wp.func
def _pack_fp32(d2: float, src: int) -> wp.uint64:
    return (wp.uint64(_float_bits(d2)) << wp.uint64(32)) | wp.uint64(src)


@wp.func
def _key_d2(key: wp.uint64) -> float:
    return _bits_to_float(wp.uint32(key >> wp.uint64(32)))


@wp.func
def _larger(a: wp.float64, i: int, b: wp.float64, j: int):
    return a > b or (a == b and i > j)


@wp.func
def _box_dist2_f32(point: wp.vec3f, boxes: wp.array2d(dtype=wp.float32), b: int) -> float:
    gx = wp.max(wp.float32(0.0), wp.max(boxes[b, 0] - point[0], point[0] - boxes[b, 3]))
    gy = wp.max(wp.float32(0.0), wp.max(boxes[b, 1] - point[1], point[1] - boxes[b, 4]))
    gz = wp.max(wp.float32(0.0), wp.max(boxes[b, 2] - point[2], point[2] - boxes[b, 5]))
    return gx * gx + gy * gy + gz * gz


@wp.func
def _box_dist2_f64(point: wp.vec3d, boxes: wp.array2d(dtype=wp.float64), b: int) -> wp.float64:
    gx = wp.max(wp.float64(0.0), wp.max(boxes[b, 0] - point[0], point[0] - boxes[b, 3]))
    gy = wp.max(wp.float64(0.0), wp.max(boxes[b, 1] - point[1], point[1] - boxes[b, 4]))
    gz = wp.max(wp.float64(0.0), wp.max(boxes[b, 2] - point[2], point[2] - boxes[b, 5]))
    return gx * gx + gy * gy + gz * gz


@wp.kernel(enable_backward=False)
def _small_fp32(
    pos: wp.array(dtype=wp.vec3f),
    order: wp.array(dtype=wp.int64),
    start: wp.array(dtype=int),
    end: wp.array(dtype=int),
    out: wp.array2d(dtype=int),
    counts: wp.array(dtype=int),
    fill_value: int,
):
    t, lane = wp.tid()
    lo = start[t]
    hi = end[t]
    dst = int(order[t])
    k = out.shape[1]
    size = wp.min(k, hi - lo - 1)
    if lane == 0:
        counts[dst] = size
    src = lo + lane
    key = wp.uint64(0xFFFFFFFFFFFFFFFF)
    orig = fill_value
    if src < hi and src != t:
        delta = pos[t] - pos[src]
        orig = int(order[src])
        key = _pack_fp32(wp.dot(delta, delta), orig)
    keys = wp.tile(key)
    vals = wp.tile(orig)
    wp.tile_sort(keys, vals)
    best_src = wp.untile(vals)
    if lane < size:
        out[dst, lane] = best_src
    col = lane
    while col < k:
        if col >= size:
            out[dst, col] = fill_value
        col += wp.block_dim()


@wp.kernel(enable_backward=False)
def _small_fp64(
    pos: wp.array(dtype=wp.vec3d),
    order: wp.array(dtype=wp.int64),
    start: wp.array(dtype=int),
    end: wp.array(dtype=int),
    out: wp.array2d(dtype=int),
    counts: wp.array(dtype=int),
    fill_value: int,
):
    t, lane = wp.tid()
    lo = start[t]
    hi = end[t]
    dst = int(order[t])
    k = out.shape[1]
    n_g = hi - lo
    size = wp.min(k, n_g - 1)
    if lane == 0:
        counts[dst] = size
    s_d = wp.tile_zeros(shape=(64,), dtype=wp.float64, storage="shared")
    s_id = wp.tile_zeros(shape=(64,), dtype=wp.int32, storage="shared")
    src = lo + lane
    valid = src < hi and src != t
    d_self = wp.float64(wp.inf)
    orig = int(-1)
    if valid:
        delta = pos[t] - pos[src]
        d_self = wp.dot(delta, delta)
        orig = int(order[src])
    s_d[lane] = d_self
    s_id[lane] = orig
    if valid:
        rank = int(0)
        for j in range(n_g):
            if lo + j != t and _larger(d_self, orig, s_d[j], s_id[j]):
                rank += 1
        if rank < size:
            out[dst, rank] = orig
    col = lane
    while col < k:
        if col >= size:
            out[dst, col] = fill_value
        col += 64


@wp.func
def _sift_up_g_u64(heap: wp.array2d(dtype=wp.uint64), t: int, at: int, key: wp.uint64):
    while at > 0:
        parent = (at - 1) >> 1
        p_key = heap[parent, t]
        if key <= p_key:
            break
        heap[at, t] = p_key
        at = parent
    heap[at, t] = key


@wp.func
def _sift_down_g_u64(heap: wp.array2d(dtype=wp.uint64), t: int, size: int, key: wp.uint64):
    root = int(0)
    while 2 * root + 1 < size:
        child = 2 * root + 1
        c_key = heap[child, t]
        if child + 1 < size:
            r_key = heap[child + 1, t]
            if r_key > c_key:
                child += 1
                c_key = r_key
        if c_key <= key:
            break
        heap[root, t] = c_key
        root = child
    heap[root, t] = key


@wp.func
def _sift_up_g_f64(
    d: wp.array2d(dtype=wp.float64), ids: wp.array2d(dtype=int), t: int, at: int, value: wp.float64, src: int
):
    while at > 0:
        parent = (at - 1) >> 1
        p_d = d[parent, t]
        p_i = ids[parent, t]
        if not _larger(value, src, p_d, p_i):
            break
        d[at, t] = p_d
        ids[at, t] = p_i
        at = parent
    d[at, t] = value
    ids[at, t] = src


@wp.func
def _sift_down_g_f64(
    d: wp.array2d(dtype=wp.float64), ids: wp.array2d(dtype=int), t: int, size: int, value: wp.float64, src: int
):
    root = int(0)
    while 2 * root + 1 < size:
        child = 2 * root + 1
        c_d = d[child, t]
        c_i = ids[child, t]
        if child + 1 < size:
            r_d = d[child + 1, t]
            r_i = ids[child + 1, t]
            if _larger(r_d, r_i, c_d, c_i):
                child += 1
                c_d = r_d
                c_i = r_i
        if not _larger(c_d, c_i, value, src):
            break
        d[root, t] = c_d
        ids[root, t] = c_i
        root = child
    d[root, t] = value
    ids[root, t] = src


@wp.kernel(enable_backward=False)
def _search_fp32(
    pos: wp.array(dtype=wp.vec3f),
    order: wp.array(dtype=wp.int64),
    start: wp.array(dtype=int),
    end: wp.array(dtype=int),
    boxes: wp.array2d(dtype=wp.float32),
    super_boxes: wp.array2d(dtype=wp.float32),
    out: wp.array2d(dtype=int),
    counts: wp.array(dtype=int),
    g_heap: wp.array2d(dtype=wp.uint64),
    fill_value: int,
):
    blk, lane = wp.tid()
    n = pos.shape[0]
    k = out.shape[1]
    t = blk * BLOCK + lane
    active = t < n

    s_pos = wp.tile_zeros(shape=(BLOCK,), dtype=wp.vec3f, storage="shared")
    s_ord = wp.tile_zeros(shape=(BLOCK,), dtype=wp.int32, storage="shared")

    lo = int(0)
    hi = int(0)
    dst = int(0)
    size = int(0)
    point = wp.vec3f(0.0, 0.0, 0.0)
    first_b = int(0x7FFFFFFF)
    last_b = int(-1)
    if active:
        lo = start[t]
        hi = end[t]
        dst = int(order[t])
        size = wp.min(k, hi - lo - 1)
        counts[dst] = size
        point = pos[t]
        if size > 0:
            first_b = lo // BLOCK
            last_b = (hi - 1) // BLOCK

    blk_first = wp.tile_min(wp.tile(first_b))[0]
    blk_last = wp.tile_max(wp.tile(last_b))[0]

    count = int(0)
    worst_key = wp.uint64(0xFFFFFFFFFFFFFFFF)
    worst_d2 = wp.float32(wp.inf)
    has_boxes = boxes.shape[0] > 0
    has_super = super_boxes.shape[0] > 0
    first_sb = first_b // SUPER
    last_sb = last_b // SUPER

    if blk_last >= blk_first:
        home_b = wp.clamp(blk, blk_first, blk_last)
        if has_super:
            s_first = blk_first // SUPER
            s_last = blk_last // SUPER
            home_s = wp.clamp(home_b // SUPER, s_first, s_last)
            max_sd = wp.max(home_s - s_first, s_last - home_s)
            for sd in range(max_sd + 1):
                for sdir in range(2):
                    if sd == 0 and sdir == 1:
                        continue
                    sb = home_s + sd if sdir == 0 else home_s - sd
                    if sb < s_first or sb > s_last:
                        continue
                    need_s = int(0)
                    if active and size > 0 and sb >= first_sb and sb <= last_sb:
                        if count < size or _box_dist2_f32(point, super_boxes, sb) <= worst_d2:
                            need_s = 1
                    if wp.tile_max(wp.tile(need_s))[0] == 0:
                        continue
                    b_lo = wp.max(blk_first, sb * SUPER)
                    b_hi = wp.min(blk_last, sb * SUPER + SUPER - 1)
                    b_home = wp.clamp(home_b, b_lo, b_hi)
                    max_bd = wp.max(b_home - b_lo, b_hi - b_home)
                    for bd in range(max_bd + 1):
                        for bdir in range(2):
                            if bd == 0 and bdir == 1:
                                continue
                            b = b_home + bd if bdir == 0 else b_home - bd
                            if b < b_lo or b > b_hi:
                                continue
                            need_b = int(0)
                            if active and size > 0 and b >= first_b and b <= last_b:
                                if count < size or _box_dist2_f32(point, boxes, b) <= worst_d2:
                                    need_b = 1
                            if wp.tile_max(wp.tile(need_b))[0] == 0:
                                continue
                            load_idx = b * BLOCK + lane
                            p_load = wp.vec3f(0.0, 0.0, 0.0)
                            o_load = int(0)
                            if load_idx < n:
                                p_load = pos[load_idx]
                                o_load = int(order[load_idx])
                            s_pos[lane] = p_load
                            s_ord[lane] = o_load
                            if need_b != 0:
                                j_lo = wp.max(0, lo - b * BLOCK)
                                j_hi = wp.min(BLOCK, hi - b * BLOCK)
                                for j in range(j_lo, j_hi):
                                    src = b * BLOCK + j
                                    if src != t:
                                        delta = point - s_pos[j]
                                        d2 = wp.dot(delta, delta)
                                        if count < size:
                                            _sift_up_g_u64(g_heap, t, count, _pack_fp32(d2, s_ord[j]))
                                            count += 1
                                            if count == size:
                                                worst_key = g_heap[0, t]
                                                worst_d2 = _key_d2(worst_key)
                                        elif d2 <= worst_d2:
                                            key = _pack_fp32(d2, s_ord[j])
                                            if key < worst_key:
                                                _sift_down_g_u64(g_heap, t, size, key)
                                                worst_key = g_heap[0, t]
                                                worst_d2 = _key_d2(worst_key)
                            _sync()
        else:
            max_bd = wp.max(home_b - blk_first, blk_last - home_b)
            for bd in range(max_bd + 1):
                for bdir in range(2):
                    if bd == 0 and bdir == 1:
                        continue
                    b = home_b + bd if bdir == 0 else home_b - bd
                    if b < blk_first or b > blk_last:
                        continue
                    need_b = int(0)
                    if active and size > 0 and b >= first_b and b <= last_b:
                        if not has_boxes or count < size or _box_dist2_f32(point, boxes, b) <= worst_d2:
                            need_b = 1
                    if wp.tile_max(wp.tile(need_b))[0] == 0:
                        continue
                    load_idx = b * BLOCK + lane
                    p_load = wp.vec3f(0.0, 0.0, 0.0)
                    o_load = int(0)
                    if load_idx < n:
                        p_load = pos[load_idx]
                        o_load = int(order[load_idx])
                    s_pos[lane] = p_load
                    s_ord[lane] = o_load
                    if need_b != 0:
                        j_lo = wp.max(0, lo - b * BLOCK)
                        j_hi = wp.min(BLOCK, hi - b * BLOCK)
                        for j in range(j_lo, j_hi):
                            src = b * BLOCK + j
                            if src != t:
                                delta = point - s_pos[j]
                                d2 = wp.dot(delta, delta)
                                if count < size:
                                    _sift_up_g_u64(g_heap, t, count, _pack_fp32(d2, s_ord[j]))
                                    count += 1
                                    if count == size:
                                        worst_key = g_heap[0, t]
                                        worst_d2 = _key_d2(worst_key)
                                elif d2 <= worst_d2:
                                    key = _pack_fp32(d2, s_ord[j])
                                    if key < worst_key:
                                        _sift_down_g_u64(g_heap, t, size, key)
                                        worst_key = g_heap[0, t]
                                        worst_d2 = _key_d2(worst_key)
                    _sync()

    if active:
        for i in range(size):
            last = size - 1 - i
            out[dst, last] = int(g_heap[0, t] & wp.uint64(0xFFFFFFFF))
            if last > 0:
                _sift_down_g_u64(g_heap, t, last, g_heap[last, t])
        for col in range(size, k):
            out[dst, col] = fill_value


@wp.kernel(enable_backward=False)
def _search_fp64(
    pos: wp.array(dtype=wp.vec3d),
    order: wp.array(dtype=wp.int64),
    start: wp.array(dtype=int),
    end: wp.array(dtype=int),
    boxes: wp.array2d(dtype=wp.float64),
    super_boxes: wp.array2d(dtype=wp.float64),
    out: wp.array2d(dtype=int),
    counts: wp.array(dtype=int),
    g_d: wp.array2d(dtype=wp.float64),
    g_ids: wp.array2d(dtype=int),
    fill_value: int,
):
    blk, lane = wp.tid()
    n = pos.shape[0]
    k = out.shape[1]
    t = blk * BLOCK + lane
    active = t < n

    s_pos = wp.tile_zeros(shape=(BLOCK,), dtype=wp.vec3d, storage="shared")
    s_ord = wp.tile_zeros(shape=(BLOCK,), dtype=wp.int32, storage="shared")

    lo = int(0)
    hi = int(0)
    dst = int(0)
    size = int(0)
    point = wp.vec3d(0.0, 0.0, 0.0)
    first_b = int(0x7FFFFFFF)
    last_b = int(-1)
    if active:
        lo = start[t]
        hi = end[t]
        dst = int(order[t])
        size = wp.min(k, hi - lo - 1)
        counts[dst] = size
        point = pos[t]
        if size > 0:
            first_b = lo // BLOCK
            last_b = (hi - 1) // BLOCK

    blk_first = wp.tile_min(wp.tile(first_b))[0]
    blk_last = wp.tile_max(wp.tile(last_b))[0]

    count = int(0)
    worst_d = wp.float64(wp.inf)
    worst_id = int(-1)
    has_boxes = boxes.shape[0] > 0
    has_super = super_boxes.shape[0] > 0
    first_sb = first_b // SUPER
    last_sb = last_b // SUPER

    if blk_last >= blk_first:
        home_b = wp.clamp(blk, blk_first, blk_last)
        if has_super:
            s_first = blk_first // SUPER
            s_last = blk_last // SUPER
            home_s = wp.clamp(home_b // SUPER, s_first, s_last)
            max_sd = wp.max(home_s - s_first, s_last - home_s)
            for sd in range(max_sd + 1):
                for sdir in range(2):
                    if sd == 0 and sdir == 1:
                        continue
                    sb = home_s + sd if sdir == 0 else home_s - sd
                    if sb < s_first or sb > s_last:
                        continue
                    need_s = int(0)
                    if active and size > 0 and sb >= first_sb and sb <= last_sb:
                        if count < size or _box_dist2_f64(point, super_boxes, sb) <= worst_d:
                            need_s = 1
                    if wp.tile_max(wp.tile(need_s))[0] == 0:
                        continue
                    b_lo = wp.max(blk_first, sb * SUPER)
                    b_hi = wp.min(blk_last, sb * SUPER + SUPER - 1)
                    b_home = wp.clamp(home_b, b_lo, b_hi)
                    max_bd = wp.max(b_home - b_lo, b_hi - b_home)
                    for bd in range(max_bd + 1):
                        for bdir in range(2):
                            if bd == 0 and bdir == 1:
                                continue
                            b = b_home + bd if bdir == 0 else b_home - bd
                            if b < b_lo or b > b_hi:
                                continue
                            need_b = int(0)
                            if active and size > 0 and b >= first_b and b <= last_b:
                                if count < size or _box_dist2_f64(point, boxes, b) <= worst_d:
                                    need_b = 1
                            if wp.tile_max(wp.tile(need_b))[0] == 0:
                                continue
                            load_idx = b * BLOCK + lane
                            p_load = wp.vec3d(0.0, 0.0, 0.0)
                            o_load = int(0)
                            if load_idx < n:
                                p_load = pos[load_idx]
                                o_load = int(order[load_idx])
                            s_pos[lane] = p_load
                            s_ord[lane] = o_load
                            if need_b != 0:
                                j_lo = wp.max(0, lo - b * BLOCK)
                                j_hi = wp.min(BLOCK, hi - b * BLOCK)
                                for j in range(j_lo, j_hi):
                                    src = b * BLOCK + j
                                    if src != t:
                                        delta = point - s_pos[j]
                                        value = wp.dot(delta, delta)
                                        if count < size:
                                            _sift_up_g_f64(g_d, g_ids, t, count, value, s_ord[j])
                                            count += 1
                                            if count == size:
                                                worst_d = g_d[0, t]
                                                worst_id = g_ids[0, t]
                                        elif value <= worst_d:
                                            orig = s_ord[j]
                                            if _larger(worst_d, worst_id, value, orig):
                                                _sift_down_g_f64(g_d, g_ids, t, size, value, orig)
                                                worst_d = g_d[0, t]
                                                worst_id = g_ids[0, t]
                            _sync()
        else:
            max_bd = wp.max(home_b - blk_first, blk_last - home_b)
            for bd in range(max_bd + 1):
                for bdir in range(2):
                    if bd == 0 and bdir == 1:
                        continue
                    b = home_b + bd if bdir == 0 else home_b - bd
                    if b < blk_first or b > blk_last:
                        continue
                    need_b = int(0)
                    if active and size > 0 and b >= first_b and b <= last_b:
                        if not has_boxes or count < size or _box_dist2_f64(point, boxes, b) <= worst_d:
                            need_b = 1
                    if wp.tile_max(wp.tile(need_b))[0] == 0:
                        continue
                    load_idx = b * BLOCK + lane
                    p_load = wp.vec3d(0.0, 0.0, 0.0)
                    o_load = int(0)
                    if load_idx < n:
                        p_load = pos[load_idx]
                        o_load = int(order[load_idx])
                    s_pos[lane] = p_load
                    s_ord[lane] = o_load
                    if need_b != 0:
                        j_lo = wp.max(0, lo - b * BLOCK)
                        j_hi = wp.min(BLOCK, hi - b * BLOCK)
                        for j in range(j_lo, j_hi):
                            src = b * BLOCK + j
                            if src != t:
                                delta = point - s_pos[j]
                                value = wp.dot(delta, delta)
                                if count < size:
                                    _sift_up_g_f64(g_d, g_ids, t, count, value, s_ord[j])
                                    count += 1
                                    if count == size:
                                        worst_d = g_d[0, t]
                                        worst_id = g_ids[0, t]
                                elif value <= worst_d:
                                    orig = s_ord[j]
                                    if _larger(worst_d, worst_id, value, orig):
                                        _sift_down_g_f64(g_d, g_ids, t, size, value, orig)
                                        worst_d = g_d[0, t]
                                        worst_id = g_ids[0, t]
                    _sync()

    if active:
        for i in range(size):
            last = size - 1 - i
            out[dst, last] = g_ids[0, t]
            if last > 0:
                _sift_down_g_f64(g_d, g_ids, t, last, g_d[last, t], g_ids[last, t])
        for col in range(size, k):
            out[dst, col] = fill_value


@wp.kernel(enable_backward=False)
def _pack_counts(
    slots: wp.array2d(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
    ends: wp.array(dtype=wp.int32),
    edges: wp.array2d(dtype=wp.int64),
):
    dst, rank = wp.tid()
    if rank < counts[dst]:
        start = int(0)
        if dst > 0:
            start = ends[dst - 1]
        edges[0, start + rank] = wp.int64(slots[dst, rank])
        edges[1, start + rank] = wp.int64(dst)


def launch(pos, order, start, end, indices, counts, maximum, boxes, super_boxes, fill_value):
    wp.init()
    n = len(pos)
    k = indices.shape[1]
    stream = wp.stream_from_torch(torch.cuda.current_stream(pos.device))

    if pos.dtype == torch.float32:
        if maximum <= 256:
            block_dim = max(64, 1 << (maximum - 1).bit_length())
            wp.launch(
                _small_fp32,
                dim=(n, block_dim),
                block_dim=block_dim,
                inputs=[
                    wp.from_torch(pos, dtype=wp.vec3f, return_ctype=True),
                    *[wp.from_torch(x, return_ctype=True) for x in (order, start, end, indices, counts)],
                    fill_value,
                ],
                stream=stream,
            )
            return
        if boxes is None:
            boxes = pos.new_empty((0, 6))
        if super_boxes is None:
            super_boxes = pos.new_empty((0, 6))
        g_heap_t = torch.empty((k, n), dtype=torch.int64, device=pos.device)
        n_blocks = (n + BLOCK - 1) // BLOCK
        wp.launch(
            _search_fp32,
            dim=(n_blocks, BLOCK),
            block_dim=BLOCK,
            inputs=[
                wp.from_torch(pos, dtype=wp.vec3f, return_ctype=True),
                *[
                    wp.from_torch(x, return_ctype=True)
                    for x in (order, start, end, boxes, super_boxes, indices, counts)
                ],
                wp.from_torch(g_heap_t, dtype=wp.uint64, return_ctype=True),
                fill_value,
            ],
            stream=stream,
        )
        return

    if maximum <= 64:
        wp.launch(
            _small_fp64,
            dim=(n, 64),
            block_dim=64,
            inputs=[
                wp.from_torch(pos, dtype=wp.vec3d, return_ctype=True),
                *[wp.from_torch(x, return_ctype=True) for x in (order, start, end, indices, counts)],
                fill_value,
            ],
            stream=stream,
        )
        return
    if boxes is None:
        boxes = pos.new_empty((0, 6))
    if super_boxes is None:
        super_boxes = pos.new_empty((0, 6))
    distances = pos.new_empty((k, n))
    sources = indices.new_empty((k, n))
    n_blocks = (n + BLOCK - 1) // BLOCK
    wp.launch(
        _search_fp64,
        dim=(n_blocks, BLOCK),
        block_dim=BLOCK,
        inputs=[
            wp.from_torch(pos, dtype=wp.vec3d, return_ctype=True),
            *[
                wp.from_torch(x, return_ctype=True)
                for x in (order, start, end, boxes, super_boxes, indices, counts, distances, sources)
            ],
            fill_value,
        ],
        stream=stream,
    )


@wp.kernel(enable_backward=False)
def _image_distances(
    delta: wp.array(dtype=wp.vec3d),
    center: wp.array2d(dtype=wp.int64),
    images: wp.array2d(dtype=wp.int64),
    cell: wp.array2d(dtype=wp.float64),
    out: wp.array(dtype=wp.float64),
    nsources: int,
    first_target: int,
    first_source: int,
):
    slot = wp.tid()
    pair = slot // images.shape[0]
    image = slot % images.shape[0]
    if pair // nsources + first_target == pair % nsources + first_source and image == images.shape[0] // 2:
        out[slot] = wp.float64(wp.inf)
        return
    point = delta[pair]
    d2 = wp.float64(0.0)
    for axis in range(3):
        shift = wp.float64(0.0)
        for i in range(3):
            shift += wp.float64(center[pair, i] + images[image, i]) * cell[i, axis]
        value = point[axis] + shift
        d2 += value * value
    out[slot] = d2


def image_distances(delta, center, images, cell, first_target, first_source):
    wp.init()
    result = delta.new_empty((len(delta), delta.shape[1] * len(images)))
    wp.launch(
        _image_distances,
        dim=result.numel(),
        inputs=[
            wp.from_torch(delta.view(-1, 3), dtype=wp.vec3d, return_ctype=True),
            *[wp.from_torch(x, return_ctype=True) for x in (center.view(-1, 3), images, cell, result.view(-1))],
            delta.shape[1],
            first_target,
            first_source,
        ],
        stream=wp.stream_from_torch(torch.cuda.current_stream(delta.device)),
    )
    return result
