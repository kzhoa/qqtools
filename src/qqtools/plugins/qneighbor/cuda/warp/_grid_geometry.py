"""Fused analytical 3x3 cell inverse, heights, fractional coordinates, and validation."""

from functools import lru_cache

import torch
import warp as wp

# Match the separately rounded products of the PyTorch fractional-coordinate sum.
wp.set_module_options({"fuse_fp": False})


@lru_cache(maxsize=2)
def cell_inverse_kernel(dtype):
    scalar = wp.float64 if dtype == torch.float64 else wp.float32
    vec = wp.types.vector(length=3, dtype=scalar)
    mat = wp.types.matrix(shape=(3, 3), dtype=scalar)

    @wp.kernel(enable_backward=False)
    def invert_cells(
        cells: wp.array(dtype=mat),
        inv_t_out: wp.array(dtype=mat),
        heights: wp.array(dtype=vec),
        invalid: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        c = cells[i]
        a00 = wp.float64(c[0, 0])
        a01 = wp.float64(c[0, 1])
        a02 = wp.float64(c[0, 2])
        a10 = wp.float64(c[1, 0])
        a11 = wp.float64(c[1, 1])
        a12 = wp.float64(c[1, 2])
        a20 = wp.float64(c[2, 0])
        a21 = wp.float64(c[2, 1])
        a22 = wp.float64(c[2, 2])

        r00 = a11 * a22 - a12 * a21
        r01 = a12 * a20 - a10 * a22
        r02 = a10 * a21 - a11 * a20

        r10 = a21 * a02 - a22 * a01
        r11 = a22 * a00 - a20 * a02
        r12 = a20 * a01 - a21 * a00

        r20 = a01 * a12 - a02 * a11
        r21 = a02 * a10 - a00 * a12
        r22 = a00 * a11 - a01 * a10

        det = a00 * r00 + a01 * r01 + a02 * r02
        if not wp.isfinite(det) or det == wp.float64(0.0):
            wp.atomic_max(invalid, 0, 1)
            inv_t_out[i] = mat()
            heights[i] = vec(scalar(1.0), scalar(1.0), scalar(1.0))
        else:
            inv_det = wp.float64(1.0) / det
            m = mat(
                scalar(r00 * inv_det),
                scalar(r01 * inv_det),
                scalar(r02 * inv_det),
                scalar(r10 * inv_det),
                scalar(r11 * inv_det),
                scalar(r12 * inv_det),
                scalar(r20 * inv_det),
                scalar(r21 * inv_det),
                scalar(r22 * inv_det),
            )
            inv_t_out[i] = m
            h = vec()
            for axis in range(3):
                x = m[axis, 0]
                y = m[axis, 1]
                z = m[axis, 2]
                h[axis] = scalar(1.0) / wp.sqrt(x * x + y * y + z * z)
            if not wp.isfinite(h) or wp.min(h) <= scalar(0.0):
                wp.atomic_max(invalid, 0, 1)
                heights[i] = vec(scalar(1.0), scalar(1.0), scalar(1.0))
            else:
                heights[i] = h

    return invert_cells


@lru_cache(maxsize=2)
def geometry_kernel(dtype):
    scalar = wp.float64 if dtype == torch.float64 else wp.float32
    vec = wp.types.vector(length=3, dtype=scalar)
    mat = wp.types.matrix(shape=(3, 3), dtype=scalar)

    @wp.kernel(enable_backward=False)
    def prepare(
        positions: wp.array(dtype=vec),
        batch: wp.array(dtype=wp.int32),
        inverse_transpose: wp.array(dtype=mat),
        periodic: wp.array(dtype=wp.vec3i),
        mixed: int,
        frac: wp.array(dtype=vec),
        wraps: wp.array(dtype=wp.vec3i),
        occupied: wp.array(dtype=wp.int64),
        invalid: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        graph = batch[i]
        p = positions[i]
        inv = inverse_transpose[graph]
        axes = wp.vec3i(1)
        if mixed != 0:
            axes = periodic[graph]
        f = vec()
        w = wp.vec3i()
        for axis in range(3):
            x = p[0] * inv[axis, 0] + p[1] * inv[axis, 1] + p[2] * inv[axis, 2]
            if not wp.isfinite(x):
                wp.atomic_max(invalid, 0, 1)
            elif axes[axis] != 0:
                w[axis] = int(wp.floor(x))
            f[axis] = x - scalar(w[axis])
        frac[i] = f
        wraps[i] = w
        wp.atomic_add(occupied, graph, wp.int64(1))

    return prepare


@lru_cache(maxsize=2)
def cell_inverse_f64_kernel(dtype):
    scalar = wp.float64 if dtype == torch.float64 else wp.float32
    vec = wp.types.vector(length=3, dtype=scalar)
    mat = wp.types.matrix(shape=(3, 3), dtype=scalar)

    @wp.kernel(enable_backward=False)
    def invert_cells_f64(
        cells: wp.array(dtype=mat),
        inv_t_f64: wp.array(dtype=wp.mat33d),
        heights: wp.array(dtype=vec),
        invalid: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        c = cells[i]
        a00, a01, a02 = wp.float64(c[0, 0]), wp.float64(c[0, 1]), wp.float64(c[0, 2])
        a10, a11, a12 = wp.float64(c[1, 0]), wp.float64(c[1, 1]), wp.float64(c[1, 2])
        a20, a21, a22 = wp.float64(c[2, 0]), wp.float64(c[2, 1]), wp.float64(c[2, 2])

        r00 = a11 * a22 - a12 * a21
        r01 = a12 * a20 - a10 * a22
        r02 = a10 * a21 - a11 * a20
        r10 = a21 * a02 - a22 * a01
        r11 = a22 * a00 - a20 * a02
        r12 = a20 * a01 - a21 * a00
        r20 = a01 * a12 - a02 * a11
        r21 = a02 * a10 - a00 * a12
        r22 = a00 * a11 - a01 * a10

        det = a00 * r00 + a01 * r01 + a02 * r02
        if not wp.isfinite(det) or det == wp.float64(0.0):
            wp.atomic_max(invalid, 0, 1)
            inv_t_f64[i] = wp.mat33d()
            heights[i] = vec(scalar(1.0), scalar(1.0), scalar(1.0))
        else:
            inv_det = wp.float64(1.0) / det
            m = wp.mat33d(
                r00 * inv_det,
                r01 * inv_det,
                r02 * inv_det,
                r10 * inv_det,
                r11 * inv_det,
                r12 * inv_det,
                r20 * inv_det,
                r21 * inv_det,
                r22 * inv_det,
            )
            inv_t_f64[i] = m
            h = vec()
            for axis in range(3):
                x, y, z = m[axis, 0], m[axis, 1], m[axis, 2]
                h_axis = wp.float64(1.0) / wp.sqrt(x * x + y * y + z * z)
                h_s = scalar(h_axis)
                if not wp.isfinite(h_axis) or h_axis <= wp.float64(0.0) or not wp.isfinite(h_s) or h_s <= scalar(0.0):
                    wp.atomic_max(invalid, 0, 1)
                    h[axis] = scalar(1.0)
                else:
                    h[axis] = h_s
            heights[i] = h

    return invert_cells_f64


@lru_cache(maxsize=2)
def uncapped_geometry_kernel(dtype):
    scalar = wp.float64 if dtype == torch.float64 else wp.float32
    vec = wp.types.vector(length=3, dtype=scalar)

    @wp.kernel(enable_backward=False)
    def prepare_uncapped(
        positions: wp.array(dtype=vec),
        batch: wp.array(dtype=wp.int32),
        inverse_transpose_f64: wp.array(dtype=wp.mat33d),
        periodic: wp.array(dtype=wp.vec3i),
        mixed: int,
        frac: wp.array(dtype=vec),
        wraps: wp.array(dtype=wp.vec3i),
        occupied: wp.array(dtype=wp.int64),
        invalid: wp.array(dtype=wp.int32),
        overflow: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        graph = batch[i]
        p = positions[i]
        px, py, pz = wp.float64(p[0]), wp.float64(p[1]), wp.float64(p[2])
        inv = inverse_transpose_f64[graph]
        axes = wp.vec3i(1)
        if mixed != 0:
            axes = periodic[graph]
        f = vec()
        w = wp.vec3i()
        # Keep periodic windings strictly inside (-2^29, 2^29) so int32 wrap differences cannot overflow.
        max_winding = wp.float64(536870912.0)
        for axis in range(3):
            x = px * inv[axis, 0] + py * inv[axis, 1] + pz * inv[axis, 2]
            if not wp.isfinite(x):
                wp.atomic_max(invalid, 0, 1)
            elif axes[axis] != 0:
                if wp.abs(x) >= max_winding:
                    wp.atomic_max(overflow, 0, 1)
                else:
                    w_d = wp.floor(x)
                    w[axis] = int(w_d)
                    f[axis] = scalar(x - w_d)
            else:
                f[axis] = scalar(x)
        frac[i] = f
        wraps[i] = w
        wp.atomic_add(occupied, graph, wp.int64(1))

    return prepare_uncapped
