"""Bounded, device-local periodic kNN shared by CPU and CUDA backends."""

import math
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

_MAX_IMAGES = 65536
_TILE_CANDIDATES = 262144
_U64 = 0.5 * torch.finfo(torch.float64).eps
_U32 = 0.5 * torch.finfo(torch.float32).eps


class PeriodicErrorBounds(NamedTuple):
    """Per-graph, per-axis pruning error bounds linking indexing and ranking frames."""

    plane_abs: Tensor  # (G, 3) float64, physical error along each reciprocal plane normal
    plane_rel: Tensor  # (G, 3) float64, dimensionless relative error along each plane normal
    wrap_abs: Tensor  # (G, 3) float64, Cartesian error for wrapped-coordinate indexing (KDTree / Triton bins)
    box_abs: Tensor  # (G, 3) float64, Cartesian error for fractional-box indexing (Warp box_delta)
    cart_rel: Tensor  # (G, 3) float64, dimensionless relative Cartesian error


def periodic_error_bounds(
    cells_f64: Tensor,
    inv: Tensor,
    inv_norms: Tensor,
    heights_f64: Tensor,
    masks: Tensor,
    base_shift_bound: Tensor,
    max_winding: Tensor,
    max_wrapped: Tensor,
    frac_abs_max: Tensor,
    anchor_span: Tensor,
    is_wrapped_modified: Tensor,
    frac_overshoot: Tensor,
    unit_roundoff: float,
    index_roundoff: float | None = None,
) -> PeriodicErrorBounds:
    """Compute rigorous per-graph, per-axis pruning bounds across FP32/FP64 and cell scales.

    Bounds the discrepancy between indexing-space displacements (wrapped Cartesian
    or fractional box bounds) and contractual original-frame displacements
    ``fl(fl(p_t - p_s) + fl(n @ cell))``. Uses Bauer-Skeel componentwise sensitivity
    ``|C| @ |inv(C)|`` so nonperiodic or orthogonal axes do not pollute short periodic axes.
    """
    index_u = unit_roundoff if index_roundoff is None else index_roundoff
    mask_f = masks.double()
    c_abs = cells_f64.abs()
    b_abs = inv.abs()
    cond_mat = torch.bmm(c_abs, b_abs)
    eye = torch.eye(3, dtype=torch.float64, device=cells_f64.device)
    inv_res = (torch.bmm(cells_f64, inv) - eye).abs()

    # Wrapped coordinate error e_q[g, alpha] in Cartesian units.
    w_cart = torch.einsum("gc,gca->ga", max_winding * mask_f, c_abs)
    q_round = torch.where(is_wrapped_modified, max_wrapped, torch.zeros_like(max_wrapped)) * unit_roundoff
    e_q = _U64 * anchor_span + (4.0 * _U64) * w_cart + q_round

    # Fractional coordinate indexing error e_f[g, a] in lattice units.
    e_f = (
        torch.einsum("ga,gab->gb", e_q, b_abs)
        + (4.0 * _U64) * torch.einsum("ga,gab->gb", max_wrapped, b_abs)
        + torch.einsum("gc,gca->ga", frac_abs_max, inv_res)
        + (8.0 * index_u) * (frac_abs_max + mask_f)
        + frac_overshoot
    )

    # Shift-magnitude bound along periodic axes: base_shift_bound + r * inv_norm.
    active_base = mask_f * base_shift_bound

    # Scale-normalized dimensionless skew factors to avoid overflow/underflow at 1e+/-150.
    inv_scale = inv_norms.amax(dim=1, keepdim=True).clamp_min(1e-300)
    inv_norms_unit = inv_norms / inv_scale
    heights_unit = heights_f64 * inv_scale
    plane_skew = heights_unit * torch.einsum("gc,gca->ga", mask_f * inv_norms_unit, cond_mat)
    cart_skew = torch.einsum("gc,gca->ga", mask_f * inv_norms, c_abs)

    # Convert r_exact <= (r_orig + abs) / (1 - b_rel) cleanly.
    # For fl(fl(p_t - p_s) + fl(n @ C)) and squared-norm accumulation:
    # |fl(n @ C) - n @ C| <= 3*u*(|n| @ |C|), subtraction+add adds <= 2*u*|delta| + u*(|n| @ |C|),
    # and d2/sqrt adds <= 2*u*r_exact, giving total <= 4*u*r_exact + 4*u*(|n| @ |C|).
    b_rel = (4.0 * unit_roundoff) * (1.0 + cart_skew.norm(dim=1, keepdim=True))
    ampl = 1.0 / (1.0 - b_rel.clamp_max(0.5))

    plane_abs = (
        ampl * heights_f64 * (2.0 * e_f + (4.0 * unit_roundoff) * torch.einsum("gc,gca->ga", active_base, cond_mat))
    )
    plane_rel = ampl * unit_roundoff * (4.0 + 4.0 * plane_skew)

    wrap_abs = ampl * (2.0 * e_q + (4.0 * unit_roundoff) * torch.einsum("gc,gca->ga", active_base, c_abs))
    box_abs = wrap_abs + ampl * (
        2.0 * torch.einsum("ga,gab->gb", e_f, c_abs)
        + (6.0 * index_u) * torch.einsum("ga,gab->gb", frac_abs_max + mask_f, c_abs)
    )
    cart_rel = ampl * unit_roundoff * (4.0 + 5.0 * cart_skew)

    return PeriodicErrorBounds(
        plane_abs=plane_abs,
        plane_rel=plane_rel,
        wrap_abs=wrap_abs,
        box_abs=box_abs,
        cart_rel=cart_rel,
    )


def _lll_reduce(basis: np.ndarray) -> np.ndarray:
    """LLL reduction for 1-3 active lattice vectors to tighten anisotropic bounds."""
    b = basis.astype(np.float64, copy=True)
    m = len(b)
    if m <= 1:
        return b

    def gram_schmidt(mat):
        ortho = np.zeros_like(mat)
        mu = np.eye(m, dtype=np.float64)
        norms = np.zeros(m, dtype=np.float64)
        for i in range(m):
            v = mat[i].copy()
            for j in range(i):
                if norms[j] > 0.0:
                    mu[i, j] = float(np.dot(mat[i], ortho[j]) / norms[j])
                    v -= mu[i, j] * ortho[j]
            ortho[i] = v
            norms[i] = float(np.dot(v, v))
        return ortho, mu, norms

    _, mu, norms = gram_schmidt(b)
    idx = 1
    steps = 0
    while idx < m and steps < 64:
        steps += 1
        for j in range(idx - 1, -1, -1):
            if abs(mu[idx, j]) > 0.5:
                q = round(mu[idx, j])
                b[idx] -= q * b[j]
                _, mu, norms = gram_schmidt(b)
        if norms[idx] >= (0.75 - mu[idx, idx - 1] ** 2) * norms[idx - 1]:
            idx += 1
        else:
            b[[idx, idx - 1]] = b[[idx - 1, idx]]
            _, mu, norms = gram_schmidt(b)
            idx = max(idx - 1, 1)
    return b


def _geometric_mean(lengths: np.ndarray) -> float:
    """Avoid overflow or underflow of the volume for well-conditioned cells."""
    return math.exp(float(np.log(lengths).mean()))


def _self_image_bound(cell: np.ndarray, inv: np.ndarray, mask: np.ndarray, k: int) -> tuple[float, np.ndarray]:
    """Tight anisotropic upper bound from k distinct nonzero self images."""
    active = [a for a in range(3) if mask[a]]
    reduced = _lll_reduce(cell[active])
    norms = np.linalg.norm(reduced, axis=1)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0.0):
        raise ValueError("Expected a finite nonsingular cell")
    d = len(active)
    scale = _geometric_mean(norms) * ((k + 1) ** (1.0 / d)) * 0.5
    if scale <= 0.0 or not math.isfinite(scale):
        raise OverflowError("Unsupported periodic distance range")
    while True:
        radii = [int(math.floor(scale / nrm)) for nrm in norms]
        if math.prod(2 * r + 1 for r in radii) > k:
            break
        scale *= 1.5
        if not math.isfinite(scale):
            raise OverflowError("Unsupported periodic distance range")
    # Clip all axes at the largest common radius that fits the grid budget.
    # A single long axis already supplies k nonzero images at ceil(k / 2).
    budget = max(4096, 8 * k)
    if math.prod(2 * r + 1 for r in radii) > budget:
        lo, hi = 0, max(radii)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if math.prod(2 * min(r, mid) + 1 for r in radii) <= budget:
                lo = mid
            else:
                hi = mid
        radii = [min(r, lo) for r in radii]
    axes = [np.arange(-r, r + 1, dtype=np.float64) for r in radii]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, d)
    lengths = np.linalg.norm(grid @ reduced, axis=1)
    bound = float(np.partition(lengths, k)[k])
    inv_norms = np.linalg.norm(inv, axis=0)
    if not np.all(np.isfinite(inv_norms)) or not 1e-150 <= bound <= 1e150:
        raise OverflowError("Unsupported periodic distance range")
    return bound, inv_norms


def _box(radii, device):
    axes = [torch.arange(-r, r + 1, device=device) for r in radii]
    return torch.cartesian_prod(*axes)


def _images(cell, mask, k):
    if not bool(torch.isfinite(cell).all()) or int(torch.linalg.matrix_rank(cell)) != 3:
        raise ValueError("Expected a finite nonsingular cell")
    inverse = torch.linalg.inv(cell)
    bound, inv_norms = _self_image_bound(
        cell.double().cpu().numpy(), inverse.double().cpu().numpy(), mask.cpu().numpy(), k
    )
    axes = mask.tolist()
    radii = [math.floor(bound * float(v) + 1.0) if active else 0 for active, v in zip(axes, inv_norms.tolist())]
    if math.prod(2 * r + 1 for r in radii) > _MAX_IMAGES:
        raise OverflowError("Periodic kNN image box exceeds 65536 images per pair")
    return inverse, _box(radii, cell.device)


def _periodic_rows(points, cell, mask, k, distances):
    inverse, images = _images(cell, mask, k)
    # Bound rounding error before converting the fractional centers to int64.
    scale = points.abs().amax(dim=0) @ inverse.abs()
    if not bool(torch.isfinite(scale).all()) or float(scale.max()) * float(torch.linalg.cond(cell)) > 2**46:
        raise OverflowError("Unwrapped coordinates exceed the safe fractional range")
    n = len(points)
    sources = torch.arange(n, device=points.device)
    width = max(1, _TILE_CANDIDATES // len(images))
    height = max(1, width // n)
    for i, targets in enumerate(sources.split(height)):
        best = None
        for j, ids in enumerate(sources.split(width)):
            delta = points[targets, None] - points[ids]
            center = -(delta @ inverse).round().long() * mask
            with torch.cuda.device(points.device):
                d2 = distances(delta, center, images, cell, i * height, j * width)
            # The tile is source-major, then lexicographic in offset.
            # Decode just the winning image IDs, never a full CUDA shift tile.
            rank = d2.argsort(dim=1, stable=True)[:, :k]
            local = rank // len(images)
            shifts = center.gather(1, local[..., None].expand(-1, -1, 3)) + images[rank % len(images)]
            current = d2.gather(1, rank), ids[local], shifts
            if best is None:
                best = current
            else:
                d2, src, shifts = (torch.cat((old, new), 1) for old, new in zip(best, current))
                rank = d2.argsort(dim=1, stable=True)[:, :k]
                best = d2.gather(1, rank), src.gather(1, rank), shifts.gather(1, rank[..., None].expand(-1, -1, 3))
        yield targets, best


def _metadata(value, shape, device, name):
    if (
        not isinstance(value, Tensor)
        or value.device != device
        or value.ndim not in (len(shape), len(shape) + 1)
        or value.shape[-len(shape) :] != shape
        or not value.numel()
    ):
        raise ValueError(f"Expected {name} metadata of shape {shape} or batched on {device}")
    return value.reshape(-1, *shape)


def _row(rows, graph, name):
    if len(rows) == 1:
        return rows[0]
    if graph >= len(rows):
        raise ValueError(f"Missing {name} metadata for graph {graph}")
    return rows[graph]
