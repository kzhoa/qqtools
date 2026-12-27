"""Fractional coordinates and per-graph image bounds for Triton PBC queries."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..._knn_pbc import _U32, _U64, PeriodicErrorBounds, periodic_error_bounds


class PeriodicGeometry(NamedTuple):
    fractional: Tensor
    lower: Tensor
    upper: Tensor
    base_span: Tensor
    span: Tensor
    wrap_abs: Tensor
    cart_rel: Tensor
    sorted_graphs: Tensor
    order: Tensor


def prepare_geometry(
    pos: Tensor,
    cell: Tensor,
    batch: Tensor,
    cutoff: float,
    *,
    masks: Tensor | None = None,
    bounds: PeriodicErrorBounds | None = None,
) -> PeriodicGeometry:
    cells_f64 = cell.double()
    inv, info = torch.linalg.inv_ex(cells_f64)
    norms = inv.norm(dim=1)
    pos_f64 = pos.double()
    zeros = torch.zeros((len(cell), 3), dtype=torch.float64, device=pos.device)

    if bounds is None:
        # Anchor coordinates per graph before computing FP64 fractional coordinates
        # so pure translations never inflate halo bounds or image counts.
        # _halo_bounds depends only on differences (f - hi, f - lo), which are translation-invariant.
        if len(cell) == 1:
            pos_lo, pos_hi = torch.aminmax(pos_f64, dim=0)
            pos_lo, pos_hi = pos_lo.unsqueeze(0), pos_hi.unsqueeze(0)
        else:
            eb = batch[:, None].expand(-1, 3)
            pos_lo = torch.full((len(cell), 3), float("inf"), dtype=torch.float64, device=pos.device)
            pos_hi = -pos_lo
            pos_lo.scatter_reduce_(0, eb, pos_f64, reduce="amin", include_self=True)
            pos_hi.scatter_reduce_(0, eb, pos_f64, reduce="amax", include_self=True)
            has_pos = pos_lo.isfinite()
            pos_lo = torch.where(has_pos, pos_lo, 0.0)
            pos_hi = torch.where(has_pos, pos_hi, 0.0)
        anchor = pos_lo.clamp_min(0.0) + pos_hi.clamp_max(0.0)
        has_anchor = anchor != 0.0
        anchor_span = torch.where(has_anchor, (pos_hi - pos_lo).clamp_min(0.0), zeros)
        index_pos = pos_f64 - anchor[batch]
    else:
        anchor_span = zeros
        index_pos = pos_f64

    frac = (index_pos[:, None] @ inv[batch]).squeeze(1)
    if not bool((info == 0).all() & torch.isfinite(frac).all() & torch.isfinite(norms).all()):
        raise ValueError("Invalid periodic geometry")
    if len(cell) == 1:
        lo = frac.amin(dim=0, keepdim=True)
        hi = frac.amax(dim=0, keepdim=True)
        graphs = batch
        order = torch.arange(len(batch), device=batch.device, dtype=torch.long)
    else:
        lo = frac.new_full((len(cell), 3), torch.inf)
        hi = -lo
        ids = batch[:, None].expand_as(frac)
        lo.scatter_reduce_(0, ids, frac, reduce="amin")
        hi.scatter_reduce_(0, ids, frac, reduce="amax")
        graphs, order = batch.sort(stable=True)
    if bounds is None:
        occ_lo = torch.where(lo.isfinite(), lo, 0.0)
        occ_hi = torch.where(hi.isfinite(), hi, 0.0)
        frac_abs = torch.maximum(occ_lo.abs(), occ_hi.abs())
        base_shift = (occ_hi - occ_lo).clamp_min(1.0)
        if len(cell) == 1:
            pos_abs = index_pos.abs().amax(dim=0, keepdim=True)
        else:
            pos_abs = torch.zeros((len(cell), 3), dtype=torch.float64, device=pos.device)
            pos_abs.scatter_reduce_(0, batch[:, None].expand(-1, 3), index_pos.abs(), reduce="amax", include_self=True)
        mask_g = (
            torch.ones((len(cell), 3), dtype=torch.bool, device=pos.device)
            if masks is None
            else masks.to(device=pos.device, dtype=torch.bool).reshape(-1, 3).expand(len(cell), 3)
        )
        bounds = periodic_error_bounds(
            cells_f64=cells_f64,
            inv=inv,
            inv_norms=norms,
            heights_f64=1.0 / norms.clamp_min(1e-300),
            masks=mask_g,
            base_shift_bound=base_shift,
            max_winding=zeros,
            max_wrapped=pos_abs,
            frac_abs_max=frac_abs,
            anchor_span=anchor_span,
            is_wrapped_modified=torch.zeros((len(cell), 3), dtype=torch.bool, device=pos.device),
            frac_overshoot=zeros,
            unit_roundoff=_U32 if pos.dtype == torch.float32 else _U64,
            index_roundoff=_U64,
        )
    base_span = cutoff * norms
    span = (cutoff + bounds.plane_abs + bounds.plane_rel * cutoff) * norms
    return PeriodicGeometry(frac, lo, hi, base_span, span, bounds.wrap_abs, bounds.cart_rel, graphs, order)


@triton.jit
def _halo_bounds(
    frac,
    graph,
    order,
    lo,
    hi,
    base_span,
    span,
    axes,
    low,
    shape,
    base_sizes,
    sizes,
    counts,
    n,
    MASKED: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < n
    src = tl.load(order + i, valid, 0)
    g = tl.load(graph + i, valid, 0)
    base_size = tl.full((B,), 1, tl.int64)
    size = tl.full((B,), 1, tl.int64)
    for a in tl.static_range(3):
        f = tl.load(frac + 3 * src + a)
        lo_g = tl.load(lo + 3 * g + a)
        hi_g = tl.load(hi + 3 * g + a)
        base_pad = tl.load(base_span + 3 * g + a)
        pad = tl.load(span + 3 * g + a)
        base_first = tl.ceil(f - (hi_g + base_pad))
        base_last = tl.floor(f - (lo_g - base_pad))
        first = tl.ceil(f - (hi_g + pad))
        last = tl.floor(f - (lo_g - pad))
        if MASKED:
            active = tl.load(axes + 3 * g + a)
            base_first = tl.where(active, base_first, 0.0)
            base_last = tl.where(active, base_last, 0.0)
            first = tl.where(active, first, 0.0)
            last = tl.where(active, last, 0.0)
        base_width = base_last - base_first + 1
        base_ok = (
            (base_first >= -2147483648.0) & (base_last <= 2147483647.0) & (base_width >= 1.0) & (base_width <= 65536.0)
        )
        base_dim = tl.where(base_ok, base_width, 65537.0).to(tl.int64)
        base_size = tl.minimum(65537, base_size * base_dim)

        width = last - first + 1
        ok = (first >= -2147483648.0) & (last <= 2147483647.0) & (width >= 1.0) & (width <= 2147483647.0)
        # Keep base eligibility at 65536 while propagating any int32-overflowing padded
        # axis as an unambiguous int64 sentinel (2**31) so substituted zeros never run.
        dim = tl.where(ok, width, 1.0).to(tl.int32)
        size = tl.where(ok, tl.minimum(2147483648, size * dim.to(tl.int64)), 2147483648)
        tl.store(low + 3 * i + a, tl.where(ok, first, 0.0).to(tl.int32), valid)
        tl.store(shape + 3 * i + a, dim, valid)
    tl.store(base_sizes + i, base_size, valid)
    tl.store(sizes + i, size, valid)
    tl.atomic_add(counts + g, size, valid, sem="relaxed")


def prepare_image_bounds(geometry: PeriodicGeometry, mask: Tensor | None, *, allow_chunked: bool = False):
    """Bound each image count before multiplication for both periodic search paths."""
    pos = geometry.fractional
    batch = geometry.sorted_graphs
    low = torch.empty((len(pos), 3), device=pos.device, dtype=torch.int32)
    shape = torch.empty_like(low)
    base_sizes = torch.empty_like(batch)
    sizes = torch.empty_like(batch)
    per_graph = batch.new_zeros(len(geometry.lower))
    with torch.cuda.device(pos.device):
        _halo_bounds[(triton.cdiv(len(pos), 128),)](
            geometry.fractional,
            geometry.sorted_graphs,
            geometry.order,
            geometry.lower,
            geometry.upper,
            geometry.base_span,
            geometry.span,
            mask.contiguous() if mask is not None else low,
            low,
            shape,
            base_sizes,
            sizes,
            per_graph,
            len(pos),
            mask is not None,
            128,
            enable_fp_fusion=False,
        )
    starts = sizes.cumsum(0) - sizes
    ends = per_graph.cumsum(0)
    total, atom_max, graph_max, base_atom_max = torch.stack(
        (ends[-1], sizes.max(), per_graph.max(), base_sizes.max())
    ).tolist()
    if base_atom_max > 65536 or atom_max >= 2**31:
        raise ValueError("Expansion exceeds the supported index or image tile budget")
    if not allow_chunked and (total >= 2**31 // 3 or atom_max > 1048576):
        raise ValueError("Expansion exceeds the supported index or image tile budget")
    return low, shape, starts, ends, total, atom_max, graph_max
