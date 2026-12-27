"""Shared batched CUDA periodic kNN geometry prep, int64 wrapping, and API binding."""

import math
import operator
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from .._boundary import validate_fill_value
from .._knn import FP32_SAFE_PEAK, compact, inputs, validate_values
from .._knn_pbc import _MAX_IMAGES, _U32, _U64, PeriodicErrorBounds, _metadata, _self_image_bound, periodic_error_bounds


class PreparedPeriodicBatch(NamedTuple):
    positions: Tensor  # Original Cartesian coordinates for ranking.
    wrapped: Tensor  # (N_p, 3) float32 or float64
    frac: Tensor  # (N_p, 3) pure fractional coords, [0, 1] on periodic axes
    winding: Tensor | None  # None when all positions are already in the primary cell
    batch: Tensor  # (N_p,) int64 in 0 .. G_p - 1
    cells: Tensor  # (G_p, 3, 3) same dtype as wrapped
    cells_f64: Tensor  # (G_p, 3, 3) float64
    masks: Tensor  # (G_p, 3) bool
    heights: Tensor  # (G_p, 3) same dtype as wrapped
    inv_norms: Tensor  # (G_p, 3) float64
    occupied: Tensor  # (G_p,) int64
    bounds: PeriodicErrorBounds
    full_pbc: bool
    use_fp32: bool
    check_overflow: bool


def _batched_inv3(cells: Tensor) -> tuple[Tensor, Tensor]:
    """Analytical float64 3x3 cofactor inverse on GPU without cuSOLVER overhead."""
    # Only the sign/zero and finiteness of the determinant are used. Compute
    # it in normalized units so cubing a valid cell scale cannot overflow.
    scale = cells.abs().amax(dim=(1, 2))
    scale = torch.where(scale > 0, scale, 1.0)
    cells = cells / scale[:, None, None]
    a00, a01, a02 = cells[:, 0, 0], cells[:, 0, 1], cells[:, 0, 2]
    a10, a11, a12 = cells[:, 1, 0], cells[:, 1, 1], cells[:, 1, 2]
    a20, a21, a22 = cells[:, 2, 0], cells[:, 2, 1], cells[:, 2, 2]

    c00 = a11 * a22 - a12 * a21
    c01 = a12 * a20 - a10 * a22
    c02 = a10 * a21 - a11 * a20

    c10 = a21 * a02 - a22 * a01
    c11 = a22 * a00 - a20 * a02
    c12 = a20 * a01 - a21 * a00

    c20 = a01 * a12 - a02 * a11
    c21 = a02 * a10 - a00 * a12
    c22 = a00 * a11 - a01 * a10

    det = a00 * c00 + a01 * c01 + a02 * c02
    inv_det = torch.where(det != 0.0, 1.0 / det, torch.zeros_like(det))
    inv = (
        torch.stack(
            (
                torch.stack((c00, c10, c20), dim=-1),
                torch.stack((c01, c11, c21), dim=-1),
                torch.stack((c02, c12, c22), dim=-1),
            ),
            dim=1,
        )
        * inv_det[:, None, None]
    )
    return inv / scale[:, None, None], det


def _fp32_safe(heights, cell_norms, frob_cond, scale_frob):
    # Two endpoints contribute to each translation. Keep the amplified FP32
    # rounding error below the 1e-5 cell margin, even for large windings.
    return (heights.amin(dim=1) > 1e-3) & (cell_norms.amax(dim=1) < 1e4) & (frob_cond < 1e4) & (scale_frob <= 32.0)


def _validate_extreme_cells(cells_f64: Tensor, inv: Tensor, masks: Tensor, k: int) -> None:
    """Validate self-image distance range and max image box on extreme/skewed cells."""
    cells_np = cells_f64.cpu().numpy()
    inv_np = inv.cpu().numpy()
    masks_np = masks.cpu().numpy()
    for i in range(len(cells_np)):
        bound, inv_norms = _self_image_bound(cells_np[i], inv_np[i], masks_np[i], k)
        radii = [int(math.floor(bound * float(inv_norms[a]) + 1.0)) if masks_np[i, a] else 0 for a in range(3)]
        if math.prod(2 * r + 1 for r in radii) > _MAX_IMAGES:
            raise OverflowError("Periodic kNN image box exceeds 65536 images per pair")


def _validate_empty_periodic(cell: Tensor | None, mask: Tensor, k: int) -> None:
    if not bool(mask.any()):
        return
    if cell is None:
        raise ValueError("Periodic kNN requires a cell")
    c0 = cell[0].double().cpu().numpy()
    if not np.isfinite(c0).all() or int(np.linalg.matrix_rank(c0)) != 3:
        raise ValueError("Expected a finite nonsingular cell")
    inv0 = np.linalg.inv(c0)
    m0 = mask.cpu().numpy()
    bound, inv_norms = _self_image_bound(c0, inv0, m0, k)
    radii = [int(math.floor(bound * float(inv_norms[a]) + 1.0)) if m0[a] else 0 for a in range(3)]
    if math.prod(2 * r + 1 for r in radii) > _MAX_IMAGES:
        raise OverflowError("Periodic kNN image box exceeds 65536 images per pair")


def _per_graph_amax(values: Tensor, batch: Tensor, graphs: int) -> Tensor:
    if graphs == 1:
        return values.amax(dim=0, keepdim=True)
    out = torch.zeros((graphs, values.shape[1]), dtype=values.dtype, device=values.device)
    out.scatter_reduce_(0, batch[:, None].expand(-1, values.shape[1]), values, reduce="amax", include_self=True)
    return out


def _per_graph_minmax(values: Tensor, batch: Tensor, occupied: Tensor) -> tuple[Tensor, Tensor]:
    graphs = len(occupied)
    if graphs == 1:
        lo, hi = torch.aminmax(values, dim=0)
        return lo.unsqueeze(0), hi.unsqueeze(0)
    eb = batch[:, None].expand(-1, values.shape[1])
    lo = torch.full((graphs, values.shape[1]), float("inf"), dtype=values.dtype, device=values.device)
    hi = -lo
    lo.scatter_reduce_(0, eb, values, reduce="amin", include_self=True)
    hi.scatter_reduce_(0, eb, values, reduce="amax", include_self=True)
    occ_mask = (occupied > 0)[:, None]
    return torch.where(occ_mask, lo, 0.0), torch.where(occ_mask, hi, 0.0)


def _build_prepared(
    pos_dtype: torch.dtype,
    p_pos_f64: Tensor,
    p_batch: Tensor,
    p_cells_f64: Tensor,
    inv: Tensor,
    p_masks: Tensor,
    p_occ: Tensor,
    inv_norms: Tensor,
    heights_f64: Tensor,
    frac_f64: Tensor,
    use_fp32: bool,
    is_full_pbc: bool,
    check_overflow: bool,
    in_cell: bool,
) -> PreparedPeriodicBatch:
    graphs = len(p_cells_f64)
    atom_masks = p_masks[p_batch]
    use_fp32_eff = use_fp32 and pos_dtype == torch.float32
    zeros_g = torch.zeros((graphs, 3), dtype=torch.float64, device=p_pos_f64.device)

    if in_cell:
        winding = None
        wrapped_f64 = p_pos_f64
        frac_wrapped_f64 = frac_f64
        max_winding = zeros_g
        anchor_span = zeros_g
        max_wrapped = _per_graph_amax(wrapped_f64.abs(), p_batch, graphs)
        frac_abs_max = torch.ones_like(zeros_g)
        is_wrapped_modified = torch.full((graphs, 3), use_fp32_eff, dtype=torch.bool, device=p_pos_f64.device)
    else:
        # Anchor each graph toward zero before wrapping so pure translations along
        # nonperiodic or periodic axes never inflate indexing coordinates or margins.
        pos_lo, pos_hi = _per_graph_minmax(p_pos_f64, p_batch, p_occ)
        anchor = pos_lo.clamp_min(0.0) + pos_hi.clamp_max(0.0)
        has_anchor = anchor != 0.0
        anchor_span = torch.where(has_anchor, (pos_hi - pos_lo).clamp_min(0.0), zeros_g)
        p_shifted_f64 = p_pos_f64 - anchor[p_batch]

        # Wrapped positions are for spatial indexing only. Rank in the original frame.
        frac_init = torch.einsum("ni,nij->nj", p_shifted_f64, inv[p_batch])
        winding = torch.where(atom_masks, torch.round(frac_init).long(), torch.zeros_like(frac_init, dtype=torch.long))
        wrapped_f64 = p_shifted_f64 - torch.einsum("ni,nij->nj", winding.double(), p_cells_f64[p_batch])
        # Recompute fractional coordinates from the small wrapped Cartesian positions
        # and refine any boundary rounding step so indexing stays consistent with wrapped_f64.
        frac_wrap = torch.einsum("ni,nij->nj", wrapped_f64, inv[p_batch])
        dw = torch.where(atom_masks, torch.round(frac_wrap).long(), torch.zeros_like(winding))
        has_dw = (dw != 0).any(dim=1, keepdim=True)
        winding = winding + dw
        wrapped_f64 = torch.where(
            has_dw,
            p_shifted_f64 - torch.einsum("ni,nij->nj", winding.double(), p_cells_f64[p_batch]),
            wrapped_f64,
        )
        frac_wrap = torch.where(has_dw, torch.einsum("ni,nij->nj", wrapped_f64, inv[p_batch]), frac_wrap)
        frac_wrapped_f64 = torch.where(atom_masks, frac_wrap + 0.5, frac_wrap)

        max_winding = _per_graph_amax(winding.abs().double(), p_batch, graphs)
        max_wrapped = _per_graph_amax(wrapped_f64.abs(), p_batch, graphs)
        frac_abs_max = _per_graph_amax(frac_wrapped_f64.abs(), p_batch, graphs)
        has_winding_cart = torch.einsum("gc,gca->ga", max_winding * p_masks.double(), p_cells_f64.abs()) > 0.0
        is_wrapped_modified = has_anchor | has_winding_cart | use_fp32_eff

    if use_fp32_eff:
        wrapped_in = wrapped_f64.float().contiguous()
        frac_in = frac_wrapped_f64.float().contiguous()
        cells_in = p_cells_f64.float().contiguous()
        heights_in = heights_f64.float().contiguous()
    else:
        wrapped_in = wrapped_f64.contiguous()
        frac_in = frac_wrapped_f64.contiguous()
        cells_in = p_cells_f64.contiguous()
        heights_in = heights_f64.contiguous()

    # Measure any residual overshoot outside [0, 1] on periodic axes after final cast.
    frac_in_f64 = frac_in.double()
    atom_overshoot = torch.where(
        atom_masks,
        (-frac_in_f64).clamp_min(0.0) + (frac_in_f64 - 1.0).clamp_min(0.0),
        torch.zeros_like(frac_in_f64),
    )
    frac_overshoot = _per_graph_amax(atom_overshoot, p_batch, graphs)

    raw_bounds = periodic_error_bounds(
        cells_f64=p_cells_f64,
        inv=inv,
        inv_norms=inv_norms,
        heights_f64=heights_f64,
        masks=p_masks,
        base_shift_bound=2.0 * max_winding + 1.0,
        max_winding=max_winding,
        max_wrapped=max_wrapped,
        frac_abs_max=frac_abs_max,
        anchor_span=anchor_span,
        is_wrapped_modified=is_wrapped_modified,
        frac_overshoot=frac_overshoot,
        unit_roundoff=_U32 if use_fp32_eff else _U64,
    )
    bounds = PeriodicErrorBounds(*(t.contiguous() for t in raw_bounds))

    prep = PreparedPeriodicBatch(
        positions=wrapped_in if in_cell else p_pos_f64.to(wrapped_in.dtype).contiguous(),
        wrapped=wrapped_in,
        frac=frac_in,
        winding=winding,
        batch=p_batch.contiguous(),
        cells=cells_in,
        cells_f64=p_cells_f64.contiguous(),
        masks=p_masks.contiguous(),
        heights=heights_in,
        inv_norms=inv_norms.contiguous(),
        occupied=p_occ.contiguous(),
        bounds=bounds,
        full_pbc=is_full_pbc,
        use_fp32=use_fp32_eff,
        check_overflow=check_overflow,
    )
    return prep


def _search(prep, k, search_periodic):
    indices, shifts = search_periodic(prep, k)
    if prep.winding is None:
        return indices, shifts.long()
    return indices, shifts.long() + prep.winding[indices.long()] - prep.winding[:, None, :]


def _in_primary_cell(frac):
    low, high = torch.aminmax(frac)
    return (low >= 0) & (high < 1)


def cuda_periodic_api(open_select, search_periodic):
    def select(positions, k, batch, cell, pbc, fill_value, num_graphs, validate):
        fill_val = validate_fill_value(fill_value)
        pos, labels, k = inputs(positions, k, batch, "cuda", num_graphs, False, double=False, allow_none_batch=True)
        n = len(pos)
        device = pos.device
        pbc_is_bool = isinstance(pbc, bool)
        masks = (
            torch.full((1, 3), pbc, device=device, dtype=torch.bool)
            if pbc_is_bool
            else _metadata(pbc, (3,), device, "PBC").bool()
        )
        cells = None if cell is None else _metadata(cell, (3, 3), device, "cell").double()

        if n == 0:
            _validate_empty_periodic(cells, masks[0], k)
            indices = torch.full((0, k), fill_val, dtype=torch.int32, device=device)
            counts = torch.zeros(0, dtype=torch.int32, device=device)
            shifts = torch.zeros((0, k, 3), dtype=torch.long, device=device)
            return indices, counts, shifts, True, False

        with torch.cuda.device(device):
            if pbc_is_bool and not pbc:
                indices, counts = open_select(positions, k, batch, fill_val, num_graphs, validate)
                return indices, counts, torch.zeros((n, k, 3), dtype=torch.long, device=device), False, False

            # Single-sync fast path for uniform periodic batches (pbc=True or single mask)
            # where graph count is known on host (single graph, batched cells, or num_graphs).
            known_g = None
            if labels is None:
                known_g = 1
            elif cells is not None and len(cells) > 1:
                known_g = len(cells)
            elif num_graphs is not None:
                known_g = operator.index(num_graphs)

            if pbc_is_bool and pbc and known_g is not None and cells is not None:
                if labels is None:
                    p_batch = torch.zeros(n, dtype=torch.long, device=device)
                    p_occ = torch.tensor([n], dtype=torch.long, device=device)
                    p_cells_f64 = cells[0:1]
                    bmin_t = torch.zeros((), device=device, dtype=torch.float64)
                    bmax_t = torch.zeros((), device=device, dtype=torch.float64)
                else:
                    bmin_l, bmax_l = torch.aminmax(labels)
                    bmin_t, bmax_t = bmin_l.double(), bmax_l.double()
                    safe_batch = labels.clamp(0, known_g - 1)
                    p_batch = safe_batch
                    p_occ = torch.bincount(safe_batch, minlength=known_g)
                    p_cells_f64 = cells.expand(known_g, 3, 3) if len(cells) == 1 else cells

                # Empty graph IDs have no geometry. Keep invalid placeholders out
                # of batched inversions, radius searches and per-graph retries.
                if known_g > 1:
                    p_cells_f64 = torch.where(
                        (p_occ > 0)[:, None, None], p_cells_f64, torch.eye(3, dtype=torch.float64, device=device)
                    )
                p_masks = masks.expand(known_g, 3)
                inv, det = _batched_inv3(p_cells_f64)
                inv_norms = inv.norm(dim=1)
                cell_norms = p_cells_f64.norm(dim=2)
                frob_cond = p_cells_f64.flatten(1).norm(dim=1) * inv.flatten(1).norm(dim=1)
                heights_f64 = 1.0 / inv_norms.clamp_min(1e-300)

                p_pos_f64 = pos.double()
                frac_f64 = torch.einsum("ni,nij->nj", p_pos_f64, inv[p_batch])

                if validate:
                    low, high = torch.aminmax(pos, dim=0)
                    peak_t = torch.maximum(-low, high).amax().double()
                    occ_mask = p_occ > 0
                    abs_max = torch.zeros((known_g, 3), dtype=torch.float64, device=device)
                    abs_max.scatter_reduce_(
                        0, p_batch[:, None].expand(-1, 3), p_pos_f64.abs(), reduce="amax", include_self=True
                    )
                    scale_g = torch.einsum("gi,gij->gj", abs_max, inv.abs())
                    scale_max = scale_g.amax(dim=1)
                    scale_frob = scale_max * frob_cond

                    cell_bad = (
                        (occ_mask & (~torch.isfinite(p_cells_f64).all(dim=(1, 2)))).any()
                        | (occ_mask & ((~torch.isfinite(det)) | (det == 0.0))).any()
                        | (occ_mask & ((~torch.isfinite(inv_norms).all(dim=1)) | (inv_norms <= 0.0).any(dim=1))).any()
                    )
                    near_sing = (occ_mask & (frob_cond > 1e14)).any()
                    scale_susp = (occ_mask & ((~torch.isfinite(scale_frob)) | (scale_frob > float(2**44)))).any()
                    need_i32 = (occ_mask & (scale_max > float(2**29))).any()
                    skew = cell_norms * inv_norms
                    extreme_geom = (
                        occ_mask
                        & (
                            (skew.amax(dim=1) > 50.0)
                            | (heights_f64.amin(dim=1) < 1e-100)
                            | (cell_norms.amax(dim=1) > 1e100)
                        )
                    ).any()
                    fp32_ok = (~occ_mask | _fp32_safe(heights_f64, cell_norms, frob_cond, scale_frob)).all()
                    vals = torch.stack(
                        (
                            peak_t,
                            bmin_t,
                            bmax_t,
                            cell_bad.double(),
                            near_sing.double(),
                            scale_susp.double(),
                            extreme_geom.double(),
                            fp32_ok.double(),
                            need_i32.double(),
                            _in_primary_cell(frac_f64).double(),
                        )
                    ).tolist()
                    peak, bmin_v, bmax_v, c_bad, n_sing, s_susp, ext_g, fp32_v, i32_v, in_cell = vals
                    if not math.isfinite(peak):
                        raise ValueError("Expected finite positions")
                    if peak > math.sqrt(torch.finfo(torch.float64).max) / 4:
                        raise OverflowError("Coordinates exceed the safe squared distance range")
                    if bmin_v < 0 or (num_graphs is not None and bmax_v >= operator.index(num_graphs)):
                        raise ValueError("Expected nonnegative batch IDs below num_graphs")
                    if bmax_v >= known_g:
                        if len(cells) > 1 and bmax_v >= len(cells):
                            raise ValueError(f"Missing cell metadata for graph {int(bmax_v)}")
                        # Batch has graph IDs beyond known_g with broadcast cell -> fall through to general path.
                        known_g = None
                    if known_g is not None:
                        if c_bad:
                            raise ValueError("Expected a finite nonsingular cell")
                        if n_sing:
                            if bool((torch.linalg.matrix_rank(p_cells_f64[occ_mask]) != 3).any()):
                                raise ValueError("Expected a finite nonsingular cell")
                        if s_susp:
                            conds = torch.linalg.cond(p_cells_f64[occ_mask])
                            if not bool(torch.isfinite(scale_g[occ_mask]).all()) or bool(
                                (scale_max[occ_mask] * conds > float(2**46)).any()
                            ):
                                raise OverflowError("Unwrapped coordinates exceed the safe fractional range")
                        if ext_g:
                            _validate_extreme_cells(p_cells_f64[occ_mask], inv[occ_mask], p_masks[occ_mask], k)
                        use_fp32 = pos.dtype == torch.float32 and peak <= FP32_SAFE_PEAK and bool(fp32_v)
                        check_ovf = bool(ext_g) or bool(s_susp) or peak > 1e100
                        need_i32_check = bool(i32_v) or bool(ext_g)
                else:
                    # Without range validation there is no safe FP32 winding bound.
                    use_fp32 = False
                    check_ovf = False
                    need_i32_check = True
                    in_cell = False

                if known_g is not None:
                    prep = _build_prepared(
                        pos.dtype,
                        p_pos_f64,
                        p_batch,
                        p_cells_f64,
                        inv,
                        p_masks,
                        p_occ,
                        inv_norms,
                        heights_f64,
                        frac_f64,
                        use_fp32,
                        True,
                        check_ovf,
                        bool(in_cell),
                    )
                    p_idx, p_shifts = _search(prep, k, search_periodic)
                    counts_out = torch.full((n,), k, dtype=torch.int32, device=device)
                    return p_idx, counts_out, p_shifts, True, need_i32_check

            # General path (partial PBC, mixed open/periodic batches, broadcast cell with multi-graph batch).
            if validate:
                extra = [masks.any()]
                if labels is not None:
                    extra.append(labels.max())
                peak, _, _, vals = validate_values(pos, labels, num_graphs, *extra)
                any_mask = bool(vals[0])
                bmax = vals[1] if labels is not None else 0
            else:
                peak = 0.0
                any_mask = bool(masks.any())
                if labels is None:
                    bmax = 0
                elif num_graphs is not None:
                    bmax = operator.index(num_graphs) - 1
                else:
                    bmax = int(labels.max())

            if len(masks) > 1 and bmax >= len(masks):
                raise ValueError(f"Missing PBC metadata for graph {bmax}")
            if not any_mask:
                indices, counts = open_select(positions, k, batch, fill_val, num_graphs, validate)
                return indices, counts, torch.zeros((n, k, 3), dtype=torch.long, device=device), False, False

            if labels is None:
                g_idx = torch.zeros(n, dtype=torch.long, device=device)
                g_masks = masks[0:1]
                g_cells = None if cells is None else cells[0:1]
                g_count = 1
                occ_all = torch.tensor([n], dtype=torch.long, device=device)
            elif bmax < max(4096, 2 * n):
                g_count = bmax + 1
                g_idx = labels
                occ_all = torch.bincount(g_idx, minlength=g_count)
                g_masks = masks.expand(g_count, 3) if len(masks) == 1 else masks[:g_count]
                if cells is not None:
                    g_cells = (
                        cells
                        if (len(cells) > 1 and bmax >= len(cells))
                        else (cells.expand(g_count, 3, 3) if len(cells) == 1 else cells[:g_count])
                    )
                else:
                    g_cells = None
            else:
                uniq, g_idx = torch.unique(labels, return_inverse=True)
                g_count = len(uniq)
                occ_all = torch.bincount(g_idx, minlength=g_count)
                g_masks = masks.expand(g_count, 3) if len(masks) == 1 else masks[uniq]
                if cells is None:
                    g_cells = None
                elif len(cells) == 1:
                    g_cells = cells.expand(g_count, 3, 3)
                else:
                    if int(uniq.max()) >= len(cells):
                        raise ValueError(f"Missing cell metadata for graph {int(uniq.max())}")
                    g_cells = cells[uniq]

            g_is_periodic = (occ_all > 0) & g_masks.any(dim=1)
            g_is_open = (occ_all > 0) & (~g_masks.any(dim=1))

            any_periodic, any_open = torch.stack((g_is_periodic.any(), g_is_open.any())).tolist()
            if not any_periodic:
                indices, counts = open_select(positions, k, batch, fill_val, num_graphs, validate)
                return indices, counts, torch.zeros((n, k, 3), dtype=torch.long, device=device), False, False
            if cells is None:
                raise ValueError("Periodic kNN requires a cell")

            p_graph_ids = g_is_periodic.nonzero(as_tuple=True)[0]
            if len(cells) > 1 and g_cells is cells:
                max_pg = int(p_graph_ids[-1])
                if max_pg >= len(cells):
                    raise ValueError(f"Missing cell metadata for graph {max_pg}")
                p_cells_f64 = cells[p_graph_ids]
            else:
                p_cells_f64 = g_cells[p_graph_ids]
            p_masks = g_masks[p_graph_ids]
            p_occ = occ_all[p_graph_ids]

            if any_open:
                indices = torch.full((n, k), fill_val, dtype=torch.int32, device=device)
                counts = torch.zeros(n, dtype=torch.int32, device=device)
                shifts = torch.zeros((n, k, 3), dtype=torch.long, device=device)
                atom_is_p = g_is_periodic[g_idx]
                open_atoms = (~atom_is_p).nonzero(as_tuple=True)[0]
                p_atoms = atom_is_p.nonzero(as_tuple=True)[0]
                if len(open_atoms):
                    # Remap local IDs before applying the caller's potentially out-of-range padding.
                    o_idx, o_cnt = open_select(pos[open_atoms], k, g_idx[open_atoms], 0, None, True)
                    valid_o = torch.arange(k, device=device)[None, :] < o_cnt[:, None]
                    indices[open_atoms] = torch.where(valid_o, open_atoms[o_idx.long()].int(), fill_val)
                    counts[open_atoms] = o_cnt
                remap = torch.full((g_count,), -1, dtype=torch.long, device=device)
                remap[p_graph_ids] = torch.arange(len(p_graph_ids), dtype=torch.long, device=device)
                p_pos = pos[p_atoms]
                p_batch = remap[g_idx[p_atoms]]
            else:
                p_atoms = None
                p_pos = pos
                if len(p_graph_ids) == g_count:
                    p_batch = g_idx
                else:
                    remap = torch.full((g_count,), -1, dtype=torch.long, device=device)
                    remap[p_graph_ids] = torch.arange(len(p_graph_ids), dtype=torch.long, device=device)
                    p_batch = remap[g_idx]

            inv, det = _batched_inv3(p_cells_f64)
            inv_norms = inv.norm(dim=1)
            cell_norms = p_cells_f64.norm(dim=2)
            frob_cond = p_cells_f64.flatten(1).norm(dim=1) * inv.flatten(1).norm(dim=1)
            heights_f64 = 1.0 / inv_norms.clamp_min(1e-300)

            p_pos_f64 = p_pos.double()
            frac_f64 = torch.einsum("ni,nij->nj", p_pos_f64, inv[p_batch])

            abs_max = torch.zeros((len(p_cells_f64), 3), dtype=torch.float64, device=device)
            abs_max.scatter_reduce_(
                0, p_batch[:, None].expand(-1, 3), p_pos_f64.abs(), reduce="amax", include_self=True
            )
            scale_g = torch.einsum("gi,gij->gj", abs_max, inv.abs())
            scale_max = scale_g.amax(dim=1)
            scale_frob = scale_max * frob_cond

            cell_bad = (
                (~torch.isfinite(p_cells_f64).all())
                | (~torch.isfinite(det).all())
                | (det == 0.0).any()
                | (~torch.isfinite(inv_norms).all())
                | (inv_norms <= 0.0).any()
            )
            near_sing = (frob_cond > 1e14).any()
            scale_susp = (~torch.isfinite(scale_frob).all()) | (scale_frob > float(2**44)).any()
            need_i32 = (scale_max > float(2**29)).any()
            skew = (cell_norms * inv_norms) * p_masks.double()
            extreme_geom = (
                (skew.amax(dim=1) > 50.0).any()
                | (heights_f64.amin(dim=1) < 1e-100).any()
                | (cell_norms.amax(dim=1) > 1e100).any()
            )
            full_pbc_t = p_masks.all()
            fp32_ok_t = _fp32_safe(heights_f64, cell_norms, frob_cond, scale_frob).all()
            c_bad, n_sing, s_susp, ext_g, is_full_pbc, use_fp32, i32_v, in_cell = torch.stack(
                (
                    cell_bad,
                    near_sing,
                    scale_susp,
                    extreme_geom,
                    full_pbc_t,
                    fp32_ok_t,
                    need_i32,
                    _in_primary_cell(frac_f64),
                )
            ).tolist()

            if c_bad:
                raise ValueError("Expected a finite nonsingular cell")
            if n_sing:
                if bool((torch.linalg.matrix_rank(p_cells_f64) != 3).any()):
                    raise ValueError("Expected a finite nonsingular cell")
            if s_susp:
                conds = torch.linalg.cond(p_cells_f64)
                if not bool(torch.isfinite(scale_g).all()) or bool((scale_max * conds > float(2**46)).any()):
                    raise OverflowError("Unwrapped coordinates exceed the safe fractional range")
            if ext_g:
                _validate_extreme_cells(p_cells_f64, inv, p_masks, k)

            check_ovf = bool(ext_g) or bool(s_susp) or peak > 1e100
            need_i32_check = bool(i32_v) or bool(ext_g)
            prep = _build_prepared(
                pos.dtype,
                p_pos_f64,
                p_batch,
                p_cells_f64,
                inv,
                p_masks,
                p_occ,
                inv_norms,
                heights_f64,
                frac_f64,
                bool(use_fp32) and validate and peak <= FP32_SAFE_PEAK,
                bool(is_full_pbc),
                check_ovf,
                bool(in_cell),
            )
            p_idx, p_shifts = _search(prep, k, search_periodic)

            if p_atoms is None:
                counts_out = torch.full((n,), k, dtype=torch.int32, device=device)
                return p_idx, counts_out, p_shifts, True, need_i32_check

            indices[p_atoms] = p_atoms[p_idx.long()].int()
            shifts[p_atoms] = p_shifts
            counts[p_atoms] = k
            return indices, counts, shifts, False, need_i32_check

    @torch.no_grad()
    def knn_list_pbc(
        positions: Tensor, k: int, batch: Tensor | None = None, *, cell: Tensor | None = None, pbc: Tensor | bool = True
    ) -> tuple[Tensor, Tensor]:
        """Return int64 edges and image offsets, including nonzero self images."""
        indices, counts, shifts, uniform, _ = select(positions, k, batch, cell, pbc, -1, None, True)
        return compact(indices, counts, shifts, uniform=uniform)

    @torch.no_grad()
    def knn_matrix_pbc(
        positions: Tensor,
        k: int,
        batch: Tensor | None = None,
        *,
        cell: Tensor | None = None,
        pbc: Tensor | bool = True,
        fill_value: int = -1,
        num_graphs: int | None = None,
        validate: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ranked int32 indices, lattice shifts and counts."""
        indices, counts, shifts, _, need_i32_check = select(
            positions, k, batch, cell, pbc, fill_value, num_graphs, validate
        )
        if need_i32_check and bool(((shifts < -(2**31)) | (shifts >= 2**31)).any()):
            raise OverflowError("Periodic shifts exceed int32 range")
        return indices, shifts.int(), counts

    return knn_list_pbc, knn_matrix_pbc
