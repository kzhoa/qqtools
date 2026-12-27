"""Batched adaptive-cutoff Triton spatial periodic kNN with exact fallback."""

import math

import torch
import triton
import triton.language as tl

from ..._knn_pbc import _MAX_IMAGES, PeriodicErrorBounds, _periodic_rows, _self_image_bound
from .._knn_pbc import PreparedPeriodicBatch, cuda_periodic_api
from ._periodic_bounded import search_bounded
from ._periodic_geometry import prepare_geometry
from ._periodic_whole import search_whole
from .knn_obc import _select


@triton.jit
def _distances(
    delta, center, images, cell, result, ntotal, nimages, nsources, first_target, first_source, B: tl.constexpr
):
    slot = tl.program_id(0) * B + tl.arange(0, B)
    valid = slot < ntotal
    pair = slot // nimages
    image = slot % nimages
    x = (tl.load(center + 3 * pair, valid, 0) + tl.load(images + 3 * image, valid, 0)).to(tl.float64)
    y = (tl.load(center + 3 * pair + 1, valid, 0) + tl.load(images + 3 * image + 1, valid, 0)).to(tl.float64)
    z = (tl.load(center + 3 * pair + 2, valid, 0) + tl.load(images + 3 * image + 2, valid, 0)).to(tl.float64)
    d2 = tl.full((B,), 0.0, tl.float64)
    for axis in tl.static_range(3):
        shift = x * tl.load(cell + axis) + y * tl.load(cell + 3 + axis) + z * tl.load(cell + 6 + axis)
        value = tl.load(delta + 3 * pair + axis, valid, 0.0) + shift
        d2 += value * value
    self_pair = pair // nsources + first_target == pair % nsources + first_source
    tl.store(result + slot, tl.where(self_pair & (image == nimages // 2), float("inf"), d2), valid)


def _launch(delta, center, images, cell, first_target, first_source):
    result = delta.new_empty((len(delta), delta.shape[1] * len(images)))
    n = result.numel()
    _distances[(triton.cdiv(n, 256),)](
        delta,
        center,
        images,
        cell,
        result,
        n,
        len(images),
        delta.shape[1],
        first_target,
        first_source,
        256,
        enable_fp_fusion=False,
    )
    return result


def _ranked_probe(pos, cutoff, batch, k, cell, mask, ranking, bounds):
    geometry = prepare_geometry(pos, cell, batch, cutoff, masks=mask, bounds=bounds)
    search = search_whole if k > 256 else search_bounded
    return search(pos, cell, mask, batch, cutoff, k, geometry, ranking=ranking)


def _fallback_graph_tiled(pts_f64, cell_f64, mask, k):
    """Exact tiled Triton fallback when a graph exceeds Triton radius grid limits."""
    n = len(pts_f64)
    device = pts_f64.device
    idx = torch.empty((n, k), dtype=torch.int32, device=device)
    sh = torch.empty((n, k, 3), dtype=torch.long, device=device)
    finite = torch.ones((), device=device, dtype=torch.bool)
    for targets, (distances, src, offsets) in _periodic_rows(pts_f64, cell_f64.contiguous(), mask, k, _launch):
        finite &= torch.isfinite(distances).all()
        idx[targets] = src.int()
        sh[targets] = offsets
    if not bool(finite):
        raise OverflowError("Periodic squared distance overflow")
    return idx, sh


def _estimate_cutoffs(prep: PreparedPeriodicBatch, k: int) -> torch.Tensor:
    """Vectorized per-graph initial probe radius estimate on GPU."""
    graphs = len(prep.cells)
    device = prep.wrapped.device
    if prep.full_pbc:
        eff = prep.heights.double()
    else:
        eb = prep.batch[:, None].expand(-1, 3)
        lo = torch.full((graphs, 3), float("inf"), device=device, dtype=torch.float64)
        hi = -lo
        w64 = prep.wrapped.double()
        lo.scatter_reduce_(0, eb, w64, reduce="amin", include_self=True)
        hi.scatter_reduce_(0, eb, w64, reduce="amax", include_self=True)
        span = (hi - lo).clamp_min(1e-6)
        eff = torch.where(prep.masks, prep.heights.double(), span)
    length = eff.log().mean(dim=1).exp()
    occ = prep.occupied.double().clamp_min(1.0)
    factor = torch.where(occ <= 256.0, 2.25, 1.95)
    probe = factor * length * ((3.0 * (k + 1)) / (4.0 * math.pi * occ)).pow(1.0 / 3.0)
    # Single-atom graphs need at least one full lattice step.
    cell_min = prep.cells_f64.norm(dim=2)
    cell_min = torch.where(prep.masks, cell_min, torch.full_like(cell_min, float("inf"))).amin(dim=1)
    return torch.where(prep.occupied == 1, cell_min * ((k + 1) ** (1.0 / prep.masks.sum(dim=1).clamp_min(1))), probe)


def _triton_search_periodic(prep: PreparedPeriodicBatch, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(prep.wrapped)
    device = prep.wrapped.device
    out_idx = torch.empty((n, k), dtype=torch.int32, device=device)
    out_shifts = torch.empty((n, k, 3), dtype=torch.long, device=device)

    probes = _estimate_cutoffs(prep, k)
    min_h, med_p, max_p = torch.stack((prep.heights.amin().double(), probes.median(), probes.max())).tolist()
    # Fast batched pass for well-scaled graphs (covers >99% of real crystal/slab batches in 1 shot).
    remaining_graphs = torch.arange(len(prep.cells), device=device, dtype=torch.long)

    if min_h >= 1e-2 and max_p <= 1e10:
        cutoff = min(max_p, max(med_p * 2.0, 1e-1))
        if math.isfinite(cutoff) and cutoff > 0.0:
            try:
                mask = None if prep.full_pbc else prep.masks
                idx, sh, cnt = _ranked_probe(
                    prep.wrapped, cutoff, prep.batch, k, prep.cells, mask, (prep.positions, prep.winding), prep.bounds
                )
                done_atoms = cnt == k
                if bool(done_atoms.all()):
                    return idx, sh.long()
                # Save completed atoms and only retry incomplete graphs.
                out_idx[done_atoms] = idx[done_atoms]
                out_shifts[done_atoms] = sh[done_atoms].long()
                remaining_graphs = prep.batch[~done_atoms].unique()
            except ValueError:
                pass

    # Per-graph adaptive retry (for sparse vacuum atoms, N=1 self-images, or extreme cells).
    rem_list = remaining_graphs.tolist()
    if rem_list:
        g_h_mins, g_probes, g_cart_rel_max = torch.stack(
            (prep.heights.amin(dim=1).double(), probes.double(), prep.bounds.cart_rel.amax(dim=1))
        ).tolist()
    for g in rem_list:
        g_atoms = (prep.batch == g).nonzero(as_tuple=True)[0]
        if not len(g_atoms):
            continue
        g_pos = prep.wrapped[g_atoms]
        original = prep.positions[g_atoms]
        winding = None if prep.winding is None else prep.winding[g_atoms]
        g_cell = prep.cells[g]
        g_cell_f64 = prep.cells_f64[g]
        g_mask = prep.masks[g]
        g_h_min = g_h_mins[g]
        g_bounds = PeriodicErrorBounds(*(t[g : g + 1] for t in prep.bounds))
        c_np = g_cell_f64.cpu().numpy()
        m_np = g_mask.cpu().numpy()
        import numpy as np

        inv_np = np.linalg.inv(c_np)
        self_bound, inv_norms = _self_image_bound(c_np, inv_np, m_np, k)
        radii = [int(math.floor(self_bound * float(inv_norms[a]) + 1.0)) if m_np[a] else 0 for a in range(3)]
        if math.prod(2 * r + 1 for r in radii) > _MAX_IMAGES:
            raise OverflowError("Periodic kNN image box exceeds 65536 images per pair")

        if g_h_min >= 1e-2 and self_bound <= 1e10:
            max_cut = self_bound * (1.0 + max(1e-5, g_cart_rel_max[g]))
            cur_cut = min(g_probes[g] * 2.0, max_cut)
            local_batch = prep.batch.new_zeros(len(g_atoms))
            solved = False
            for _ in range(12):
                try:
                    idx, sh, cnt = _ranked_probe(
                        g_pos, cur_cut, local_batch, k, g_cell[None], g_mask[None], (original, winding), g_bounds
                    )
                except ValueError:
                    break
                if bool((cnt == k).all()):
                    out_idx[g_atoms] = g_atoms[idx.long()].int()
                    out_shifts[g_atoms] = sh.long()
                    solved = True
                    break
                if cur_cut >= max_cut:
                    break
                cur_cut = min(cur_cut * 2.0, max_cut)
            if solved:
                continue

        g_idx, g_sh = _fallback_graph_tiled(original.double(), g_cell_f64, g_mask, k)
        out_idx[g_atoms] = g_atoms[g_idx.long()].int()
        # The tiled search already returns absolute offsets. Convert to the
        # relative convention consumed by the common CUDA output path.
        if winding is not None:
            g_sh = g_sh - winding[g_idx.long()] + winding[:, None, :]
        out_shifts[g_atoms] = g_sh

    return out_idx, out_shifts


knn_list_pbc, knn_matrix_pbc = cuda_periodic_api(_select, _triton_search_periodic)
