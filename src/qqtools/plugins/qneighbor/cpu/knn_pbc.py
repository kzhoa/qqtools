"""Adaptive-cutoff SciPy KDTree periodic kNN on CPU."""

import math
from itertools import islice, product

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor

from .._knn import compact, prepare
from .._knn_pbc import _MAX_IMAGES, _U64, _geometric_mean, _metadata, _row, _self_image_bound, periodic_error_bounds
from .knn_obc import _select as _open_select

_IMAGE_BLOCK_POINTS = 32768
_KDTREE_REL_EPS = 1e-13


def _expand_ghosts(
    wrapped: np.ndarray, cell: np.ndarray, mask: np.ndarray, extent: np.ndarray, low: np.ndarray, high: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(wrapped)
    image_iter = product(*(range(-int(e), int(e) + 1) if active else (0,) for e, active in zip(extent, mask)))
    block_size = max(1, _IMAGE_BLOCK_POINTS // n)
    ghost_parts, src_parts, img_parts = [], [], []
    while block := list(islice(image_iter, block_size)):
        offsets = np.asarray(block, dtype=np.int64)
        translations = offsets.astype(np.float64) @ cell
        # Ghost position p_ghost = p_src - img @ cell so p_target - p_ghost = p_target - p_src + img @ cell.
        expanded = wrapped[None, :, :] - translations[:, None, :]
        keep = np.all((expanded >= low) & (expanded <= high), axis=2)
        img_id, src_id = np.nonzero(keep)
        if len(src_id):
            ghost_parts.append(expanded[keep])
            src_parts.append(src_id.astype(np.int32))
            img_parts.append(offsets[img_id])
    if not ghost_parts:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.int32),
            np.empty((0, 3), dtype=np.int64),
        )
    return np.concatenate(ghost_parts), np.concatenate(src_parts), np.concatenate(img_parts)


def _periodic_graph_cpu(
    points: np.ndarray, cell: np.ndarray, mask: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    if not np.isfinite(cell).all() or int(np.linalg.matrix_rank(cell)) != 3:
        raise ValueError("Expected a finite nonsingular cell")
    inv = np.linalg.inv(cell)
    self_bound, inv_norms = _self_image_bound(cell, inv, mask, k)
    # Validate the documented cell image-box limit before applying rounding margins
    # so conservative padding never shrinks the supported cell geometry range.
    cell_radii = [int(math.floor(self_bound * float(inv_norms[a]) + 1.0)) if mask[a] else 0 for a in range(3)]
    if math.prod(2 * r + 1 for r in cell_radii) > _MAX_IMAGES:
        raise OverflowError("Periodic kNN image box exceeds 65536 images per pair")
    n = len(points)
    if n == 0:
        return np.empty((0, k), dtype=np.int32), np.empty((0, k, 3), dtype=np.int64)

    scale = np.abs(points).max(axis=0) @ np.abs(inv)
    if not np.isfinite(scale).all() or float(scale.max()) * float(np.linalg.cond(cell)) > 2**46:
        raise OverflowError("Unwrapped coordinates exceed the safe fractional range")

    # Anchor toward zero before wrapping so pure translations along nonperiodic
    # or periodic axes do not inflate wrapping errors or pruning margins.
    pos_lo = points.min(axis=0)
    pos_hi = points.max(axis=0)
    anchor = np.maximum(pos_lo, 0.0) + np.minimum(pos_hi, 0.0)
    has_anchor = anchor != 0.0
    anchor_span = np.where(has_anchor, np.maximum(pos_hi - pos_lo, 0.0), 0.0)
    shifted = points - anchor

    frac_init = shifted @ inv
    # Center the cell at zero so a small negative coordinate keeps its low bits.
    winding = np.where(mask, np.rint(frac_init), 0.0).astype(np.int64)
    wrapped = shifted - winding.astype(np.float64) @ cell
    frac_wrap = wrapped @ inv
    dw = np.where(mask, np.rint(frac_wrap), 0.0).astype(np.int64)
    if np.any(dw):
        winding = winding + dw
        wrapped = shifted - winding.astype(np.float64) @ cell
        frac_wrap = wrapped @ inv

    heights = 1.0 / inv_norms
    max_winding = np.abs(winding).max(axis=0).astype(np.float64)
    max_wrapped = np.abs(wrapped).max(axis=0)
    frac_abs_max = np.abs(frac_wrap).max(axis=0)
    has_winding_cart = (max_winding * mask.astype(np.float64)) @ np.abs(cell) > 0.0
    is_wrapped_modified = has_anchor | has_winding_cart
    bounds = periodic_error_bounds(
        cells_f64=torch.from_numpy(cell)[None],
        inv=torch.from_numpy(inv)[None],
        inv_norms=torch.from_numpy(inv_norms)[None],
        heights_f64=torch.from_numpy(heights)[None],
        masks=torch.from_numpy(mask)[None],
        base_shift_bound=torch.from_numpy(2.0 * max_winding + 1.0)[None],
        max_winding=torch.from_numpy(max_winding)[None],
        max_wrapped=torch.from_numpy(max_wrapped)[None],
        frac_abs_max=torch.from_numpy(frac_abs_max)[None],
        anchor_span=torch.from_numpy(anchor_span)[None],
        is_wrapped_modified=torch.from_numpy(is_wrapped_modified)[None],
        frac_overshoot=torch.zeros((1, 3), dtype=torch.float64, device="cpu"),
        unit_roundoff=_U64,
    )
    plane_abs = bounds.plane_abs[0].numpy()
    plane_rel = bounds.plane_rel[0].numpy()
    wrap_abs = bounds.wrap_abs[0].numpy()
    cart_rel = bounds.cart_rel[0].numpy()
    euc_abs = float(np.linalg.norm(wrap_abs))
    euc_rel = float(np.linalg.norm(cart_rel)) + _KDTREE_REL_EPS

    # Check if the worst-case self_bound image box fits when needed; compute tight probe cutoff first.
    if n == 1:
        cutoff = self_bound
    else:
        span = np.maximum(wrapped.max(axis=0) - wrapped.min(axis=0), 1e-6)
        eff = np.where(mask, heights, span)
        probe = 1.6 * _geometric_mean(eff) * ((3.0 * (k + 1)) / (4.0 * math.pi * n)) ** (1.0 / 3.0)
        cutoff = min(self_bound, max(probe, self_bound * 1e-12))

    out_src = np.empty((n, k), dtype=np.int32)
    out_img = np.empty((n, k, 3), dtype=np.int64)
    remaining = np.arange(n, dtype=np.int64)
    workers = max(1, torch.get_num_threads())

    while len(remaining) > 0:
        is_final = cutoff >= self_bound
        extent = np.where(mask, np.floor((cutoff + plane_abs + plane_rel * cutoff) * inv_norms + 1.0), 0.0).astype(
            np.int64
        )
        q_pts = wrapped[remaining]
        pad = (cutoff + wrap_abs + cart_rel * cutoff) * (1.0 + 1e-12)
        low = q_pts.min(axis=0) - pad
        high = q_pts.max(axis=0) + pad
        ghost_pos, ghost_src, ghost_img = _expand_ghosts(wrapped, cell, mask, extent, low, high)

        if len(ghost_pos) <= k:
            if is_final:
                raise OverflowError("Periodic squared distance overflow")
            cutoff = min(cutoff * 2.0, self_bound)
            continue

        tree = cKDTree(ghost_pos)
        width = min(len(ghost_pos), k + 2)
        if is_final:
            dists, gids = tree.query(q_pts, k=width, workers=workers)
        else:
            dists, gids = tree.query(q_pts, k=width, distance_upper_bound=np.nextafter(cutoff, np.inf), workers=workers)
        if width == 1:
            dists = dists[:, None]
            gids = gids[:, None]

        m = len(remaining)
        ng = len(ghost_pos)
        zero_img = np.all(ghost_img == 0, axis=1)
        valid_slot = gids < ng
        safe_gids = np.where(valid_slot, gids, 0)
        cand_src = ghost_src[safe_gids]
        is_self = valid_slot & (cand_src == remaining[:, None]) & zero_img[safe_gids]

        # Fast path: slot 0 is self, slots 1..k are valid and strictly below cutoff,
        # and all consecutive distances (including boundary slot k+1 if present) are strictly separated.
        if width >= k + 1:
            strict_sep = (euc_rel < 0.5) & np.all(
                (1.0 - euc_rel) * dists[:, 1:] > (1.0 + euc_rel) * dists[:, :-1] + 2.0 * euc_abs, axis=1
            )
            kth_ok = valid_slot[:, k] & (is_final | (dists[:, k] + 2.0 * (euc_abs + euc_rel * dists[:, k]) < cutoff))
            clean = is_self[:, 0] & kth_ok & strict_sep & np.all(np.isfinite(dists[:, : k + 1]), axis=1)
        else:
            clean = np.zeros(m, dtype=bool)

        done_mask = np.zeros(m, dtype=bool)
        if np.any(clean):
            c_rows = remaining[clean]
            c_gids = gids[clean, 1 : k + 1]
            c_src = ghost_src[c_gids]
            out_src[c_rows] = c_src
            out_img[c_rows] = ghost_img[c_gids] + winding[c_src] - winding[c_rows, None, :]
            done_mask[clean] = True

        dirty_local = np.flatnonzero(~clean)
        for li in dirty_local.tolist():
            t = int(remaining[li])
            row_valid = valid_slot[li] & (~is_self[li])
            if not is_final and int(row_valid.sum()) < k:
                continue
            v_gids = gids[li, row_valid]
            if len(v_gids) < k:
                if is_final:
                    raise OverflowError("Periodic squared distance overflow")
                continue
            # Bound the ball in the same coordinates used by the tree. A distance
            # recomputed from the original positions can round all the way to zero.
            tree_dist = dists[li, row_valid]
            dk = tree_dist[k - 1]
            radius = dk + 2.0 * (euc_abs + euc_rel * dk)
            if not is_final and radius >= cutoff:
                continue
            if len(tree_dist) > k and tree_dist[k] <= radius and width < ng:
                ball = np.asarray(tree.query_ball_point(wrapped[t], np.nextafter(radius, np.inf)), dtype=np.int64)
                ball = ball[~((ghost_src[ball] == t) & zero_img[ball])]
                # Never discard known candidates if the tree rounds a boundary differently.
                v_gids = np.union1d(v_gids, ball)
            v_src = ghost_src[v_gids]
            v_shift = ghost_img[v_gids] + winding[v_src] - winding[t]
            delta = points[t] - points[v_src] + v_shift @ cell
            sq = np.einsum("ij,ij->i", delta, delta)
            if not np.isfinite(sq).all():
                raise OverflowError("Periodic squared distance overflow")
            pick = np.lexsort((v_shift[:, 2], v_shift[:, 1], v_shift[:, 0], v_src, sq))[:k]
            out_src[t] = v_src[pick]
            out_img[t] = v_shift[pick]
            done_mask[li] = True

        remaining = remaining[~done_mask]
        if len(remaining) > 0:
            if is_final:
                raise OverflowError("Periodic squared distance overflow")
            cutoff = min(cutoff * 2.0, self_bound)

    return out_src, out_img


def _select(positions, k, batch, cell, pbc, fill_value, num_graphs, validate):
    pos, labels, indices, counts = prepare(positions, k, batch, "cpu", fill_value, num_graphs, validate, double=True)
    k = indices.shape[1]
    shifts = labels.new_zeros((*indices.shape, 3))
    masks = (
        torch.full((1, 3), pbc, device=pos.device, dtype=torch.bool)
        if isinstance(pbc, bool)
        else _metadata(pbc, (3,), pos.device, "PBC").bool()
    )
    cells = None if cell is None else _metadata(cell, (3, 3), pos.device, "cell").double()
    pos_np = pos.numpy()
    idx_np = indices.numpy()
    cnt_np = counts.numpy()
    sh_np = shifts.numpy()

    for graph in labels.unique().tolist() or [0]:
        mask = _row(masks, graph, "PBC")
        ids = (labels == graph).nonzero(as_tuple=True)[0]
        if not bool(mask.any()):
            local, degree = _open_select(pos[ids], k, None, -1, None, False)
            if len(ids):
                indices[ids] = torch.where(local >= 0, ids[local.long()], fill_value).int()
                counts[ids] = degree
            continue
        if cells is None:
            raise ValueError("Periodic kNN requires a cell")
        lattice = _row(cells, graph, "cell").numpy()
        ids_np = ids.numpy()
        src_local, sh_local = _periodic_graph_cpu(pos_np[ids_np], lattice, mask.numpy(), k)
        if len(ids_np):
            idx_np[ids_np] = ids_np[src_local].astype(np.int32)
            sh_np[ids_np] = sh_local
            cnt_np[ids_np] = k
    return indices, counts, shifts


@torch.no_grad()
def knn_list_pbc(
    positions: Tensor, k: int, batch: Tensor | None = None, *, cell: Tensor | None = None, pbc: Tensor | bool = True
) -> tuple[Tensor, Tensor]:
    """Return int64 edges and image offsets, including nonzero self images."""
    return compact(*_select(positions, k, batch, cell, pbc, -1, None, True))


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
    indices, counts, shifts = _select(positions, k, batch, cell, pbc, fill_value, num_graphs, validate)
    if bool(((shifts < -(2**31)) | (shifts >= 2**31)).any()):
        raise OverflowError("Periodic shifts exceed int32 range")
    return indices, shifts.int(), counts
