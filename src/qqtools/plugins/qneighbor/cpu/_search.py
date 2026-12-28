"""CPU dense/spatial queries and deterministic incoming-edge selection."""

import math
from itertools import islice, product

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from torch import Tensor

from .._boundary import cutoff_squared_scalar, normalize_max_neighbors

# Keep dense distance storage at 4096 float64 entries per graph.
_DENSE_ATOM_LIMIT = 64
_IMAGE_BLOCK_POINT_LIMIT = 32768
_MAX_PERIODIC_IMAGES = 16_777_216
_DENSITY_SAMPLE_TARGETS = 16
_NEAREST_CANDIDATE_FACTOR = 2
_DISTANCE_TIE_TOLERANCE = 32 * np.finfo(float).eps


def _inputs(
    positions: Tensor, batch: Tensor | None, cutoff: float, cap: int | None
) -> tuple[np.ndarray, np.ndarray, int | None]:
    cap = normalize_max_neighbors(cap, allow_none=True)
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Expected positive finite cutoff and neighbor cap")
    if positions.device.type != "cpu" or positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("Expected CPU positions of shape (N, 3)")
    if not positions.is_floating_point():
        raise ValueError("Expected floating-point positions")
    points = positions.detach().double().numpy()
    if not np.isfinite(points).all():
        raise ValueError("Expected finite positions")
    if batch is None:
        batch_ids = np.zeros(len(points), dtype=np.int64)
    else:
        if batch.device.type != "cpu" or batch.shape != (len(points),) or batch.dtype != torch.long:
            raise ValueError("Expected one CPU int64 batch ID per node")
        batch_ids = batch.numpy()
        if np.any(batch_ids < 0):
            raise ValueError("Expected nonnegative batch IDs")
    return points, batch_ids, cap


def _sqnorm(delta: np.ndarray) -> np.ndarray:
    """Explicit left-to-right IEEE-754 squared Euclidean norm for deterministic cutoff boundaries."""
    return delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1] + delta[:, 2] * delta[:, 2]


def _cap_incoming(target, order, cap):
    if not len(order):
        return order
    sorted_targets = target[order]
    ranks = np.arange(len(order))
    starts = np.maximum.accumulate(np.where(np.r_[True, sorted_targets[1:] != sorted_targets[:-1]], ranks, 0))
    return order[ranks - starts < cap]


def _select(source, target, shifts, squared, cutoff, cap):
    valid = (squared < cutoff * cutoff) & ((source != target) | np.any(shifts != 0, axis=1))
    source, target, shifts, squared = source[valid], target[valid], shifts[valid], squared[valid]
    order = np.lexsort((shifts[:, 2], shifts[:, 1], shifts[:, 0], source, squared, target))
    keep = _cap_incoming(target, order, cap)
    return np.stack((source[keep], target[keep])), shifts[keep]


def _select_csr_uncapped(source, target, shifts, squared, cutoff, n_targets):
    cutoff2 = cutoff_squared_scalar(cutoff, torch.float64)
    valid = (squared < cutoff2) & ((source != target) | np.any(shifts != 0, axis=1))
    source, target, shifts = source[valid], target[valid], shifts[valid]
    if not len(source):
        return (
            np.zeros(n_targets + 1, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty((0, 3), dtype=np.int64),
        )
    order = np.argsort(target, kind="stable")
    source, target, shifts = source[order], target[order], shifts[order]
    counts = np.bincount(target, minlength=n_targets).astype(np.int64, copy=False)
    row_ptr = np.empty(n_targets + 1, dtype=np.int64)
    row_ptr[0] = 0
    np.cumsum(counts, out=row_ptr[1:])
    return (
        row_ptr,
        np.ascontiguousarray(source, dtype=np.int64),
        np.ascontiguousarray(shifts, dtype=np.int64),
    )


def _select_csr(source, target, shifts, squared, cutoff, cap, n_targets):
    if cap is None:
        return _select_csr_uncapped(source, target, shifts, squared, cutoff, n_targets)
    valid = (squared < cutoff * cutoff) & ((source != target) | np.any(shifts != 0, axis=1))
    source, target, shifts, squared = source[valid], target[valid], shifts[valid], squared[valid]
    order = np.lexsort((shifts[:, 2], shifts[:, 1], shifts[:, 0], source, squared, target))
    keep = _cap_incoming(target, order, cap)
    counts = np.bincount(target[keep], minlength=n_targets).astype(np.int64, copy=False)
    row_ptr = np.empty(n_targets + 1, dtype=np.int64)
    row_ptr[0] = 0
    np.cumsum(counts, out=row_ptr[1:])
    return (
        row_ptr,
        np.ascontiguousarray(source[keep], dtype=np.int64),
        np.ascontiguousarray(shifts[keep], dtype=np.int64),
    )


def _open(points, cutoff, cap):
    if len(points) <= _DENSE_ATOM_LIMIT:
        squared = cdist(points, points, metric="sqeuclidean")
        squared[squared >= cutoff * cutoff] = np.inf
        np.fill_diagonal(squared, np.inf)
        # Original source order plus stable sorting resolves equal distances.
        nearest = np.argsort(squared, axis=1, kind="stable")[:, : min(cap, len(points))]
        target, rank = np.nonzero(np.take_along_axis(squared, nearest, axis=1) < cutoff * cutoff)
        return np.stack((nearest[target, rank], target))
    # Each unordered pair is discovered once; both incoming directions share
    # its distance. Unlike periodic search this needs only one tree.
    pairs = cKDTree(points).query_pairs(cutoff, output_type="ndarray")
    target = np.concatenate((pairs[:, 0], pairs[:, 1]))
    source = np.concatenate((pairs[:, 1], pairs[:, 0]))
    delta = points[target] - points[source]
    squared = _sqnorm(delta)
    valid = squared < cutoff * cutoff
    source, target, squared = source[valid], target[valid], squared[valid]
    order = np.lexsort((source, squared, target))
    keep = _cap_incoming(target, order, cap)
    return np.stack((source[keep], target[keep]))


def _open_csr_uncapped(points, cutoff):
    cutoff2 = cutoff_squared_scalar(cutoff, torch.float64)
    n = len(points)
    if n <= _DENSE_ATOM_LIMIT:
        squared = cdist(points, points, metric="sqeuclidean")
        np.fill_diagonal(squared, np.inf)
        mask = squared < cutoff2
        row_ptr = np.empty(n + 1, dtype=np.int64)
        row_ptr[0] = 0
        np.cumsum(mask.sum(axis=1, dtype=np.int64), out=row_ptr[1:])
        return row_ptr, np.ascontiguousarray(np.nonzero(mask)[1], dtype=np.int64)
    pairs = cKDTree(points).query_pairs(cutoff, output_type="ndarray")
    if not len(pairs):
        return np.zeros(n + 1, dtype=np.int64), np.empty(0, dtype=np.int64)
    u, v = pairs[:, 0], pairs[:, 1]
    delta = points[u] - points[v]
    sq = _sqnorm(delta)
    valid = sq < cutoff2
    u, v = u[valid], v[valid]
    if not len(u):
        return np.zeros(n + 1, dtype=np.int64), np.empty(0, dtype=np.int64)
    target = np.concatenate((u, v))
    source = np.concatenate((v, u))
    order = np.argsort(target, kind="stable")
    target, source = target[order], source[order]
    counts = np.bincount(target, minlength=n).astype(np.int64, copy=False)
    row_ptr = np.empty(n + 1, dtype=np.int64)
    row_ptr[0] = 0
    np.cumsum(counts, out=row_ptr[1:])
    return row_ptr, np.ascontiguousarray(source, dtype=np.int64)


def _open_csr(points, cutoff, cap):
    if cap is None:
        return _open_csr_uncapped(points, cutoff)
    n = len(points)
    if n <= _DENSE_ATOM_LIMIT:
        squared = cdist(points, points, metric="sqeuclidean")
        squared[squared >= cutoff * cutoff] = np.inf
        np.fill_diagonal(squared, np.inf)
        # Original source order plus stable sorting resolves equal distances.
        nearest = np.argsort(squared, axis=1, kind="stable")[:, : min(cap, n)]
        mask = np.take_along_axis(squared, nearest, axis=1) < cutoff * cutoff
        row_ptr = np.empty(n + 1, dtype=np.int64)
        row_ptr[0] = 0
        np.cumsum(mask.sum(axis=1, dtype=np.int64), out=row_ptr[1:])
        return row_ptr, np.ascontiguousarray(nearest[mask], dtype=np.int64)
    pairs = cKDTree(points).query_pairs(cutoff, output_type="ndarray")
    if not len(pairs):
        return np.zeros(n + 1, dtype=np.int64), np.empty(0, dtype=np.int64)
    u, v = pairs[:, 0], pairs[:, 1]
    delta = points[u] - points[v]
    sq = _sqnorm(delta)
    valid = sq < cutoff * cutoff
    u, v, sq = u[valid], v[valid], sq[valid]
    if not len(sq):
        return np.zeros(n + 1, dtype=np.int64), np.empty(0, dtype=np.int64)
    target = np.concatenate((u, v))
    source = np.concatenate((v, u))
    squared = np.concatenate((sq, sq))
    order = np.lexsort((source, squared, target))
    keep = _cap_incoming(target, order, cap)
    counts = np.bincount(target[keep], minlength=n).astype(np.int64, copy=False)
    row_ptr = np.empty(n + 1, dtype=np.int64)
    row_ptr[0] = 0
    np.cumsum(counts, out=row_ptr[1:])
    return row_ptr, np.ascontiguousarray(source[keep], dtype=np.int64)


def _periodic_pairs(
    points: np.ndarray,
    ghost_positions: np.ndarray,
    cutoff: float,
    cap: int | None,
    *,
    extra_tie_pad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    tree = cKDTree(ghost_positions)
    if cap is None:
        pairs = cKDTree(points).sparse_distance_matrix(tree, cutoff, output_type="ndarray")
        return pairs["i"], pairs["j"]
    # Sampling chooses a cost strategy only. Both query paths are exact;
    # sampling every target would duplicate much of a sparse query's cost.
    sample_targets = np.linspace(0, len(points) - 1, min(_DENSITY_SAMPLE_TARGETS, len(points)), dtype=np.int64)
    candidate_counts = tree.query_ball_point(points[sample_targets], cutoff, return_length=True)
    if candidate_counts.mean() <= _NEAREST_CANDIDATE_FACTOR * cap + 1:
        pairs = cKDTree(points).sparse_distance_matrix(tree, cutoff, output_type="ndarray")
        return pairs["i"], pairs["j"]
    return _nearest_pairs(tree, points, cutoff, cap, extra_tie_pad=extra_tie_pad)


def _nearest_pairs(
    tree: cKDTree,
    points: np.ndarray,
    cutoff: float,
    cap: int,
    *,
    extra_tie_pad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    # Allow for one excluded zero-image self and one extra distance boundary.
    query_size = min(cap + 2, tree.n)
    distances, nearest_indices = tree.query(points, k=query_size, distance_upper_bound=np.nextafter(cutoff, np.inf))
    distances = distances.reshape(len(points), query_size)
    nearest_indices = nearest_indices.reshape(len(points), query_size)
    target, slot = np.nonzero(nearest_indices < tree.n)
    ghost_indices = nearest_indices[target, slot]
    if query_size == tree.n:
        return target, ghost_indices

    boundary_distance, previous_distance = distances[:, -1], distances[:, -2]
    is_finite = np.isfinite(boundary_distance)
    is_tied = np.zeros(len(points), dtype=bool)
    finite_boundary = boundary_distance[is_finite]
    roundoff_margin = _DISTANCE_TIE_TOLERANCE * np.maximum(1, finite_boundary) + extra_tie_pad
    is_tied[is_finite] = finite_boundary <= previous_distance[is_finite] + roundoff_margin
    tied_targets = np.flatnonzero(is_tied)
    if len(tied_targets):
        # KDTree does not guarantee source/offset order within distance ties.
        # Include the whole boundary shell, then let _select order it exactly.
        radii = np.nextafter(
            boundary_distance[tied_targets]
            + _DISTANCE_TIE_TOLERANCE * np.maximum(1, boundary_distance[tied_targets])
            + extra_tie_pad,
            np.inf,
        )
        neighbors = tree.query_ball_point(points[tied_targets], radii)
        lengths = np.fromiter(map(len, neighbors), dtype=np.int64)
        keep = ~is_tied[target]
        target = np.concatenate((target[keep], np.repeat(tied_targets, lengths)))
        ghost_indices = np.concatenate((ghost_indices[keep], np.concatenate(neighbors).astype(np.int64)))
    return target, ghost_indices


def _periodic_candidates(points, cell, flags, cutoff, cap):
    inverse = np.linalg.inv(cell)
    # Anchor per-graph coordinates before fractional wrapping so pure rigid
    # translations never suffer cancellation in `points - winding @ cell`.
    pos_lo = points.min(axis=0)
    pos_hi = points.max(axis=0)
    anchor = np.maximum(pos_lo, 0.0) + np.minimum(pos_hi, 0.0)
    anchored = points - anchor
    winding_float = np.where(flags, np.floor(anchored @ inverse), 0)
    if np.any(np.abs(winding_float) >= 2**62):
        raise ValueError("Periodic winding exceeds supported int64 range")
    winding = winding_float.astype(np.int64)
    wrapped = anchored - winding @ cell
    eps = np.finfo(float).eps
    c_abs = np.abs(cell)
    b_abs = np.abs(inverse)
    inv_norms = np.linalg.norm(inverse, axis=0)
    max_w = np.where(flags, np.abs(winding).max(axis=0), 0.0)
    w_cart_err = 8.0 * eps * (max_w @ c_abs)
    anchor_err = np.where(anchor != 0.0, 2.0 * eps * np.maximum(pos_hi - pos_lo, 0.0), 0.0)
    cutoff_err = 16.0 * eps * cutoff
    # Project componentwise wrapping/anchoring errors onto reciprocal axes so
    # large open-axis coordinates never inflate periodic image extents.
    plane_pad_frac = 8.0 * eps * (max_w @ (c_abs @ b_abs)) + (anchor_err @ b_abs) + cutoff_err * inv_norms
    # Reciprocal face distances bound all images, including skewed cells and
    # multiple images per atom. Nonperiodic axes are never replicated.
    extent_float = np.where(flags, np.ceil(cutoff * inv_norms + plane_pad_frac), 0)
    if not np.isfinite(extent_float).all() or np.any(extent_float >= 2**62):
        raise ValueError("Periodic image range exceeds supported int64 range")
    extent = extent_float.astype(np.int64)
    axis_lens = [2 * int(n) + 1 if flag else 1 for n, flag in zip(extent, flags)]
    if max(axis_lens) > _MAX_PERIODIC_IMAGES or math.prod(axis_lens) > _MAX_PERIODIC_IMAGES:
        raise ValueError("Periodic image range exceeds supported image budget")
    # Ghost construction `wrapped - image @ cell` can round on any Cartesian axis
    # touched by periodic lattice vectors (keep separate from reciprocal image extent).
    periodic_cart_active = np.any(c_abs[flags] != 0.0, axis=0)
    ghost_round_err = np.where(periodic_cart_active, 2.0 * eps * np.abs(wrapped).max(axis=0), 0.0)
    cart_pad = w_cart_err + anchor_err + ghost_round_err + cutoff_err
    kdtree_pad = float(np.linalg.norm(w_cart_err + anchor_err + ghost_round_err)) + cutoff_err
    search_cutoff = cutoff + kdtree_pad
    low, high = wrapped.min(axis=0) - (cutoff + cart_pad), wrapped.max(axis=0) + (cutoff + cart_pad)
    image_iter = product(*(range(-int(n), int(n) + 1) if flag else (0,) for n, flag in zip(extent, flags)))
    ghost_parts, source_parts, shift_parts = [], [], []
    # Bound expanded-coordinate temporaries; do not materialize the entire
    # image lattice before pruning, especially for strongly skewed cells.
    image_block_size = max(1, _IMAGE_BLOCK_POINT_LIMIT // len(points))
    while image_block := list(islice(image_iter, image_block_size)):
        image_offsets = np.asarray(image_block, dtype=np.int64)
        # Preserve the original per-image matrix multiplication's rounding.
        translations = np.asarray([image @ cell for image in image_offsets])
        expanded = wrapped[None, :, :] - translations[:, None, :]
        keep = np.all((expanded >= low) & (expanded <= high), axis=2)
        image_id, source_id = np.nonzero(keep)
        if len(source_id):
            ghost_parts.append(expanded[keep])
            source_parts.append(source_id)
            shift_parts.append(image_offsets[image_id])
    ghost_positions = np.concatenate(ghost_parts)
    sources = np.concatenate(source_parts)
    images = np.concatenate(shift_parts)
    target, ghost_indices = _periodic_pairs(
        wrapped, ghost_positions, search_cutoff, cap, extra_tie_pad=2.0 * kdtree_pad
    )
    source = sources[ghost_indices]
    shifts = images[ghost_indices] + winding[source] - winding[target]
    delta = (points[target] - points[source]) + shifts.astype(np.float64) @ cell
    return source, target, shifts, _sqnorm(delta)


def _periodic(points, cell, flags, cutoff, cap):
    if not np.any(flags):
        edge = _open(points, cutoff, cap)
        return edge, np.zeros((edge.shape[1], 3), dtype=np.int64)
    source, target, shifts, squared = _periodic_candidates(points, cell, flags, cutoff, cap)
    return _select(source, target, shifts, squared, cutoff, cap)


def _periodic_csr(points, cell, flags, cutoff, cap):
    if not np.any(flags):
        row_ptr, edge_src = _open_csr(points, cutoff, cap)
        return row_ptr, edge_src, np.zeros((len(edge_src), 3), dtype=np.int64)
    source, target, shifts, squared = _periodic_candidates(points, cell, flags, cutoff, cap)
    return _select_csr(source, target, shifts, squared, cutoff, cap, len(points))


def _graph_neighbors(points, graph, cutoff, cap, cells, masks):
    if masks is None:
        return _open(points, cutoff, cap), None
    flags = masks[0 if len(masks) == 1 else graph]
    cell = cells[0 if len(cells) == 1 else graph] if cells is not None else None
    return _periodic(points, cell, flags, cutoff, cap)


def _graph_neighbors_csr(points, graph, cutoff, cap, cells, masks):
    if masks is None:
        row_ptr, edge_src = _open_csr(points, cutoff, cap)
        return row_ptr, edge_src, None
    flags = masks[0 if len(masks) == 1 else graph]
    cell = cells[0 if len(cells) == 1 else graph] if cells is not None else None
    return _periodic_csr(points, cell, flags, cutoff, cap)


def _assemble(points, batch_ids, cutoff, cap, cells=None, masks=None) -> tuple[Tensor, Tensor | None]:
    if not len(batch_ids):
        edge = torch.empty((2, 0), dtype=torch.long)
        return edge, edge.new_empty((0, 3)) if masks is not None else None

    if np.all(batch_ids == batch_ids[0]):
        edge, shift = _graph_neighbors(points, batch_ids[0], cutoff, cap, cells, masks)
        return torch.from_numpy(edge), torch.from_numpy(shift) if shift is not None else None

    # Stable grouping preserves original source order for equal-distance neighbors.
    indices = np.argsort(batch_ids, kind="stable")
    sorted_ids = batch_ids[indices]
    boundaries = np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1
    edges, shifts = [], []
    for index in np.split(indices, boundaries):
        edge, shift = _graph_neighbors(points[index], batch_ids[index[0]], cutoff, cap, cells, masks)
        edges.append(index[edge])
        if shift is not None:
            shifts.append(shift)
    edge = np.concatenate(edges, axis=1)
    order = np.argsort(edge[1], kind="stable")
    sorted_edges = torch.from_numpy(edge[:, order].copy())
    sorted_shifts = torch.from_numpy(np.concatenate(shifts)[order]) if shifts else None
    return sorted_edges, sorted_shifts


def _csr_to_coo(row_ptr: Tensor, edge_src: Tensor) -> Tensor:
    n = row_ptr.shape[0] - 1
    dst = torch.repeat_interleave(
        torch.arange(n, device=row_ptr.device, dtype=torch.long),
        row_ptr[1:] - row_ptr[:-1],
    )
    return torch.stack((edge_src, dst))


def _assemble_csr(points, batch_ids, cutoff, cap, cells=None, masks=None) -> tuple[Tensor, Tensor, Tensor | None]:
    n = len(batch_ids)
    if not n:
        row_ptr = torch.zeros(1, dtype=torch.long, device="cpu")
        edge_src = torch.empty(0, dtype=torch.long, device="cpu")
        offsets = torch.empty((0, 3), dtype=torch.long, device="cpu") if masks is not None else None
        return row_ptr, edge_src, offsets

    if np.all(batch_ids == batch_ids[0]):
        row_ptr, edge_src, shift = _graph_neighbors_csr(points, batch_ids[0], cutoff, cap, cells, masks)
        return (
            torch.from_numpy(row_ptr),
            torch.from_numpy(edge_src),
            torch.from_numpy(shift) if shift is not None else None,
        )

    # Fast path for grouped non-decreasing batch IDs (preserves non-contiguous IDs too).
    if np.all(batch_ids[1:] >= batch_ids[:-1]):
        boundaries = np.flatnonzero(batch_ids[1:] != batch_ids[:-1]) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [n]))
        row_ptr = np.empty(n + 1, dtype=np.int64)
        row_ptr[0] = 0
        src_parts, shift_parts = [], []
        edge_offset = 0
        for start, end in zip(starts, ends):
            ptr_g, src_g, shift_g = _graph_neighbors_csr(points[start:end], batch_ids[start], cutoff, cap, cells, masks)
            row_ptr[start + 1 : end + 1] = ptr_g[1:] + edge_offset
            edge_offset += int(ptr_g[-1])
            src_parts.append(src_g + start)
            if shift_g is not None:
                shift_parts.append(shift_g)
        edge_src = np.concatenate(src_parts)
        offsets = torch.from_numpy(np.concatenate(shift_parts)) if shift_parts else None
        return torch.from_numpy(row_ptr), torch.from_numpy(edge_src), offsets

    # Interleaved or decreasing batch IDs: scatter per-graph CSR rows directly into target order.
    indices = np.argsort(batch_ids, kind="stable")
    sorted_ids = batch_ids[indices]
    boundaries = np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1
    counts = np.empty(n, dtype=np.int64)
    graph_results = []
    for index in np.split(indices, boundaries):
        ptr_g, src_g, shift_g = _graph_neighbors_csr(points[index], batch_ids[index[0]], cutoff, cap, cells, masks)
        deg_g = np.diff(ptr_g)
        counts[index] = deg_g
        graph_results.append((index, ptr_g, deg_g, src_g, shift_g))

    row_ptr = np.empty(n + 1, dtype=np.int64)
    row_ptr[0] = 0
    np.cumsum(counts, out=row_ptr[1:])
    total = int(row_ptr[-1])
    edge_src = np.empty(total, dtype=np.int64)
    offsets = np.empty((total, 3), dtype=np.int64) if masks is not None else None
    for index, ptr_g, deg_g, src_g, shift_g in graph_results:
        if not len(src_g):
            continue
        t_global = np.repeat(index, deg_g)
        ranks = np.arange(len(src_g), dtype=np.int64) - np.repeat(ptr_g[:-1], deg_g)
        dest = row_ptr[t_global] + ranks
        edge_src[dest] = index[src_g]
        if offsets is not None:
            offsets[dest] = shift_g
    return (
        torch.from_numpy(row_ptr),
        torch.from_numpy(edge_src),
        torch.from_numpy(offsets) if offsets is not None else None,
    )
