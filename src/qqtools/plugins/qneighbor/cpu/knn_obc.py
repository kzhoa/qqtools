"""Exact open kNN with fast-path SciPy KDTree queries and tie repair."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .._knn import compact as to_coo
from .._knn import open_api, prepare

_TIE_MARGIN = 1.0 + 1e-13


def _nearest(points, degree):
    n = len(points)
    if n <= 128 or (n <= 1024 and degree * 2 >= n):
        distances = cdist(points, points, metric="sqeuclidean")
        np.fill_diagonal(distances, np.inf)
        return np.argsort(distances, axis=1, kind="stable")[:, :degree]
    tree = cKDTree(points)
    workers = max(1, torch.get_num_threads())
    result = np.empty((n, degree), dtype=np.int32)
    width = min(n, degree + 2)
    chunk = max(1, 262144 // width)
    for start in range(0, n, chunk):
        rows = points[start : start + chunk]
        dists, ids = tree.query(rows, k=width, workers=workers)
        if width == 1:
            dists = dists[:, None]
            ids = ids[:, None]
        if np.any(ids >= n) or not np.isfinite(dists).all():
            raise OverflowError("SciPy could not represent a neighbor distance")
        row_ids = np.arange(start, start + len(rows))
        # When self is slot 0 and every consecutive Euclidean distance is strictly
        # separated beyond sqrt roundoff, exact float64 squared order is guaranteed.
        clean = (ids[:, 0] == row_ids) & np.all(dists[:, 1:] > dists[:, :-1] * _TIE_MARGIN, axis=1)
        if np.all(clean):
            result[start : start + len(rows)] = ids[:, 1 : degree + 1]
            continue
        if np.any(clean):
            result[start : start + len(rows)][clean] = ids[clean, 1 : degree + 1]
        dirty = np.flatnonzero(~clean)
        d_rows = rows[dirty]
        d_ids = ids[dirty]
        delta = points[d_ids] - d_rows[:, None]
        squared = (delta * delta).sum(-1)
        squared[d_ids == row_ids[dirty, None]] = np.inf
        order = np.lexsort((d_ids, squared))
        result[start + dirty] = np.take_along_axis(d_ids, order[:, :degree], axis=1)
        if width < n:
            # A tie spanning the extra result can hide smaller source IDs.
            boundary = np.take_along_axis(squared, order[:, degree - 1 : degree + 1], axis=1)
            for local_i in np.flatnonzero(boundary[:, 0] == boundary[:, 1]):
                row = int(dirty[local_i])
                distances = cdist(rows[row : row + 1], points, metric="sqeuclidean")[0]
                distances[start + row] = np.inf
                result[start + row] = np.argsort(distances, kind="stable")[:degree]
    return result


def _select(positions, k, batch, fill_value, num_graphs, validate, *, compact=False):
    pos, labels, indices, counts = prepare(
        positions, k, batch, "cpu", fill_value, num_graphs, validate, compact=compact, double=True
    )
    n = len(pos)
    if n == 0 or indices.shape[1] == 0:
        return to_coo(indices, counts) if compact else (indices, counts)
    pos_np = pos.numpy()
    lbl_np = labels.numpy()
    idx_np = indices.numpy()
    cnt_np = counts.numpy()

    if batch is None or np.all(lbl_np == lbl_np[0]):
        degree = min(n - 1, indices.shape[1])
        if degree > 0:
            idx_np[:, :degree] = _nearest(pos_np, degree)
            cnt_np[:] = degree
        return to_coo(indices, counts) if compact else (indices, counts)

    if np.all(lbl_np[1:] >= lbl_np[:-1]):
        splits = np.flatnonzero(np.diff(lbl_np)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [n]))
        for s, e in zip(starts.tolist(), ends.tolist()):
            degree = min(e - s - 1, indices.shape[1])
            if degree > 0:
                idx_np[s:e, :degree] = s + _nearest(pos_np[s:e], degree)
                cnt_np[s:e] = degree
        return to_coo(indices, counts) if compact else (indices, counts)

    order = np.argsort(lbl_np, kind="stable")
    for ids in np.split(order, np.flatnonzero(np.diff(lbl_np[order])) + 1):
        degree = min(len(ids) - 1, indices.shape[1])
        if degree > 0:
            idx_np[ids, :degree] = ids[_nearest(pos_np[ids], degree)]
            cnt_np[ids] = degree
    return to_coo(indices, counts) if compact else (indices, counts)


knn_list_obc, knn_matrix_obc = open_api(_select)
