"""CPU periodic neighbor search using explicit images and SciPy KDTree."""

import numpy as np
import torch
from torch import Tensor

from .._boundary import normalize_max_neighbors, validate_fill_value
from ._search import _assemble, _assemble_csr, _csr_to_coo, _inputs


def _validate_pbc_inputs(
    positions: Tensor,
    cutoff: float,
    batch: Tensor | None,
    max_neighbors: int | None,
    cell: Tensor | None,
    pbc: Tensor | bool,
    *,
    validate_all_masks_when_empty: bool = False,
):
    points, ids, cap = _inputs(positions, batch, cutoff, max_neighbors)
    if isinstance(pbc, bool):
        masks = np.full((1, 3), pbc, dtype=bool)
    elif (
        isinstance(pbc, Tensor)
        and pbc.device.type == "cpu"
        and pbc.ndim in (1, 2)
        and pbc.shape[-1] == 3
        and pbc.numel()
    ):
        masks = pbc.detach().bool().numpy().reshape(-1, 3)
    else:
        raise ValueError("Expected a Boolean or CPU PBC mask of shape (3,) or (B, 3)")
    if len(ids) and len(masks) != 1 and ids.max() >= len(masks):
        raise ValueError("Missing PBC metadata for a batch graph")
    cells = None
    if cell is not None:
        if cell.device.type != "cpu" or cell.ndim not in (2, 3) or cell.shape[-2:] != (3, 3) or not cell.numel():
            raise ValueError("Expected CPU cell metadata of shape (3, 3) or (B, 3, 3)")
        cells = cell.detach().double().numpy().reshape(-1, 3, 3)
        if len(ids) and len(cells) != 1 and ids.max() >= len(cells):
            raise ValueError("Missing cell metadata for a batch graph")
    if len(ids):
        graphs = np.unique(ids)
    elif validate_all_masks_when_empty:
        n_graphs = len(masks) if len(masks) > 1 else (len(cells) if cells is not None else 1)
        graphs = range(n_graphs)
    else:
        graphs = [0]
    for graph in graphs:
        if masks[0 if len(masks) == 1 else graph].any():
            if cells is None:
                raise ValueError("Periodic graphs require cell metadata")
            if len(cells) != 1 and graph >= len(cells):
                raise ValueError("Missing cell metadata for a batch graph")
            lattice = cells[0 if len(cells) == 1 else graph]
            if not np.isfinite(lattice).all() or np.linalg.matrix_rank(lattice) != 3:
                raise ValueError("Periodic graphs require finite nonsingular cells")
    return points, ids, cap, cells, masks


def neighbor_list_pbc(
    positions: Tensor,
    cutoff: float,
    batch: Tensor | None = None,
    max_neighbors: int | None = 32,
    *,
    cell: Tensor | None = None,
    pbc: Tensor | bool = True,
) -> tuple[Tensor, Tensor]:
    """Build incoming CPU edges and integer periodic offsets.

    Args:
        positions: Finite floating-point CPU coordinates (N, 3).
        cutoff: Strict positive distance cutoff; may exceed cell dimensions.
        batch: Optional nonnegative CPU int64 graph IDs; defaults to a single
            graph and may be interleaved.
        max_neighbors: Positive incoming cap per target (default 32), or
            ``None`` for uncapped radius search.
        cell: CPU row-vector lattice (3, 3) or (B, 3, 3). Periodic
            graphs require finite nonsingular cells, including partial PBC.
        pbc: True for full PBC (default), False for OBC, or CPU axis flags
            (3,) / (B, 3).

    Returns:
        Int64 CPU (edge_index, offsets), shapes (2, E) and (E, 3).
        Displacement is pos[target] - pos[source] + offsets @ cell.
        When ``max_neighbors`` is an integer, results are sorted by target,
        float64 squared distance, source, offset. Only the zero-image self
        edge is excluded. All-false PBC needs no cell.
    """
    points, ids, cap, cells, masks = _validate_pbc_inputs(positions, cutoff, batch, max_neighbors, cell, pbc)
    if cap is None:
        row_ptr, edge_src, offsets = _assemble_csr(points, ids, cutoff, None, cells, masks)
        return _csr_to_coo(row_ptr, edge_src), offsets
    return _assemble(points, ids, cutoff, cap, cells, masks)


def neighbor_csr_pbc(
    positions: Tensor,
    cutoff: float,
    batch: Tensor | None = None,
    max_neighbors: int | None = 32,
    *,
    cell: Tensor | None = None,
    pbc: Tensor | bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build incoming CPU periodic neighbors in direct target-major CSR format.

    Args:
        positions: Finite floating-point CPU coordinates (N, 3).
        cutoff: Strict positive distance cutoff; may exceed cell dimensions.
        batch: Optional nonnegative CPU int64 graph IDs; defaults to a single
            graph and may be interleaved.
        max_neighbors: Positive incoming cap per target (default 32), or
            ``None`` for uncapped radius search.
        cell: CPU row-vector lattice (3, 3) or (B, 3, 3). Periodic
            graphs require finite nonsingular cells, including partial PBC.
        pbc: True for full PBC (default), False for OBC, or CPU axis flags
            (3,) / (B, 3).

    Returns:
        Tuple of int64 CPU ``(row_ptr, edge_src, cell_offsets)`` with shapes
        ``(N + 1,)``, ``(E,)``, and ``(E, 3)``. Displacement is
        ``pos[target] - pos[source] + cell_offsets @ cell``.
    """
    points, ids, cap, cells, masks = _validate_pbc_inputs(
        positions, cutoff, batch, max_neighbors, cell, pbc, validate_all_masks_when_empty=True
    )
    row_ptr, edge_src, offsets = _assemble_csr(points, ids, cutoff, cap, cells, masks)
    return row_ptr, edge_src, offsets


def neighbor_matrix_pbc(
    positions: Tensor,
    cutoff: float,
    batch: Tensor | None = None,
    max_neighbors: int = 32,
    *,
    cell: Tensor | None = None,
    pbc: Tensor | bool = True,
    fill_value: int = -1,
    num_graphs: int | None = None,
    validate: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build fixed-shape padded (N, max_neighbors) CPU PBC neighbor matrix."""
    del num_graphs, validate
    k = normalize_max_neighbors(max_neighbors, allow_none=False)
    fill_val = validate_fill_value(fill_value)
    edges, offsets = neighbor_list_pbc(positions, cutoff, batch, k, cell=cell, pbc=pbc)
    n = len(positions)
    nbr_idx = torch.full((n, k), fill_val, dtype=torch.int32)
    nbr_shifts = torch.zeros((n, k, 3), dtype=torch.int32)
    counts = torch.zeros(n, dtype=torch.int32)
    if edges.numel():
        i32 = torch.iinfo(torch.int32)
        if int(offsets.min()) < i32.min or int(offsets.max()) > i32.max:
            raise OverflowError("Periodic cell shifts exceed the int32 range supported by neighbor_matrix_pbc")
        src, dst = edges[0], edges[1]
        counts = torch.bincount(dst, minlength=n).to(torch.int32)
        starts = counts.cumsum(0) - counts
        ranks = torch.arange(len(dst), dtype=torch.long) - starts[dst]
        nbr_idx[dst, ranks] = src.to(torch.int32)
        nbr_shifts[dst, ranks] = offsets.to(torch.int32)
    return nbr_idx, nbr_shifts, counts
