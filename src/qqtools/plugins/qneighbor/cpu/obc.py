"""CPU open-boundary neighbor search using SciPy."""

import torch
from torch import Tensor

from .._boundary import normalize_max_neighbors, validate_fill_value
from ._search import _assemble, _assemble_csr, _csr_to_coo, _inputs


def neighbor_list_obc(
    positions: Tensor, cutoff: float, batch: Tensor | None = None, max_neighbors: int | None = 32
) -> Tensor:
    """Build nearest incoming CPU edges, excluding self edges.

    Args:
        positions: Finite floating-point CPU coordinates (N, 3).
        cutoff: Strict positive distance cutoff.
        batch: Optional nonnegative int64 CPU graph IDs; may be interleaved.
        max_neighbors: Positive incoming neighbor cap per target, or ``None``
            for uncapped radius search.

    Returns:
        CPU int64 edge_index (2, E). When ``max_neighbors`` is an integer,
        edges are ordered by target, distance, source. Search arithmetic uses
        float64. Distinct coincident atoms are neighbors.
    """
    points, ids, cap = _inputs(positions, batch, cutoff, max_neighbors)
    if cap is None:
        row_ptr, edge_src, _ = _assemble_csr(points, ids, cutoff, None)
        return _csr_to_coo(row_ptr, edge_src)
    return _assemble(points, ids, cutoff, cap)[0]


def neighbor_csr_obc(
    positions: Tensor,
    cutoff: float,
    batch: Tensor | None = None,
    max_neighbors: int | None = 32,
) -> tuple[Tensor, Tensor]:
    """Build nearest incoming CPU neighbors in direct target-major CSR format.

    Args:
        positions: Finite floating-point CPU coordinates (N, 3).
        cutoff: Strict positive distance cutoff.
        batch: Optional nonnegative int64 CPU graph IDs; may be interleaved.
        max_neighbors: Positive incoming neighbor cap per target, or ``None``
            for uncapped radius search.

    Returns:
        Tuple of CPU int64 ``(row_ptr, edge_src)`` with shapes ``(N + 1,)`` and
        ``(E,)``. When ``max_neighbors`` is an integer, each target's incoming
        neighbors ``edge_src[row_ptr[i]:row_ptr[i + 1]]`` are ordered by
        distance, then source.
    """
    points, ids, cap = _inputs(positions, batch, cutoff, max_neighbors)
    row_ptr, edge_src, _ = _assemble_csr(points, ids, cutoff, cap)
    return row_ptr, edge_src


def neighbor_matrix_obc(
    positions: Tensor,
    cutoff: float,
    batch: Tensor | None = None,
    max_neighbors: int = 32,
    *,
    fill_value: int = -1,
    num_graphs: int | None = None,
    validate: bool = True,
) -> tuple[Tensor, Tensor]:
    """Build fixed-shape padded (N, max_neighbors) CPU OBC neighbor matrix."""
    del num_graphs, validate
    k = normalize_max_neighbors(max_neighbors, allow_none=False)
    fill_val = validate_fill_value(fill_value)
    edges = neighbor_list_obc(positions, cutoff, batch, k)
    n = len(positions)
    nbr_idx = torch.full((n, k), fill_val, dtype=torch.int32)
    counts = torch.zeros(n, dtype=torch.int32)
    if edges.numel():
        src, dst = edges[0], edges[1]
        counts = torch.bincount(dst, minlength=n).to(torch.int32)
        starts = counts.cumsum(0) - counts
        ranks = torch.arange(len(dst), dtype=torch.long) - starts[dst]
        nbr_idx[dst, ranks] = src.to(torch.int32)
    return nbr_idx, counts
