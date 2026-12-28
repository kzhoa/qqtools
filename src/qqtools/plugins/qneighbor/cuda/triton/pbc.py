"""Public CUDA Triton periodic entry points."""

import math

import torch
from torch import Tensor

from ..._boundary import normalize_max_neighbors, validate_empty_pbc_cells
from ._periodic_bounded import search_bounded, search_bounded_csr
from ._periodic_geometry import prepare_geometry
from ._periodic_uncapped import search_uncapped, search_uncapped_csr
from ._periodic_whole import search_whole, search_whole_csr
from .obc import neighbor_csr_obc, neighbor_list_obc, neighbor_matrix_obc


@torch.no_grad()
def neighbor_list_pbc(
    positions: Tensor,
    cutoff: float,
    batch: Tensor | None = None,
    max_neighbors: int | None = 32,
    *,
    cell: Tensor | None = None,
    pbc: Tensor | bool = True,
) -> tuple[Tensor, Tensor]:
    """Build CUDA neighbors and integer periodic offsets.

    Args:
        positions: Cartesian CUDA coordinates (N, 3), float32 or float64.
        cutoff: Strict positive distance cutoff.
        batch: Optional nonnegative int64 graph IDs on positions.device;
            defaults to a single graph. Assign consecutive IDs from 0 to B-1
            within each batch and use them to index per-graph cell and pbc rows.
            Nodes may be interleaved. GPU workspaces scale with max(batch) + 1,
            so gaps can increase memory use and runtime.
        max_neighbors: Positive incoming cap per target, or ``None`` for
            uncapped radius search; defaults to 32.
        cell: Row-vector lattice (3, 3) or (B, 3, 3), required for periodic axes.
        pbc: True for full PBC (default), False for OBC, or axis flags (3,)/(B,3).

    Returns:
        Int64 (edge_index, cell_offsets), shapes (2, E) and (E, 3), on
        positions.device. Displacement is positions[target] - positions[source]
        + cell_offsets @ cell_for_target. OBC offsets are all zero.
    """
    if batch is None:
        batch = torch.zeros(len(positions), device=positions.device, dtype=torch.long)
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Expected positive cutoff and neighbor cap")
    cap = normalize_max_neighbors(max_neighbors, allow_none=True)
    if not isinstance(pbc, (bool, Tensor)):
        raise ValueError("Expected a Boolean or tensor PBC mask")
    if isinstance(pbc, Tensor) and (pbc.ndim not in (1, 2) or pbc.shape[-1] != 3 or pbc.numel() == 0):
        raise ValueError("Expected PBC metadata of shape (3,) or (B, 3)")
    if cell is not None and (cell.ndim not in (2, 3) or cell.shape[-2:] != (3, 3) or cell.numel() == 0):
        raise ValueError("Expected cell metadata of shape (3, 3) or (B, 3, 3)")
    if pbc is True and cell is None:
        raise ValueError("Periodic graphs require cell metadata")
    pos = positions
    if (
        not pos.is_cuda
        or pos.dtype not in (torch.float32, torch.float64)
        or pos.shape != (len(batch), 3)
        or batch.dtype != torch.long
        or batch.ndim != 1
        or batch.device != pos.device
    ):
        raise ValueError("Expected FP32 or FP64 CUDA positions and int64 graph IDs")
    if not len(pos):
        return batch.new_empty((2, 0)), batch.new_empty((0, 3))
    minimum, maximum = torch.aminmax(batch)
    first, last = torch.stack((minimum, maximum)).tolist()
    if first < 0:
        raise ValueError("Negative graph ID")
    graphs = last + 1
    mask = None
    if isinstance(pbc, bool):
        has_images = pbc
    else:
        mask = pbc.to(pos.device, torch.bool).reshape(-1, 3)
        mask = mask.expand(graphs, -1) if len(mask) == 1 else mask[:graphs]
        if len(mask) != graphs:
            raise ValueError("Missing PBC metadata")
        has_images = bool(mask.any())
    if not has_images:
        edges = neighbor_list_obc(pos, cutoff, batch, cap)
        return edges, edges.new_zeros((edges.shape[1], 3))
    if cell is None:
        raise ValueError("Expected periodic cells")
    cell = cell.to(pos.device, pos.dtype).reshape(-1, 3, 3)
    cell = cell.expand(graphs, -1, -1) if len(cell) == 1 else cell[:graphs]
    if len(cell) != graphs:
        raise ValueError("Missing cell metadata")
    if mask is not None:
        cell = torch.where(mask.any(1)[:, None, None], cell, torch.eye(3, device=pos.device, dtype=pos.dtype))
    pos, cell, batch = pos.contiguous(), cell.contiguous(), batch.contiguous()
    geometry = prepare_geometry(pos, cell, batch, cutoff, masks=mask)
    if cap is None:
        return search_uncapped(pos, cell, mask, batch, cutoff, geometry)
    search = search_whole if cap > 256 else search_bounded
    return search(pos, cell, mask, batch, cutoff, cap, geometry)


@torch.no_grad()
def neighbor_csr_pbc(
    positions: Tensor,
    cutoff: float,
    batch: Tensor | None = None,
    max_neighbors: int | None = 32,
    *,
    cell: Tensor | None = None,
    pbc: Tensor | bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build CUDA periodic neighbors and integer offsets directly in CSR format.

    Args:
        positions: Cartesian CUDA coordinates (N, 3), float32 or float64.
        cutoff: Strict positive distance cutoff.
        batch: Optional nonnegative int64 graph IDs on positions.device;
            defaults to a single graph. Nodes may be interleaved.
        max_neighbors: Positive incoming cap per target, or ``None`` for
            uncapped radius search; defaults to 32.
        cell: Row-vector lattice (3, 3) or (B, 3, 3), required for periodic axes.
        pbc: True for full PBC (default), False for OBC, or axis flags (3,)/(B,3).

    Returns:
        Tuple of int64 ``(row_ptr, edge_src, cell_offsets)`` with shapes
        ``(N + 1,)``, ``(E,)``, and ``(E, 3)`` on ``positions.device``.
    """
    is_implicit_single = batch is None
    if is_implicit_single:
        batch = torch.zeros(len(positions), device=positions.device, dtype=torch.long)
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Expected positive cutoff and neighbor cap")
    cap = normalize_max_neighbors(max_neighbors, allow_none=True)
    if not isinstance(pbc, (bool, Tensor)):
        raise ValueError("Expected a Boolean or tensor PBC mask")
    if isinstance(pbc, Tensor) and (pbc.ndim not in (1, 2) or pbc.shape[-1] != 3 or pbc.numel() == 0):
        raise ValueError("Expected PBC metadata of shape (3,) or (B, 3)")
    if cell is not None and (cell.ndim not in (2, 3) or cell.shape[-2:] != (3, 3) or cell.numel() == 0):
        raise ValueError("Expected cell metadata of shape (3, 3) or (B, 3, 3)")
    if pbc is True and cell is None:
        raise ValueError("Periodic graphs require cell metadata")
    pos = positions
    if (
        not pos.is_cuda
        or pos.dtype not in (torch.float32, torch.float64)
        or pos.shape != (len(batch), 3)
        or batch.dtype != torch.long
        or batch.ndim != 1
        or batch.device != pos.device
    ):
        raise ValueError("Expected FP32 or FP64 CUDA positions and int64 graph IDs")
    if not len(pos):
        validate_empty_pbc_cells(cell, pbc)
        return (
            torch.zeros(1, device=pos.device, dtype=torch.long),
            batch.new_empty(0),
            batch.new_empty((0, 3)),
        )
    mask = None
    if isinstance(pbc, bool):
        if is_implicit_single:
            first, last = 0, 0
        else:
            minimum, maximum = torch.aminmax(batch)
            first, last = torch.stack((minimum, maximum)).tolist()
        if first < 0:
            raise ValueError("Negative graph ID")
        graphs = last + 1
        has_images = pbc
    else:
        mask_raw = pbc.to(pos.device, torch.bool).reshape(-1, 3)
        if is_implicit_single:
            first, last = 0, 0
            has_images = bool(mask_raw[:1].any())
        else:
            minimum, maximum = torch.aminmax(batch)
            active = (torch.arange(len(mask_raw), device=pos.device) <= maximum)[:, None]
            first, last, has_p = torch.stack((minimum, maximum, (mask_raw & active).any().long())).tolist()
            has_images = bool(has_p)
        if first < 0:
            raise ValueError("Negative graph ID")
        graphs = last + 1
        mask = mask_raw.expand(graphs, -1) if len(mask_raw) == 1 else mask_raw[:graphs]
        if len(mask) != graphs:
            raise ValueError("Missing PBC metadata")
    if not has_images:
        row_ptr, edge_src = neighbor_csr_obc(pos, cutoff, None if is_implicit_single else batch, cap)
        return row_ptr, edge_src, edge_src.new_zeros((edge_src.shape[0], 3))
    if cell is None:
        raise ValueError("Expected periodic cells")
    cell = cell.to(pos.device, pos.dtype).reshape(-1, 3, 3)
    cell = cell.expand(graphs, -1, -1) if len(cell) == 1 else cell[:graphs]
    if len(cell) != graphs:
        raise ValueError("Missing cell metadata")
    if mask is not None:
        cell = torch.where(mask.any(1)[:, None, None], cell, torch.eye(3, device=pos.device, dtype=pos.dtype))
    pos, cell, batch = pos.contiguous(), cell.contiguous(), batch.contiguous()
    geometry = prepare_geometry(pos, cell, batch, cutoff, masks=mask)
    if cap is None:
        return search_uncapped_csr(pos, cell, mask, batch, cutoff, geometry)
    search = search_whole_csr if cap > 256 else search_bounded_csr
    return search(pos, cell, mask, batch, cutoff, cap, geometry)


@torch.no_grad()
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
    """Build fixed-shape padded (N, max_neighbors) CUDA Triton periodic neighbor matrix."""
    from ..._boundary import validate_fill_value

    k = normalize_max_neighbors(max_neighbors, allow_none=False)
    fill_val = validate_fill_value(fill_value)
    if pbc is False:
        nbr_idx, counts = neighbor_matrix_obc(
            positions,
            cutoff,
            batch,
            k,
            fill_value=fill_val,
            num_graphs=num_graphs,
            validate=validate,
        )
        return nbr_idx, nbr_idx.new_zeros((nbr_idx.shape[0], nbr_idx.shape[1], 3)), counts
    edges, offsets = neighbor_list_pbc(positions, cutoff, batch, k, cell=cell, pbc=pbc)
    n = len(positions)
    device = positions.device
    nbr_idx = torch.full((n, k), fill_val, device=device, dtype=torch.int32)
    nbr_shifts = torch.zeros((n, k, 3), device=device, dtype=torch.int32)
    counts = torch.zeros(n, device=device, dtype=torch.int32)
    if edges.numel():
        src, dst = edges[0], edges[1]
        counts = torch.bincount(dst, minlength=n).to(torch.int32)
        starts = counts.cumsum(0) - counts
        ranks = torch.arange(len(dst), device=device, dtype=torch.long) - starts[dst]
        nbr_idx[dst, ranks] = src.to(torch.int32)
        nbr_shifts[dst, ranks] = offsets.to(torch.int32)
    return nbr_idx, nbr_shifts, counts
