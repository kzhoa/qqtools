"""Public interface for periodic neighbor lists."""

import math

import torch
from torch import Tensor

from ..._boundary import normalize_max_neighbors, validate_empty_pbc_cells
from ._dependency import require_warp
from ._pbc_grid import grid_csr, grid_matrix, grid_neighbors, grid_uncapped_csr, grid_uncapped_neighbors
from .obc import neighbor_csr_obc, neighbor_list_obc, neighbor_matrix_obc


def neighbor_list_pbc(
    positions: Tensor,
    cutoff: float,
    batch: Tensor | None = None,
    max_neighbors: int | None = 32,
    *,
    cell: Tensor | None = None,
    pbc: Tensor | bool = True,
    bin_width: float | None = None,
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
            uncapped radius search returning all neighbors within ``cutoff``.
        cell: Row-vector lattice (3, 3) or (B, 3, 3), required for periodic axes.
        pbc: True for full PBC (default), False for OBC, or axis flags (3,)/(B,3).
        bin_width: Optional positive grid-bin width for the Warp backend.

    Returns:
        Int64 (edge_index, cell_offsets), shapes (2, E) and (E, 3), on
        positions.device. Displacement is positions[target] - positions[source]
        + cell_offsets @ cell_for_target. OBC offsets are all zero.
    """
    if batch is None:
        batch = torch.zeros(len(positions), device=positions.device, dtype=torch.long)
    k = _validate_parameters(cutoff, max_neighbors, bin_width, allow_none=True)
    _validate_inputs(positions, cell, batch)
    if pbc is True:
        if cell is None:
            raise ValueError("Periodic graphs require cell metadata")
        if k is None:
            return grid_uncapped_neighbors(positions, cell, None, batch, cutoff, bin_width=bin_width)
        return grid_neighbors(positions, cell, None, batch, cutoff, k, bin_width=bin_width)
    if pbc is False:
        pbc = torch.zeros(3, dtype=torch.bool)
    if not isinstance(pbc, Tensor):
        raise ValueError("Expected a Boolean or tensor PBC mask")
    if pbc.ndim not in (1, 2) or pbc.shape[-1] != 3 or pbc.numel() == 0:
        raise ValueError("Expected PBC metadata of shape (3,) or (B, 3)")
    if bin_width is None and not bool(pbc.any()):
        if batch.numel():
            bmin, bmax = torch.aminmax(batch)
            first, last = torch.stack((bmin, bmax)).tolist()
            if first < 0:
                raise ValueError("Expected nonnegative batch IDs")
            if pbc.ndim == 2 and len(pbc) > 1 and last >= len(pbc):
                raise ValueError("Missing PBC metadata for a batch graph")
        edges = neighbor_list_obc(positions, cutoff, batch, k)
        return edges, edges.new_zeros((edges.shape[1], 3))
    if k is None:
        return grid_uncapped_neighbors(positions, cell, pbc, batch, cutoff, bin_width=bin_width)
    return grid_neighbors(
        positions,
        cell,
        pbc,
        batch,
        cutoff,
        k,
        bin_width=bin_width,
    )


@torch.no_grad()
def neighbor_csr_pbc(
    positions: Tensor,
    cutoff: float,
    batch: Tensor | None = None,
    max_neighbors: int | None = 32,
    *,
    cell: Tensor | None = None,
    pbc: Tensor | bool = True,
    bin_width: float | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build CUDA periodic neighbors and integer offsets directly in CSR format.

    Args:
        positions: Cartesian CUDA coordinates (N, 3), float32 or float64.
        cutoff: Strict positive distance cutoff.
        batch: Optional nonnegative int64 graph IDs on positions.device;
            defaults to a single graph. Assign consecutive IDs from 0 to B-1
            within each batch and use them to index per-graph cell and pbc rows.
            Nodes may be interleaved.
        max_neighbors: Positive incoming cap per target, or ``None`` for
            uncapped radius search returning all neighbors within ``cutoff``.
        cell: Row-vector lattice (3, 3) or (B, 3, 3), required for periodic axes.
        pbc: True for full PBC (default), False for OBC, or axis flags (3,)/(B,3).
        bin_width: Optional positive grid-bin width for the Warp backend.

    Returns:
        Tuple of int64 ``(row_ptr, edge_src, cell_offsets)`` with shapes
        ``(N + 1,)``, ``(E,)``, and ``(E, 3)`` on ``positions.device``.
        Displacement is ``positions[target] - positions[source] + cell_offsets @ cell_for_target``.
    """
    is_implicit_single = batch is None
    if is_implicit_single:
        batch = torch.zeros(len(positions), device=positions.device, dtype=torch.long)
    k = _validate_parameters(cutoff, max_neighbors, bin_width, allow_none=True)
    _validate_inputs(positions, cell, batch)
    if pbc is True:
        if cell is None:
            raise ValueError("Periodic graphs require cell metadata")
        if len(positions) == 0:
            if not positions.is_cuda:
                raise ValueError("The public neighbor API currently requires CUDA positions")
            if positions.dtype not in (torch.float32, torch.float64):
                raise ValueError("Warp top-k requires CUDA float32 or float64 positions")
            validate_empty_pbc_cells(cell, pbc)
            return (
                torch.zeros(1, dtype=torch.long, device=positions.device),
                torch.empty(0, dtype=torch.long, device=positions.device),
                torch.empty((0, 3), dtype=torch.long, device=positions.device),
            )
        known_state = (1, True, False) if is_implicit_single else None
        if k is None:
            return grid_uncapped_csr(
                positions,
                cell,
                None,
                batch,
                cutoff,
                bin_width=bin_width,
                known_pbc_state=known_state,
            )
        return grid_csr(
            positions,
            cell,
            None,
            batch,
            cutoff,
            k,
            bin_width=bin_width,
            known_pbc_state=known_state,
        )
    if pbc is False:
        if bin_width is None:
            row_ptr, edge_src = neighbor_csr_obc(positions, cutoff, None if is_implicit_single else batch, k)
            return row_ptr, edge_src, edge_src.new_zeros((edge_src.shape[0], 3))
        known_state = (1, False, True) if is_implicit_single else None
        if k is None:
            return grid_uncapped_csr(
                positions,
                cell,
                False,
                batch,
                cutoff,
                bin_width=bin_width,
                known_pbc_state=known_state,
            )
        return grid_csr(
            positions,
            cell,
            False,
            batch,
            cutoff,
            k,
            bin_width=bin_width,
            known_pbc_state=known_state,
        )
    if not isinstance(pbc, Tensor):
        raise ValueError("Expected a Boolean or tensor PBC mask")
    if pbc.ndim not in (1, 2) or pbc.shape[-1] != 3 or pbc.numel() == 0:
        raise ValueError("Expected PBC metadata of shape (3,) or (B, 3)")
    if len(positions) == 0:
        if not positions.is_cuda:
            raise ValueError("The public neighbor API currently requires CUDA positions")
        has_any_pbc = bool(pbc.any())
        if (has_any_pbc or bin_width is not None) and positions.dtype not in (torch.float32, torch.float64):
            raise ValueError("Warp top-k requires CUDA float32 or float64 positions")
        validate_empty_pbc_cells(cell, pbc)
        return (
            torch.zeros(1, dtype=torch.long, device=positions.device),
            torch.empty(0, dtype=torch.long, device=positions.device),
            torch.empty((0, 3), dtype=torch.long, device=positions.device),
        )
    periodic = pbc.to(device=positions.device, dtype=torch.bool).reshape(-1, 3)
    if is_implicit_single:
        first, last = 0, 0
        active = periodic[:1]
        has_any_p, has_p, has_o = torch.stack(
            (periodic.any().long(), active.any().long(), (~active).any().long())
        ).tolist()
    else:
        bmin, bmax = torch.aminmax(batch)
        active = (torch.arange(len(periodic), device=positions.device) <= bmax)[:, None]
        first, last, has_any_p, has_p, has_o = torch.stack(
            (bmin, bmax, periodic.any().long(), (periodic & active).any().long(), (~periodic & active).any().long())
        ).tolist()
    if first < 0:
        raise ValueError("Expected nonnegative batch IDs")
    graphs = last + 1
    if len(periodic) != 1 and len(periodic) < graphs:
        raise ValueError("Missing PBC metadata for a batch graph")
    if bin_width is None and not has_any_p:
        row_ptr, edge_src = neighbor_csr_obc(positions, cutoff, None if is_implicit_single else batch, k)
        return row_ptr, edge_src, edge_src.new_zeros((edge_src.shape[0], 3))
    if k is None:
        return grid_uncapped_csr(
            positions,
            cell,
            periodic,
            batch,
            cutoff,
            bin_width=bin_width,
            known_pbc_state=(graphs, bool(has_p), bool(has_o)),
        )
    return grid_csr(
        positions,
        cell,
        periodic,
        batch,
        cutoff,
        k,
        bin_width=bin_width,
        known_pbc_state=(graphs, bool(has_p), bool(has_o)),
    )


def _validate_inputs(positions: Tensor, cell: Tensor | None, batch: Tensor) -> None:
    require_warp()
    if positions.ndim != 2 or positions.shape[1] != 3 or not positions.is_floating_point():
        raise ValueError("Expected floating-point Cartesian positions of shape (N, 3)")
    if batch.shape != (len(positions),) or batch.dtype != torch.long or batch.device != positions.device:
        raise ValueError("Expected one int64 batch ID per node on the positions device")
    if cell is not None and (cell.ndim not in (2, 3) or cell.shape[-2:] != (3, 3) or cell.numel() == 0):
        raise ValueError("Expected cell metadata of shape (3, 3) or (B, 3, 3)")


def _validate_parameters(
    cutoff: float, cap: int | None, width: float | None, *, allow_none: bool = False
) -> int | None:
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be finite and positive")
    k = normalize_max_neighbors(cap, allow_none=allow_none)
    if width is not None and (not math.isfinite(width) or width <= 0):
        raise ValueError("bin_width must be finite and positive")
    return k


@torch.no_grad()
def neighbor_matrix_pbc(
    positions: Tensor,
    cutoff: float,
    batch: Tensor | None = None,
    max_neighbors: int = 32,
    *,
    cell: Tensor | None = None,
    pbc: Tensor | bool = True,
    bin_width: float | None = None,
    fill_value: int = -1,
    num_graphs: int | None = None,
    validate: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build fixed-shape padded (N, max_neighbors) periodic neighbor matrix.

    Returns ``(neighbor_index, neighbor_shifts, neighbor_counts)`` in
    ``torch.int32`` on ``positions.device``. Pass ``pbc=True``,
    ``num_graphs=B``, and ``validate=False`` for zero D2H synchronization
    (CUDA Graph captureable).
    """
    if batch is None:
        batch = torch.zeros(len(positions), device=positions.device, dtype=torch.long)
        if num_graphs is None:
            num_graphs = 1
    k = _validate_parameters(cutoff, max_neighbors, bin_width, allow_none=False)
    _validate_inputs(positions, cell, batch)
    if pbc is True:
        if cell is None:
            raise ValueError("Periodic graphs require cell metadata")
        return grid_matrix(
            positions,
            cell,
            None,
            batch,
            cutoff,
            k,
            bin_width=bin_width,
            fill_value=fill_value,
            num_graphs=num_graphs,
            validate=validate,
        )
    if pbc is False:
        if bin_width is None:
            nbr_idx, counts = neighbor_matrix_obc(
                positions,
                cutoff,
                batch,
                k,
                fill_value=fill_value,
                num_graphs=num_graphs,
                validate=validate,
            )
            return nbr_idx, nbr_idx.new_zeros((nbr_idx.shape[0], nbr_idx.shape[1], 3)), counts
        nbr_idx, counts = grid_matrix(
            positions,
            None,
            False,
            batch,
            cutoff,
            k,
            bin_width=bin_width,
            fill_value=fill_value,
            num_graphs=num_graphs,
            validate=validate,
            return_shifts=False,
        )
        return nbr_idx, nbr_idx.new_zeros((nbr_idx.shape[0], nbr_idx.shape[1], 3)), counts
    if not isinstance(pbc, Tensor):
        raise ValueError("Expected a Boolean or tensor PBC mask")
    if pbc.ndim not in (1, 2) or pbc.shape[-1] != 3 or pbc.numel() == 0:
        raise ValueError("Expected PBC metadata of shape (3,) or (B, 3)")
    if bin_width is None and not bool(pbc.any()):
        if validate and batch.numel():
            bmin, bmax = torch.aminmax(batch)
            first, last = torch.stack((bmin, bmax)).tolist()
            if first < 0:
                raise ValueError("Expected nonnegative batch IDs")
            if pbc.ndim == 2 and len(pbc) > 1 and last >= len(pbc):
                raise ValueError("Missing PBC metadata for a batch graph")
        nbr_idx, counts = neighbor_matrix_obc(
            positions,
            cutoff,
            batch,
            k,
            fill_value=fill_value,
            num_graphs=num_graphs,
            validate=validate,
        )
        return nbr_idx, nbr_idx.new_zeros((nbr_idx.shape[0], nbr_idx.shape[1], 3)), counts
    return grid_matrix(
        positions,
        cell,
        pbc,
        batch,
        cutoff,
        k,
        bin_width=bin_width,
        fill_value=fill_value,
        num_graphs=num_graphs,
        validate=validate,
    )
