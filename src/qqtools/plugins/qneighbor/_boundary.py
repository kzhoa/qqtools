"""Open and periodic boundary selection shared by the neighbor backends."""

from typing import Callable

import torch
from torch import Tensor


def make_neighbor_list(obc: Callable, periodic: Callable) -> Callable:
    def neighbor_list(
        positions: Tensor,
        cutoff: float,
        batch: Tensor | None = None,
        max_neighbors: int = 32,
        *,
        cell: Tensor | None = None,
        pbc: Tensor | bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Dispatch neighbor search from the boundary flags.

        When imported from qqtools.plugins.qneighbor, this function uses CUDA
        and does not automatically switch to CPU. For CPU inputs, explicitly use
        ``from qqtools.plugins.qneighbor.cpu import neighbor_list``.

        For known non-periodic systems, use ``neighbor_list_obc`` to return only edges and avoid allocating zero offsets
        on the GPU. Tensor PBC flags require a reduction, potentially
        synchronizing CUDA; dedicated
        ``neighbor_list_obc/pbc`` entries bypass this boundary dispatch.

        Args:
            positions: Cartesian positions (N, 3) on the selected backend device.
            cutoff: Strict distance cutoff.
            batch: Optional nonnegative int64 graph IDs; defaults to a single
                graph. Callers should pass consecutive IDs ``0 .. B - 1``
                grouped by graph (and use them to index per-graph cell and pbc
                rows for periodic searches). CUDA workspaces scale with
                ``max(batch) + 1`` and do not remap sparse or arbitrary IDs.
            max_neighbors: Incoming nearest-neighbor cap.
            cell: Row-vector lattice required for periodic axes.
            pbc: False for OBC, True for full PBC, or axis flags (3,)/(B,3).

        Returns:
            Tuple of int64 (edge_index, cell_offsets), shapes (2, E) and (E, 3),
            on positions.device. OBC cell offsets are all zero.
        """
        if isinstance(pbc, bool):
            is_periodic = pbc
        elif isinstance(pbc, Tensor):
            if pbc.ndim not in (1, 2) or pbc.shape[-1] != 3 or pbc.numel() == 0:
                raise ValueError("Expected PBC metadata of shape (3,) or (B, 3)")
            is_periodic = bool(pbc.any())
        else:
            raise ValueError("Expected a Boolean or tensor PBC mask")
        if not is_periodic:
            if isinstance(pbc, Tensor) and pbc.ndim == 2 and len(pbc) > 1:
                if batch is not None and batch.numel() and int(batch.max()) >= len(pbc):
                    raise ValueError("Missing PBC metadata for a batch graph")
            edges = obc(positions, cutoff, batch, max_neighbors)
            return edges, edges.new_zeros((edges.shape[1], 3))
        return periodic(positions, cutoff, batch, max_neighbors, cell=cell, pbc=pbc)

    return neighbor_list


_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


def validate_fill_value(fill_value: int) -> int:
    """Validate that ``fill_value`` is an integer representable in signed int32."""
    val = int(fill_value.__index__())
    if val < _INT32_MIN or val > _INT32_MAX:
        raise OverflowError(f"fill_value={val} is outside the signed int32 range [{_INT32_MIN}, {_INT32_MAX}]")
    return val


def make_neighbor_matrix(obc: Callable, periodic: Callable) -> Callable:
    def neighbor_matrix(
        positions: Tensor,
        cutoff: float,
        batch: Tensor | None = None,
        max_neighbors: int = 32,
        *,
        cell: Tensor | None = None,
        pbc: Tensor | bool = False,
        fill_value: int = -1,
        num_graphs: int | None = None,
        validate: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Dispatch fixed-shape padded neighbor matrix search from boundary flags.

        Returns ``(neighbor_index, neighbor_shifts, neighbor_counts)`` with shapes
        ``(N, max_neighbors)``, ``(N, max_neighbors, 3)``, and ``(N,)`` in
        ``torch.int32`` on ``positions.device``. Valid entries occupy slots
        ``0 .. neighbor_counts[i] - 1``; padded slots hold ``fill_value`` and
        zero shifts.

        For zero host-device synchronization (e.g. CUDA Graph capture) on the
        Warp CUDA backend (``qqtools.plugins.qneighbor.cuda.warp``, default
        when Warp is installed), use ``float32`` or ``float64`` positions, pass
        a Python ``bool`` for ``pbc``, ``num_graphs=B``, and ``validate=False``
        (note: small-graph OBC fast path uses ``float32`` with
        ``max_neighbors < 256``; ``float64`` or larger graphs use the zero-sync
        spatial hash path when ``num_graphs`` is provided). When
        ``validate=False``, callers must guarantee finite inputs, non-singular
        periodic cells, and nonnegative, contiguous, non-decreasing (sorted)
        ``batch`` IDs in ``0 .. num_graphs - 1``. Interleaved ``batch`` IDs
        require the default ``validate=True``.
        """
        if isinstance(pbc, bool):
            is_periodic = pbc
        elif isinstance(pbc, Tensor):
            if pbc.ndim not in (1, 2) or pbc.shape[-1] != 3 or pbc.numel() == 0:
                raise ValueError("Expected PBC metadata of shape (3,) or (B, 3)")
            is_periodic = bool(pbc.any())
        else:
            raise ValueError("Expected a Boolean or tensor PBC mask")
        if not is_periodic:
            if validate and isinstance(pbc, Tensor) and pbc.ndim == 2 and len(pbc) > 1:
                if batch is not None and batch.numel() and int(batch.max()) >= len(pbc):
                    raise ValueError("Missing PBC metadata for a batch graph")
            nbr_idx, counts = obc(
                positions,
                cutoff,
                batch,
                max_neighbors,
                fill_value=fill_value,
                num_graphs=num_graphs,
                validate=validate,
            )
            shifts = nbr_idx.new_zeros((nbr_idx.shape[0], nbr_idx.shape[1], 3))
            return nbr_idx, shifts, counts
        return periodic(
            positions,
            cutoff,
            batch,
            max_neighbors,
            cell=cell,
            pbc=pbc,
            fill_value=fill_value,
            num_graphs=num_graphs,
            validate=validate,
        )

    return neighbor_matrix


def make_knn(open_list: Callable, open_matrix: Callable, periodic_list: Callable, periodic_matrix: Callable):
    """Bind generic kNN calls without selecting a backend at call time."""

    def knn_list(
        positions: Tensor,
        k: int,
        batch: Tensor | None = None,
        *,
        cell: Tensor | None = None,
        pbc: Tensor | bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Return exact kNN edges and offsets, with zero offsets for open graphs."""
        if pbc is False:
            edges = open_list(positions, k, batch)
            return edges, edges.new_zeros((edges.shape[1], 3))
        return periodic_list(positions, k, batch, cell=cell, pbc=pbc)

    def knn_matrix(
        positions: Tensor,
        k: int,
        batch: Tensor | None = None,
        *,
        cell: Tensor | None = None,
        pbc: Tensor | bool = False,
        fill_value: int = -1,
        num_graphs: int | None = None,
        validate: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ranked kNN indices, lattice shifts and counts."""
        options = dict(fill_value=fill_value, num_graphs=num_graphs, validate=validate)
        if pbc is False:
            indices, counts = open_matrix(positions, k, batch, **options)
            return indices, indices.new_zeros((*indices.shape, 3)), counts
        return periodic_matrix(positions, k, batch, cell=cell, pbc=pbc, **options)

    return knn_list, knn_matrix
