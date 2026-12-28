"""Open and periodic boundary selection shared by the neighbor backends."""

import operator
import struct
from typing import Callable

import torch
from torch import Tensor


def make_neighbor_list(obc: Callable, periodic: Callable) -> Callable:
    def neighbor_list(
        positions: Tensor,
        cutoff: float,
        batch: Tensor | None = None,
        max_neighbors: int | None = 32,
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
            max_neighbors: Incoming nearest-neighbor cap, or ``None`` for
                uncapped radius search returning all neighbors within ``cutoff``.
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


def make_neighbor_csr(obc: Callable, periodic: Callable) -> Callable:
    def neighbor_csr(
        positions: Tensor,
        cutoff: float,
        batch: Tensor | None = None,
        max_neighbors: int | None = 32,
        *,
        cell: Tensor | None = None,
        pbc: Tensor | bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Dispatch direct CSR neighbor search from the boundary flags.

        When imported from qqtools.plugins.qneighbor, this function uses CUDA
        and does not automatically switch to CPU. For CPU inputs, explicitly use
        ``from qqtools.plugins.qneighbor.cpu import neighbor_csr``.

        For known non-periodic systems, use ``neighbor_csr_obc`` to return only
        ``(row_ptr, edge_src)`` and avoid allocating zero offsets on the GPU.
        Tensor PBC flags require a reduction, potentially synchronizing CUDA;
        dedicated ``neighbor_csr_obc/pbc`` entries bypass this boundary
        dispatch.

        Args:
            positions: Cartesian positions (N, 3) on the selected backend device.
            cutoff: Strict distance cutoff.
            batch: Optional nonnegative int64 graph IDs; defaults to a single
                graph. Callers should pass consecutive IDs ``0 .. B - 1``
                grouped by graph (and use them to index per-graph cell and pbc
                rows for periodic searches). CUDA workspaces scale with
                ``max(batch) + 1`` and do not remap sparse or arbitrary IDs.
            max_neighbors: Incoming nearest-neighbor cap, or ``None`` for
                uncapped radius search returning all neighbors within ``cutoff``.
            cell: Row-vector lattice required for periodic axes.
            pbc: False for OBC, True for full PBC, or axis flags (3,)/(B,3).

        Returns:
            Tuple of int64 ``(row_ptr, edge_src, cell_offsets)`` with shapes
            ``(N + 1,)``, ``(E,)``, and ``(E, 3)`` on ``positions.device``.
            OBC cell offsets are all zero.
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
            row_ptr, edge_src = obc(positions, cutoff, batch, max_neighbors)
            return row_ptr, edge_src, edge_src.new_zeros((edge_src.shape[0], 3))
        return periodic(positions, cutoff, batch, max_neighbors, cell=cell, pbc=pbc)

    return neighbor_csr


_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_INT64_MAX = (1 << 63) - 1
_FLOAT32_MAX = 3.4028234663852886e38


def normalize_max_neighbors(max_neighbors: int | None, *, allow_none: bool) -> int | None:
    """Validate and normalize ``max_neighbors`` for neighbor search entry points.

    ``None`` selects uncapped radius search when ``allow_none=True`` and raises
    ``TypeError`` when ``allow_none=False`` (e.g. ``neighbor_matrix*``).
    Non-``None`` values are normalized via ``operator.index`` and must be ``>= 1``.
    """
    if max_neighbors is None:
        if allow_none:
            return None
        raise TypeError(
            "neighbor_matrix requires a positive integer max_neighbors. "
            "Use neighbor_csr or neighbor_list for uncapped radius search."
        )
    k = operator.index(max_neighbors)
    if k < 1:
        raise ValueError("Expected positive neighbor cap")
    return k


def checked_uncapped_row_ptr(
    counts: Tensor,
    *,
    has_offsets: bool,
    max_edges: int | None = None,
) -> tuple[Tensor, int]:
    """Compute an overflow-safe ``int64`` CSR ``row_ptr`` from nonnegative counts.

    Independently bounds the total edge count ``E`` so ``E``, COO
    ``edge_index`` byte size (``2 * E * 8``), and optional ``offsets`` byte size
    (``3 * E * 8``) all fit in signed ``int64``, further clamped by ``max_edges``
    when provided. Raises ``OverflowError`` if the exact sum exceeds the limit
    and ``ValueError`` if any count is negative.
    """
    if counts.ndim != 1 or counts.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise ValueError("Expected a 1D integer counts tensor")
    effective_limit = min(_INT64_MAX, _INT64_MAX // 16)
    if has_offsets:
        effective_limit = min(effective_limit, _INT64_MAX // 24)
    if max_edges is not None:
        limit_arg = operator.index(max_edges)
        if limit_arg < 0:
            raise ValueError("Expected nonnegative max_edges")
        effective_limit = min(effective_limit, limit_arg)
    n = counts.numel()
    if n == 0:
        return counts.new_zeros((1,), dtype=torch.long), 0

    counts_i64 = counts.to(dtype=torch.long)

    row_ptr = counts.new_empty((n + 1,), dtype=torch.long)
    row_ptr[0] = 0
    torch.cumsum(counts_i64, dim=0, out=row_ptr[1:])

    min_c, max_c, row_ptr_last = torch.stack((counts_i64.min(), counts_i64.max(), row_ptr[-1])).tolist()
    if min_c < 0:
        raise ValueError("Neighbor counts must be nonnegative")
    if max_c == 0:
        return row_ptr, 0
    if max_c > effective_limit:
        raise OverflowError(f"Uncapped neighbor count {max_c} exceeds supported edge limit {effective_limit}")
    if n * max_c <= effective_limit:
        total = int(row_ptr_last)
        if total > effective_limit:
            raise OverflowError(f"Uncapped neighbor edge count {total} exceeds supported limit {effective_limit}")
        return row_ptr, total

    chunk = max(1, _INT64_MAX // max_c)
    exact_total = 0
    for start in range(0, n, chunk):
        exact_total += int(counts_i64[start : start + chunk].sum().item())
        if exact_total > effective_limit:
            raise OverflowError(f"Uncapped neighbor edge count exceeds supported limit {effective_limit}")
    return row_ptr, exact_total


def cutoff_squared_scalar(cutoff: float, dtype: torch.dtype) -> float:
    """Compute ``cutoff * cutoff`` in the search's working floating-point dtype.

    All qneighbor radius paths convert ``cutoff`` to the distance working dtype
    (``float64`` for CPU and FP64 CUDA, ``float32`` for FP32/FP16/BF16 CUDA)
    and multiply ``cutoff_working * cutoff_working`` in that dtype, avoiding
    Python ``pow`` and mixed-precision 1-ULP discrepancies at ``d == cutoff``.
    """
    c = float(cutoff)
    if dtype == torch.float64:
        return c * c
    if c > _FLOAT32_MAX:
        return float("inf")
    c32 = struct.unpack("f", struct.pack("f", c))[0]
    sq = c32 * c32
    if sq > _FLOAT32_MAX:
        return float("inf")
    return struct.unpack("f", struct.pack("f", sq))[0]


def validate_fill_value(fill_value: int) -> int:
    """Validate that ``fill_value`` is an integer representable in signed int32."""
    val = int(fill_value.__index__())
    if val < _INT32_MIN or val > _INT32_MAX:
        raise OverflowError(f"fill_value={val} is outside the signed int32 range [{_INT32_MIN}, {_INT32_MAX}]")
    return val


def validate_empty_pbc_cells(cell: Tensor | None, pbc: Tensor | bool) -> None:
    """Validate periodic cell presence, coverage, finiteness, and nonsingularity on empty inputs."""
    if isinstance(pbc, bool):
        if not pbc:
            return
        row_periodic = torch.ones(1, dtype=torch.bool, device="cpu")
    else:
        row_periodic = pbc.detach().to(device="cpu", dtype=torch.bool).reshape(-1, 3).any(dim=1)
    if not bool(row_periodic.any()):
        return
    if cell is None:
        raise ValueError("Periodic graphs require cell metadata")
    cells = cell.detach().to(device="cpu", dtype=torch.float64).reshape(-1, 3, 3)
    if len(row_periodic) == 1 or len(cells) == 1:
        active_cells = cells
    else:
        periodic_ids = torch.nonzero(row_periodic, as_tuple=False).squeeze(1)
        if int(periodic_ids[-1]) >= len(cells):
            raise ValueError("Missing cell metadata for a batch graph")
        active_cells = cells[periodic_ids]
    if not bool(torch.isfinite(active_cells).all()):
        raise ValueError("Periodic graphs require finite nonsingular cells")
    if bool((torch.linalg.matrix_rank(active_cells) != 3).any()):
        raise ValueError("Periodic graphs require finite nonsingular cells")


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
