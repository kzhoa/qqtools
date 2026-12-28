"""Exact incoming neighbors in an open (nonperiodic) Cartesian graph."""

import math

import torch
from torch import Tensor

from ..._boundary import checked_uncapped_row_ptr, cutoff_squared_scalar, normalize_max_neighbors


def _torch_edges(pos, batch, cutoff, k):
    # CUDA fallback for dtypes/caps outside the Warp kernel's supported range.
    work_dtype = torch.float32 if pos.dtype in (torch.float16, torch.bfloat16) else pos.dtype
    cutoff2 = cutoff_squared_scalar(cutoff, work_dtype)
    sizes = torch.unique_consecutive(batch, return_counts=True)[1].tolist()
    edges = []
    start = 0
    for size in sizes:
        points = pos[start : start + size]
        if points.dtype in (torch.float16, torch.bfloat16):
            points = points.float()
        chunk = max(1, 262144 // size)
        for first in range(0, size, chunk):
            targets = points[first : first + chunk]
            squared = (targets[:, None] - points).square().sum(-1)
            squared[:, first : first + len(targets)].fill_diagonal_(torch.inf)
            indices = squared.argsort(dim=1, stable=True)[:, :k]
            row, slot = (squared.gather(1, indices) < cutoff2).nonzero(as_tuple=True)
            edges.append(torch.stack((start + indices[row, slot], start + first + row)))
        start += size
    return torch.cat(edges, dim=1)


@torch.no_grad()
def neighbor_list_obc(
    positions: Tensor,
    cutoff: float,
    batch: Tensor | None = None,
    max_neighbors: int | None = 32,
) -> Tensor:
    """Find the nearest incoming neighbors of each node in an open system.

    Args:
        positions: Floating-point Cartesian coordinates of shape (N, 3).
        cutoff: Strict upper bound on neighbor distance.
        batch: Optional nonnegative int64 graph IDs of shape (N,) on the positions
            device; defaults to a single graph. Callers should pass consecutive
            IDs ``0 .. B - 1`` grouped by graph; large-graph spatial workspaces
            scale with ``max(batch) + 1`` and do not remap sparse or arbitrary IDs.
        max_neighbors: Positive cap on incoming edges per target, or ``None`` for
            uncapped radius search returning all neighbors within ``cutoff``.

    Returns:
        Int64 edge index of shape (2, E) on the positions device. Each edge is
        (source, target). Self-edges are excluded. When capped, edges are grouped
        by target and ordered by squared distance, then source ID.

    Raises:
        ImportError: If warp-lang is missing.
        ValueError: If positions, batch or search parameters are invalid.
    """
    if not positions.is_cuda:
        raise ValueError("The public neighbor API currently requires CUDA positions")
    k = normalize_max_neighbors(max_neighbors, allow_none=True)
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Expected positive cutoff and neighbor cap")
    if positions.ndim != 2 or positions.shape[1] != 3 or not positions.is_floating_point():
        raise ValueError("Expected floating-point Cartesian positions of shape (N, 3)")
    n = len(positions)
    device = positions.device
    is_implicit_single = batch is None
    if is_implicit_single:
        batch = torch.zeros(n, device=device, dtype=torch.long)
    if batch.shape != (n,) or batch.dtype != torch.long or batch.device != device:
        raise ValueError("Expected one int64 batch ID per node on the positions device")
    if n < 2:
        if n:
            if is_implicit_single:
                if not bool(torch.isfinite(positions).all()):
                    raise ValueError("Expected finite positions")
            else:
                all_finite, first_id = torch.stack((torch.isfinite(positions).all().long(), batch[0])).tolist()
                if not all_finite:
                    raise ValueError("Expected finite positions")
                if first_id < 0:
                    raise ValueError("Expected nonnegative batch IDs")
        return batch.new_empty((2, 0))

    if is_implicit_single:
        if not bool(torch.isfinite(positions).all()):
            raise ValueError("Expected finite positions")
        needs_sort, first_id, last_id = 0, 0, 0
    else:
        bmin, bmax = torch.aminmax(batch)
        all_finite, needs_sort, first_id, last_id = torch.stack(
            (torch.isfinite(positions).all().long(), (batch[1:] < batch[:-1]).any().long(), bmin, bmax)
        ).tolist()
        if not all_finite:
            raise ValueError("Expected finite positions")
        if first_id < 0:
            raise ValueError("Expected nonnegative batch IDs")

    can_use_grid = positions.dtype in (torch.float32, torch.float64) and last_id < max(n, 65536)
    order = None
    sorted_pos, sorted_batch = positions, batch

    def _ensure_sorted():
        nonlocal order, sorted_pos, sorted_batch
        if needs_sort and order is None:
            order = batch.argsort(stable=True)
            sorted_pos, sorted_batch = positions[order], batch[order]

    if k is None:
        if can_use_grid:
            from ._pbc_grid import grid_uncapped_neighbors

            return grid_uncapped_neighbors(positions, None, False, batch, cutoff, return_offsets=False)
        _ensure_sorted()
        row_ptr, edge_src = _torch_csr_uncapped(sorted_pos, sorted_batch, cutoff, order=order)
        dst = torch.repeat_interleave(
            torch.arange(n, device=device, dtype=torch.long),
            row_ptr[1:] - row_ptr[:-1],
        )
        return torch.stack((edge_src, dst))

    k = min(k, n - 1)

    def _graph_counts():
        if last_id < n:
            g_counts = torch.zeros(last_id + 1, dtype=torch.long, device=device)
            g_counts.scatter_add_(0, batch, torch.ones(1, dtype=torch.long, device=device).expand_as(batch))
            return g_counts
        _ensure_sorted()
        return torch.unique_consecutive(sorted_batch, return_counts=True)[1]

    computed_pw = None
    if k >= 256 and first_id != last_id:
        g_counts = _graph_counts()
        max_g, computed_pw = torch.stack((g_counts.max(), (g_counts * g_counts).sum())).tolist()
        k = min(k, max_g - 1)
        if k == 0:
            return batch.new_empty((2, 0))

    if can_use_grid and (positions.dtype == torch.float64 or k >= 256 or n * k > 2**31 - 1):
        from ._pbc_grid import grid_neighbors

        return grid_neighbors(
            positions,
            None,
            torch.zeros(3, dtype=torch.bool, device=device),
            batch,
            cutoff,
            k,
            sort_output=True,
            return_offsets=False,
        )

    # Exact pairwise-work cost model: Direct O(sum N_g^2) beats Spatial Grid O(N)
    # whenever sum(N_g^2) <= 25M (guaranteed when n <= 4096).
    if n > 4096 and can_use_grid:
        if computed_pw is not None:
            pairwise_work = computed_pw
        elif first_id == last_id:
            pairwise_work = n * n
        else:
            g_counts = _graph_counts()
            pairwise_work = int((g_counts * g_counts).sum())
        if pairwise_work > 25_000_000:
            from ._pbc_grid import grid_neighbors

            return grid_neighbors(
                positions,
                None,
                torch.zeros(3, dtype=torch.bool, device=device),
                batch,
                cutoff,
                k,
                sort_output=True,
                return_offsets=False,
            )

    _ensure_sorted()
    if positions.dtype == torch.float32 and k < 256 and n * k <= 2**31 - 1:
        from ._obc_kernels import open_edges

        block_size = max(64, 1 << k.bit_length())
        edges = open_edges(sorted_pos, sorted_batch, cutoff, k, block_size)
    else:
        edges = _torch_edges(sorted_pos, sorted_batch, cutoff, k)
    if order is not None:
        edges = order[edges]
        edges = edges[:, edges[1].argsort(stable=True)]
    return edges


def _torch_csr(pos, batch, cutoff, k, *, order=None):
    # CUDA CSR fallback for dtypes/caps outside the Warp kernel's supported range.
    device = pos.device
    n = len(pos)
    work_dtype = torch.float32 if pos.dtype in (torch.float16, torch.bfloat16) else pos.dtype
    cutoff2 = cutoff_squared_scalar(cutoff, work_dtype)
    sizes = torch.unique_consecutive(batch, return_counts=True)[1].tolist()
    counts = torch.empty(n, dtype=torch.long, device=device)
    src_parts = []
    start = 0
    for size in sizes:
        points = pos[start : start + size]
        if points.dtype in (torch.float16, torch.bfloat16):
            points = points.float()
        chunk = max(1, 262144 // size)
        for first in range(0, size, chunk):
            targets = points[first : first + chunk]
            squared = (targets[:, None] - points).square().sum(-1)
            squared[:, first : first + len(targets)].fill_diagonal_(torch.inf)
            indices = squared.argsort(dim=1, stable=True)[:, :k]
            valid = squared.gather(1, indices) < cutoff2
            counts[start + first : start + first + len(targets)] = valid.sum(dim=1)
            src_parts.append(start + indices[valid])
        start += size

    sorted_row_ptr = torch.empty(n + 1, dtype=torch.long, device=device)
    sorted_row_ptr[0] = 0
    torch.cumsum(counts, dim=0, out=sorted_row_ptr[1:])
    sorted_edge_src = torch.cat(src_parts) if src_parts else torch.empty(0, dtype=torch.long, device=device)
    if order is None:
        return sorted_row_ptr, sorted_edge_src

    orig_counts = torch.empty_like(counts)
    orig_counts[order] = counts
    row_ptr = torch.empty(n + 1, dtype=torch.long, device=device)
    row_ptr[0] = 0
    torch.cumsum(orig_counts, dim=0, out=row_ptr[1:])
    total = int(row_ptr[-1])
    if total == 0:
        return row_ptr, torch.empty(0, dtype=torch.long, device=device)
    sorted_dst = torch.repeat_interleave(torch.arange(n, device=device, dtype=torch.long), counts)
    ranks = torch.arange(total, device=device, dtype=torch.long) - sorted_row_ptr[sorted_dst]
    dest = row_ptr[order[sorted_dst]] + ranks
    edge_src = torch.empty(total, dtype=torch.long, device=device)
    edge_src[dest] = order[sorted_edge_src]
    return row_ptr, edge_src


def _torch_csr_uncapped(pos, batch, cutoff, *, order=None):
    # CUDA uncapped CSR fallback for FP16/BF16 or sparse batch IDs without argsort.
    device = pos.device
    n = len(pos)
    work_dtype = torch.float32 if pos.dtype in (torch.float16, torch.bfloat16) else pos.dtype
    cutoff2 = cutoff_squared_scalar(cutoff, work_dtype)
    sizes = torch.unique_consecutive(batch, return_counts=True)[1].tolist()
    counts = torch.empty(n, dtype=torch.long, device=device)
    src_parts = []
    start = 0
    for size in sizes:
        points = pos[start : start + size]
        if points.dtype in (torch.float16, torch.bfloat16):
            points = points.float()
        chunk = max(1, 262144 // size)
        for first in range(0, size, chunk):
            targets = points[first : first + chunk]
            squared = (targets[:, None] - points).square().sum(-1)
            squared[:, first : first + len(targets)].fill_diagonal_(torch.inf)
            valid = squared < cutoff2
            counts[start + first : start + first + len(targets)] = valid.sum(dim=1)
            _, col = valid.nonzero(as_tuple=True)
            src_parts.append(start + col)
        start += size

    sorted_row_ptr, total = checked_uncapped_row_ptr(counts, has_offsets=False)
    sorted_edge_src = torch.cat(src_parts) if src_parts else torch.empty(0, dtype=torch.long, device=device)
    if order is None:
        return sorted_row_ptr, sorted_edge_src

    orig_counts = torch.empty_like(counts)
    orig_counts[order] = counts
    row_ptr, total = checked_uncapped_row_ptr(orig_counts, has_offsets=False)
    if total == 0:
        return row_ptr, torch.empty(0, dtype=torch.long, device=device)
    sorted_dst = torch.repeat_interleave(torch.arange(n, device=device, dtype=torch.long), counts)
    ranks = torch.arange(total, device=device, dtype=torch.long) - sorted_row_ptr[sorted_dst]
    dest = row_ptr[order[sorted_dst]] + ranks
    edge_src = torch.empty(total, dtype=torch.long, device=device)
    edge_src[dest] = order[sorted_edge_src]
    return row_ptr, edge_src


@torch.no_grad()
def neighbor_csr_obc(
    positions: Tensor,
    cutoff: float,
    batch: Tensor | None = None,
    max_neighbors: int | None = 32,
) -> tuple[Tensor, Tensor]:
    """Find the nearest incoming neighbors in direct target-major CSR format.

    Args:
        positions: Floating-point CUDA Cartesian coordinates of shape (N, 3).
        cutoff: Strict upper bound on neighbor distance.
        batch: Optional nonnegative int64 graph IDs of shape (N,) on the
            positions device; defaults to a single graph.
        max_neighbors: Positive cap on incoming edges per target, or ``None`` for
            uncapped radius search returning all neighbors within ``cutoff``.

    Returns:
        Tuple of int64 ``(row_ptr, edge_src)`` with shapes ``(N + 1,)`` and
        ``(E,)`` on ``positions.device``. Self-edges are excluded. When capped,
        each row is ordered by squared distance, then source ID.

    Raises:
        ImportError: If warp-lang is missing.
        ValueError: If positions, batch or search parameters are invalid.
    """
    if not positions.is_cuda:
        raise ValueError("The public neighbor API currently requires CUDA positions")
    k = normalize_max_neighbors(max_neighbors, allow_none=True)
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Expected positive cutoff and neighbor cap")
    if positions.ndim != 2 or positions.shape[1] != 3 or not positions.is_floating_point():
        raise ValueError("Expected floating-point Cartesian positions of shape (N, 3)")
    n = len(positions)
    device = positions.device
    is_implicit_single = batch is None
    if is_implicit_single:
        batch = torch.zeros(n, device=device, dtype=torch.long)
    if batch.shape != (n,) or batch.dtype != torch.long or batch.device != device:
        raise ValueError("Expected one int64 batch ID per node on the positions device")
    if n < 2:
        if n:
            if is_implicit_single:
                if not bool(torch.isfinite(positions).all()):
                    raise ValueError("Expected finite positions")
            else:
                all_finite, first_id = torch.stack((torch.isfinite(positions).all().long(), batch[0])).tolist()
                if not all_finite:
                    raise ValueError("Expected finite positions")
                if first_id < 0:
                    raise ValueError("Expected nonnegative batch IDs")
        return torch.zeros(n + 1, dtype=torch.long, device=device), torch.empty(0, dtype=torch.long, device=device)

    if is_implicit_single:
        if not bool(torch.isfinite(positions).all()):
            raise ValueError("Expected finite positions")
        needs_sort = 0
        first_id, last_id = 0, 0
    else:
        bmin, bmax = torch.aminmax(batch)
        all_finite, needs_sort, first_id, last_id = torch.stack(
            (torch.isfinite(positions).all().long(), (batch[1:] < batch[:-1]).any().long(), bmin, bmax)
        ).tolist()
        if not all_finite:
            raise ValueError("Expected finite positions")
        if first_id < 0:
            raise ValueError("Expected nonnegative batch IDs")

    can_use_grid = positions.dtype in (torch.float32, torch.float64) and last_id < max(n, 65536)
    order = None
    sorted_pos, sorted_batch = positions, batch

    def _ensure_sorted():
        nonlocal order, sorted_pos, sorted_batch
        if needs_sort and order is None:
            order = batch.argsort(stable=True)
            sorted_pos, sorted_batch = positions[order], batch[order]

    if k is None:
        if can_use_grid:
            from ._pbc_grid import grid_uncapped_csr

            return grid_uncapped_csr(
                positions,
                None,
                False,
                batch,
                cutoff,
                return_offsets=False,
                known_pbc_state=(last_id + 1, False, True),
            )
        _ensure_sorted()
        return _torch_csr_uncapped(sorted_pos, sorted_batch, cutoff, order=order)

    k = min(k, n - 1)

    def _graph_counts():
        if last_id < n:
            g_counts = torch.zeros(last_id + 1, dtype=torch.long, device=device)
            g_counts.scatter_add_(0, batch, torch.ones(1, dtype=torch.long, device=device).expand_as(batch))
            return g_counts
        _ensure_sorted()
        return torch.unique_consecutive(sorted_batch, return_counts=True)[1]

    # For batched graphs with large max_neighbors >= 256, clamp internal k to
    # max_graph_size - 1 so FP32 small-graph batches hit open_csr and FP64
    # batches avoid oversized heap allocations in grid_csr.
    computed_pw = None
    if k >= 256 and first_id != last_id:
        g_counts = _graph_counts()
        max_g, computed_pw = torch.stack((g_counts.max(), (g_counts * g_counts).sum())).tolist()
        k = min(k, max_g - 1)
        if k == 0:
            return (
                torch.zeros(n + 1, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.long, device=device),
            )

    # Native Warp spatial hash/grid beats the Python-looped _torch_csr fallback by 10x-200x.
    if can_use_grid and (positions.dtype == torch.float64 or k >= 256 or n * k > 2**31 - 1):
        from ._pbc_grid import grid_csr

        return grid_csr(
            positions,
            None,
            False,
            batch,
            cutoff,
            k,
            num_graphs=last_id + 1,
            validate=False,
            sort_output=True,
            return_offsets=False,
        )

    # Exact pairwise-work cost model for FP32: Direct O(sum N_g^2) beats Spatial Hash/Grid O(N)
    # whenever sum(N_g^2) <= 25M (guaranteed when n <= 4096).
    if n > 4096 and can_use_grid:
        if computed_pw is not None:
            pairwise_work = computed_pw
        elif first_id == last_id:
            pairwise_work = n * n
        else:
            g_counts = _graph_counts()
            pairwise_work = int((g_counts * g_counts).sum())
        if pairwise_work > 25_000_000:
            from ._pbc_grid import grid_csr

            # Spatial hash/grid handles interleaved batch IDs natively via inv_order.
            return grid_csr(
                positions,
                None,
                False,
                batch,
                cutoff,
                k,
                num_graphs=last_id + 1,
                validate=False,
                sort_output=True,
                return_offsets=False,
            )

    _ensure_sorted()
    if positions.dtype == torch.float32 and k < 256 and n * k <= 2**31 - 1:
        from ._obc_kernels import open_csr

        block_size = max(64, 1 << k.bit_length())
        return open_csr(sorted_pos, sorted_batch, cutoff, k, block_size, order=order)
    return _torch_csr(sorted_pos, sorted_batch, cutoff, k, order=order)


@torch.no_grad()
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
    """Fixed-shape padded (N, max_neighbors) incoming OBC neighbor matrix.

    Returns ``(neighbor_index, neighbor_counts)`` in ``torch.int32`` on
    ``positions.device``. Valid entries occupy slots ``0 .. counts[i] - 1``
    sorted by ``(distance^2, source_id)``; remaining slots hold ``fill_value``.

    When ``validate=False`` (with ``num_graphs`` set for large graphs), this
    function performs zero host-device synchronizations and is CUDA Graph
    captureable. ``validate=False`` requires finite positions and nonnegative,
    contiguous, non-decreasing (sorted) ``batch`` IDs in ``0 .. num_graphs - 1``;
    interleaved ``batch`` IDs require the default ``validate=True``.
    """
    if not positions.is_cuda:
        raise ValueError("The public neighbor API currently requires CUDA positions")
    k = normalize_max_neighbors(max_neighbors, allow_none=False)
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Expected positive cutoff and neighbor cap")
    if positions.ndim != 2 or positions.shape[1] != 3 or not positions.is_floating_point():
        raise ValueError("Expected floating-point Cartesian positions of shape (N, 3)")
    from ..._boundary import validate_fill_value

    fill_val = validate_fill_value(fill_value)
    n = len(positions)
    if batch is None:
        batch = torch.zeros(n, device=positions.device, dtype=torch.long)
        if num_graphs is None:
            num_graphs = 1
    if batch.shape != (n,) or batch.dtype != torch.long or batch.device != positions.device:
        raise ValueError("Expected one int64 batch ID per node on the positions device")
    if n < 2:
        if validate and n and not bool(torch.isfinite(positions).all()):
            raise ValueError("Expected finite positions")
        return (
            torch.full((n, k), fill_val, dtype=torch.int32, device=positions.device),
            torch.zeros(n, dtype=torch.int32, device=positions.device),
        )

    # Zero-sync hot path (assumes finite positions & sorted nonnegative batch).
    if not validate:
        if positions.dtype == torch.float32 and k < 256 and n <= 4096:
            from ._obc_kernels import open_matrix

            block_size = max(64, 1 << k.bit_length())
            return open_matrix(positions, batch, cutoff, k, block_size, fill_val)
        if positions.dtype in (torch.float32, torch.float64) and num_graphs is not None:
            from ._pbc_grid import grid_matrix

            return grid_matrix(
                positions,
                None,
                torch.zeros(3, dtype=torch.bool, device=positions.device),
                batch,
                cutoff,
                k,
                fill_value=fill_val,
                num_graphs=num_graphs,
                validate=False,
                sort_output=True,
                return_shifts=False,
            )

    all_finite, needs_sort = torch.stack(
        (torch.isfinite(positions).all().long(), (batch[1:] < batch[:-1]).any().long())
    ).tolist()
    if validate and not all_finite:
        raise ValueError("Expected finite positions")
    order = None
    if needs_sort:
        order = batch.argsort(stable=True)
        positions, batch = positions[order], batch[order]

    use_grid = False
    if positions.dtype in (torch.float32, torch.float64):
        if k >= 256 or positions.dtype == torch.float64 or n * k > 2**31 - 1:
            first_id, last_id = torch.stack((batch[0], batch[-1])).tolist()
            if first_id >= 0 and last_id < max(n, 65536):
                use_grid = True
        elif n > 4096:
            counts_g = torch.unique_consecutive(batch, return_counts=True)[1]
            pairwise_work, first_id, last_id = torch.stack(((counts_g * counts_g).sum(), batch[0], batch[-1])).tolist()
            if pairwise_work > 25_000_000 and first_id >= 0 and last_id < max(n, 65536):
                use_grid = True

    if use_grid:
        from ._pbc_grid import grid_matrix

        nbr_idx, counts = grid_matrix(
            positions,
            None,
            torch.zeros(3, dtype=torch.bool, device=positions.device),
            batch,
            cutoff,
            k,
            fill_value=fill_val,
            num_graphs=num_graphs,
            validate=validate,
            sort_output=True,
            return_shifts=False,
        )
    elif positions.dtype == torch.float32 and k < 256 and n * k <= 2**31 - 1:
        from ._obc_kernels import open_matrix

        block_size = max(64, 1 << k.bit_length())
        nbr_idx, counts = open_matrix(positions, batch, cutoff, k, block_size, fill_val)
    else:
        edges = _torch_edges(positions, batch, cutoff, min(k, n - 1))
        nbr_idx = torch.full((n, k), fill_val, dtype=torch.int32, device=positions.device)
        counts = torch.zeros(n, dtype=torch.int32, device=positions.device)
        if edges.numel():
            src, dst = edges[0], edges[1]
            counts = torch.bincount(dst, minlength=n).to(torch.int32)
            starts = counts.cumsum(0) - counts
            ranks = torch.arange(len(dst), device=positions.device, dtype=torch.long) - starts[dst]
            nbr_idx[dst, ranks] = src.to(torch.int32)

    if order is not None:
        valid = torch.arange(k, device=positions.device)[None] < counts[:, None]
        safe_idx = torch.where(valid, nbr_idx, 0).long()
        mapped = torch.where(valid, order[safe_idx].to(torch.int32), fill_val)
        out_idx = torch.empty_like(nbr_idx)
        out_cnt = torch.empty_like(counts)
        out_idx[order] = mapped
        out_cnt[order] = counts
        return out_idx, out_cnt
    return nbr_idx, counts
