"""Exact CUDA top-k radius graph for open boundaries."""

import math

import torch
import triton
import triton.language as tl

from ..._boundary import cutoff_squared_scalar, normalize_max_neighbors


@triton.jit
def _select(d2, source, valid, K: tl.constexpr, B: tl.constexpr, LOG: tl.constexpr):
    if d2.dtype == tl.float32:
        key = (d2.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | source.to(tl.uint64)
        candidates = tl.where(valid, ~key, 0)
        if K == 1:
            winners = tl.max(candidates, 0) + tl.full((1,), 0, tl.uint64)
        else:
            winners = tl.topk(candidates, K)
        return tl.where(winners != 0, (~winners).to(tl.uint32).to(tl.int32), -1)
    else:
        # Explicit lexicographic compare avoids quantizing FP64 distances.
        dist = tl.where(valid, d2, float("inf"))
        ids = tl.where(valid, source, -1).to(tl.int32)
        lane = tl.arange(0, B)
        for level in tl.static_range(1, LOG + 1):
            for step in tl.static_range(level):
                stride = 1 << (level - 1 - step)
                partner = lane ^ stride
                other = tl.gather(dist, partner, 0)
                idx = tl.gather(ids, partner, 0)
                take_min = ((lane & (1 << level)) == 0) == ((lane & stride) == 0)
                less = (other < dist) | ((other == dist) & (idx < ids))
                swap = take_min == less
                dist = tl.where(swap, other, dist)
                ids = tl.where(swap, idx, ids)
        return tl.gather(ids, tl.arange(0, K), 0)


@triton.jit
def _open(pos, order, starts, ends, r2, out, K: tl.constexpr, B: tl.constexpr, LOG: tl.constexpr):
    t = tl.program_id(0)
    offset = tl.load(starts + t) + tl.arange(0, B)
    valid = offset < tl.load(ends + t)
    src = tl.load(order + offset, valid, 0)
    dx = tl.load(pos + src * 3) - tl.load(pos + t * 3)
    dy = tl.load(pos + src * 3 + 1) - tl.load(pos + t * 3 + 1)
    dz = tl.load(pos + src * 3 + 2) - tl.load(pos + t * 3 + 2)
    d2 = tl.fma(dz, dz, tl.fma(dx, dx, dy * dy))
    selected = _select(d2, src, valid & (src != t) & (d2 < tl.load(r2)), K, B, LOG)
    tl.store(out + t * K + tl.arange(0, K), selected)


@triton.jit
def _open_csr(pos, order, starts, ends, r2, out, counts, cap, K: tl.constexpr, B: tl.constexpr, LOG: tl.constexpr):
    t = tl.program_id(0)
    offset = tl.load(starts + t) + tl.arange(0, B)
    valid = offset < tl.load(ends + t)
    src = tl.load(order + offset, valid, 0)
    dx = tl.load(pos + src * 3) - tl.load(pos + t * 3)
    dy = tl.load(pos + src * 3 + 1) - tl.load(pos + t * 3 + 1)
    dz = tl.load(pos + src * 3 + 2) - tl.load(pos + t * 3 + 2)
    d2 = tl.fma(dz, dz, tl.fma(dx, dx, dy * dy))
    selected = _select(d2, src, valid & (src != t) & (d2 < tl.load(r2)), K, B, LOG)
    lane = tl.arange(0, K)
    tl.store(out + t.to(tl.int64) * K + lane, selected)
    tl.store(counts + t, tl.sum(((lane < cap) & (selected >= 0)).to(tl.int32), 0))


@triton.jit
def _pack_csr_obc(selected, row_ptr, edge_src, n, cap, M: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    t = pid * M + tl.arange(0, M)
    t_valid = t < n
    lane = tl.arange(0, K)
    src = tl.load(selected + t[:, None].to(tl.int64) * K + lane[None, :], t_valid[:, None], -1)
    valid = t_valid[:, None] & (lane[None, :] < cap) & (src >= 0)
    start = tl.load(row_ptr + t, t_valid, 0)
    tl.store(edge_src + start[:, None] + lane[None, :].to(tl.int64), src.to(tl.int64), valid)


@torch.no_grad()
def neighbor_list_obc(
    positions: torch.Tensor,
    cutoff: float,
    batch: torch.Tensor | None = None,
    max_neighbors: int | None = 32,
) -> torch.Tensor:
    """Return incoming CUDA FP32/FP64 edges sorted by distance and source ID.

    Args:
        positions: Cartesian CUDA coordinates (N, 3), float32 or float64.
        cutoff: Strict positive distance cutoff.
        batch: Optional nonnegative int64 graph IDs of shape (N,) on
            positions.device; defaults to a single graph. Callers should pass
            consecutive IDs ``0 .. B - 1`` grouped by graph; large-graph spatial
            workspaces scale with ``max(batch) + 1`` and do not remap sparse or
            arbitrary IDs.
        max_neighbors: Positive incoming cap per target, or ``None`` for
            uncapped radius search; defaults to 32.
    """
    pos = positions
    k = normalize_max_neighbors(max_neighbors, allow_none=True)
    if not pos.is_cuda or pos.ndim != 2 or pos.shape[1] != 3 or pos.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected FP32 or FP64 CUDA positions")
    if batch is None:
        batch = torch.zeros(len(pos), device=pos.device, dtype=torch.long)
    if batch.shape != (len(pos),) or batch.dtype != torch.long or batch.device != pos.device:
        raise ValueError("Invalid graph IDs")
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Invalid cutoff or neighbor cap")
    if len(pos) < 2:
        if len(pos):
            if not bool(pos.isfinite().all()):
                raise ValueError("Expected finite positions")
            if k is None and int(batch[0]) < 0:
                raise ValueError("Expected nonnegative batch IDs")
        return batch.new_empty((2, 0))
    all_finite, needs_sort = torch.stack((pos.isfinite().all().long(), (batch[1:] < batch[:-1]).any().long())).tolist()
    if not all_finite:
        raise ValueError("Expected finite positions")
    if k is None:
        from ._obc_grid import open_grid_uncapped

        return open_grid_uncapped(pos, cutoff, batch, return_csr=False)
    if needs_sort:
        groups, order = batch.sort(stable=True)
    else:
        groups = batch.contiguous()
        order = torch.arange(len(pos), device=pos.device, dtype=torch.long)
    starts = torch.searchsorted(groups, batch.contiguous())
    ends = torch.searchsorted(groups, batch.contiguous(), right=True)
    sizes = ends - starts
    maximum = int(sizes.max())
    cap = min(k, maximum)
    K = triton.next_power_of_2(cap)
    B = triton.next_power_of_2(maximum)
    # 2D cost model: single-tile _open runs in O(N * B log B) and spills above B=4096.
    if pos.dtype == torch.float32 and cap <= 64 and (B > 4096 or (B >= 2048 and len(pos) * B > 25_000_000)):
        from ._obc_grid import open_grid_graph

        return open_grid_graph(pos, cutoff, batch, cap)
    if B > 65536:
        raise ValueError("Graph exceeds Triton tile limit")
    selected = torch.empty((len(pos), K), device=pos.device, dtype=torch.int32)
    with torch.cuda.device(pos.device):
        _open[(len(pos),)](
            pos.contiguous(),
            order,
            starts,
            ends,
            pos.new_tensor(cutoff_squared_scalar(cutoff, pos.dtype)),
            selected,
            K,
            B,
            B.bit_length() - 1,
        )
    selected = selected[:, :cap]
    row, slot = (selected >= 0).nonzero(as_tuple=True)
    return torch.stack((selected[row, slot].long(), row))


@torch.no_grad()
def neighbor_csr_obc(
    positions: torch.Tensor,
    cutoff: float,
    batch: torch.Tensor | None = None,
    max_neighbors: int | None = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return incoming CUDA FP32/FP64 neighbors directly in target-major CSR format.

    Args:
        positions: Cartesian CUDA coordinates (N, 3), float32 or float64.
        cutoff: Strict positive distance cutoff.
        batch: Optional nonnegative int64 graph IDs of shape (N,) on
            positions.device; defaults to a single graph.
        max_neighbors: Positive incoming cap per target, or ``None`` for
            uncapped radius search; defaults to 32.

    Returns:
        Tuple of int64 ``(row_ptr, edge_src)`` with shapes ``(N + 1,)`` and
        ``(E,)`` on ``positions.device``.
    """
    pos = positions
    k = normalize_max_neighbors(max_neighbors, allow_none=True)
    if not pos.is_cuda or pos.ndim != 2 or pos.shape[1] != 3 or pos.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected FP32 or FP64 CUDA positions")
    n = len(pos)
    is_implicit_single = batch is None
    if is_implicit_single:
        batch = torch.zeros(n, device=pos.device, dtype=torch.long)
    if batch.shape != (n,) or batch.dtype != torch.long or batch.device != pos.device:
        raise ValueError("Invalid graph IDs")
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Invalid cutoff or neighbor cap")
    if n < 2:
        if n:
            if is_implicit_single:
                if not bool(pos.isfinite().all()):
                    raise ValueError("Expected finite positions")
            else:
                all_finite, first_id = torch.stack((pos.isfinite().all().long(), batch[0])).tolist()
                if not all_finite:
                    raise ValueError("Expected finite positions")
                if first_id < 0:
                    raise ValueError("Expected nonnegative batch IDs")
        return torch.zeros(n + 1, device=pos.device, dtype=torch.long), batch.new_empty(0)
    if is_implicit_single:
        if not bool(pos.isfinite().all()):
            raise ValueError("Expected finite positions")
        needs_sort, first_id, last_id = 0, 0, 0
    else:
        bmin, bmax = torch.aminmax(batch)
        all_finite, needs_sort, first_id, last_id = torch.stack(
            (pos.isfinite().all().long(), (batch[1:] < batch[:-1]).any().long(), bmin, bmax)
        ).tolist()
        if not all_finite:
            raise ValueError("Expected finite positions")
        if first_id < 0:
            raise ValueError("Expected nonnegative batch IDs")
    if k is None:
        from ._obc_grid import open_grid_uncapped

        return open_grid_uncapped(pos, cutoff, batch, return_csr=True, known_bounds=(first_id, last_id))
    if first_id == last_id:
        maximum = n
        starts = ends = order = None
    else:
        if needs_sort:
            groups, order = batch.sort(stable=True)
        else:
            groups = batch.contiguous()
            order = torch.arange(n, device=pos.device, dtype=torch.long)
        starts = torch.searchsorted(groups, batch.contiguous())
        ends = torch.searchsorted(groups, batch.contiguous(), right=True)
        maximum = int((ends - starts).max())
    cap = min(k, maximum)
    K = triton.next_power_of_2(cap)
    B = triton.next_power_of_2(maximum)
    if pos.dtype == torch.float32 and cap <= 128 and (B > 4096 or (B >= 2048 and n * B > 25_000_000)):
        from ._obc_grid import open_grid_csr

        return open_grid_csr(pos, cutoff, batch, cap, known_bounds=(first_id, last_id))
    if B > 65536:
        raise ValueError("Graph exceeds Triton tile limit")
    if n * K >= 2**31:
        raise ValueError("Edge capacity exceeds Triton index limit")
    if starts is None:
        order = torch.arange(n, device=pos.device, dtype=torch.long)
        starts = torch.zeros(n, device=pos.device, dtype=torch.long)
        ends = torch.full((n,), n, device=pos.device, dtype=torch.long)
    selected = torch.empty((n, K), device=pos.device, dtype=torch.int32)
    counts = torch.empty(n, device=pos.device, dtype=torch.int32)
    M = max(1, min(16, 256 // K))
    with torch.cuda.device(pos.device):
        _open_csr[(n,)](
            pos.contiguous(),
            order,
            starts,
            ends,
            pos.new_tensor(cutoff_squared_scalar(cutoff, pos.dtype)),
            selected,
            counts,
            cap,
            K,
            B,
            B.bit_length() - 1,
        )
        row_ptr = torch.empty(n + 1, device=pos.device, dtype=torch.long)
        row_ptr[0] = 0
        torch.cumsum(counts, dim=0, dtype=torch.long, out=row_ptr[1:])
        total = int(row_ptr[-1])
        edge_src = batch.new_empty(total)
        if total:
            _pack_csr_obc[(triton.cdiv(n, M),)](
                selected, row_ptr, edge_src, n, cap, M, K, num_warps=4 if M * K >= 256 else 2
            )
    return row_ptr, edge_src


@torch.no_grad()
def neighbor_matrix_obc(
    positions: torch.Tensor,
    cutoff: float,
    batch: torch.Tensor | None = None,
    max_neighbors: int = 32,
    *,
    fill_value: int = -1,
    num_graphs: int | None = None,
    validate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fixed-shape padded (N, max_neighbors) CUDA OBC neighbor matrix.

    When ``validate=False``, callers must pass finite positions and
    nonnegative, contiguous, non-decreasing (sorted) ``batch`` IDs; interleaved
    ``batch`` IDs require the default ``validate=True``.
    """
    from ..._boundary import validate_fill_value

    del num_graphs
    pos = positions
    k = normalize_max_neighbors(max_neighbors, allow_none=False)
    fill_val = validate_fill_value(fill_value)
    if not pos.is_cuda or pos.ndim != 2 or pos.shape[1] != 3 or pos.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected FP32 or FP64 CUDA positions")
    if batch is None:
        batch = torch.zeros(len(pos), device=pos.device, dtype=torch.long)
    if batch.shape != (len(pos),) or batch.dtype != torch.long or batch.device != pos.device:
        raise ValueError("Invalid graph IDs")
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Invalid cutoff or neighbor cap")
    n = len(pos)
    if n < 2:
        if validate and n and not bool(pos.isfinite().all()):
            raise ValueError("Expected finite positions")
        return (
            torch.full((n, k), fill_val, device=pos.device, dtype=torch.int32),
            torch.zeros(n, device=pos.device, dtype=torch.int32),
        )
    if validate:
        all_finite, needs_sort = torch.stack(
            (pos.isfinite().all().long(), (batch[1:] < batch[:-1]).any().long())
        ).tolist()
        if not all_finite:
            raise ValueError("Expected finite positions")
    else:
        needs_sort = False
    if needs_sort:
        groups, order = batch.sort(stable=True)
    else:
        groups = batch.contiguous()
        order = torch.arange(n, device=pos.device, dtype=torch.long)
    starts = torch.searchsorted(groups, batch.contiguous())
    ends = torch.searchsorted(groups, batch.contiguous(), right=True)
    maximum = int((ends - starts).max())
    cap = min(k, maximum)
    K = triton.next_power_of_2(cap)
    B = triton.next_power_of_2(maximum)
    if pos.dtype == torch.float32 and cap <= 64 and (B > 4096 or (B >= 2048 and n * B > 25_000_000)):
        from ._obc_grid import open_grid_matrix

        return open_grid_matrix(pos, cutoff, batch, cap, k, fill_val)
    if B > 65536:
        raise ValueError("Graph exceeds Triton tile limit")
    selected = torch.empty((n, K), device=pos.device, dtype=torch.int32)
    with torch.cuda.device(pos.device):
        _open[(n,)](
            pos.contiguous(),
            order,
            starts,
            ends,
            pos.new_tensor(cutoff_squared_scalar(cutoff, pos.dtype)),
            selected,
            K,
            B,
            B.bit_length() - 1,
        )
    sliced = selected[:, :cap]
    valid = sliced >= 0
    counts = valid.sum(dim=1, dtype=torch.int32)
    if fill_val != -1:
        sliced = torch.where(valid, sliced, fill_val)
    if cap == k:
        return sliced.contiguous(), counts
    out = torch.full((n, k), fill_val, device=pos.device, dtype=torch.int32)
    out[:, :cap] = sliced
    return out, counts
