"""Shared exact kNN input checks and conversion of ranked slots to COO."""

import math
import operator

import torch
from torch import Tensor

from ._boundary import validate_fill_value

MAX_K = 1024
MAX_SLOTS = 2**31 - 1
FP32_SAFE_PEAK = 1e6


def inputs(positions, k, batch, device, num_graphs, compact, *, double=True, allow_none_batch=False):
    if positions.device.type != device or positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"Expected {device} positions of shape (N, 3)")
    if positions.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected float32 or float64 positions")
    if isinstance(k, bool) or not 1 <= operator.index(k) <= MAX_K:
        raise ValueError(f"Expected integer k in [1, {MAX_K}]")
    k = operator.index(k)
    n = len(positions)
    if compact:
        k = min(k, max(n - 1, 0))
    if n * max(3, k) > MAX_SLOTS:
        raise OverflowError("kNN input or output exceeds int32 indexing")
    if batch is None:
        if not allow_none_batch:
            batch = torch.zeros(n, device=positions.device, dtype=torch.long)
    elif batch.shape != (n,) or batch.device != positions.device or batch.dtype != torch.long:
        raise ValueError("Expected one int64 batch ID per atom on the positions device")
    if num_graphs is not None and operator.index(num_graphs) < int(n > 0):
        raise ValueError("Invalid num_graphs")
    pos = positions.detach()
    if double and pos.dtype != torch.float64:
        pos = pos.double()
    return pos.contiguous(), None if batch is None else batch.contiguous(), k


def validate_values(pos, labels, num_graphs, *sizes):
    # Transfer scalar validation results and launch dimensions together.
    low, high = torch.aminmax(pos, dim=0)
    peak_t = torch.maximum(-low, high).amax().double()
    if labels is None:
        invalid = torch.zeros((), device=pos.device, dtype=torch.float64)
    else:
        bad = labels < 0
        if num_graphs is not None:
            bad = bad | (labels >= num_graphs)
        invalid = bad.any().double()
    peak, bad_batch, *values = torch.stack((peak_t, invalid, *(s.double() for s in sizes))).tolist()
    if not math.isfinite(peak):
        raise ValueError("Expected finite positions")
    if peak > math.sqrt(torch.finfo(torch.float64).max) / 4:
        raise OverflowError("Coordinates exceed the safe squared distance range")
    if bad_batch:
        raise ValueError("Expected nonnegative batch IDs below num_graphs")
    return peak, low, high, [int(v) for v in values]


def allocate(pos, k, fill_value):
    indices = torch.full((len(pos), k), validate_fill_value(fill_value), dtype=torch.int32, device=pos.device)
    return indices, indices.new_zeros(len(pos))


def prepare(positions, k, batch, device, fill_value, num_graphs, validate, *, compact=False, double=True):
    pos, labels, k = inputs(positions, k, batch, device, num_graphs, compact, double=double)
    if validate and len(pos):
        peak, _, _, _ = validate_values(pos, labels, num_graphs)
        if not double and pos.dtype == torch.float32 and peak > FP32_SAFE_PEAK:
            pos = pos.double()
    return pos, labels, *allocate(pos, k, fill_value)


def compact(indices: Tensor, counts: Tensor, shifts: Tensor | None = None, *, uniform: bool = False):
    n, k = indices.shape
    if n == 0 or k == 0:
        edges = torch.empty((2, 0), dtype=torch.long, device=indices.device)
        return edges if shifts is None else (edges, torch.empty((0, 3), dtype=torch.long, device=indices.device))
    if uniform or bool((counts == k).all()):
        target = torch.arange(n, device=indices.device, dtype=torch.long).repeat_interleave(k)
        edges = torch.stack((indices.reshape(-1).long(), target))
        return edges if shifts is None else (edges, shifts.reshape(-1, 3))
    ranks = torch.arange(k, device=indices.device)
    target, rank = (ranks[None, :] < counts[:, None]).nonzero(as_tuple=True)
    edges = torch.stack((indices[target, rank].long(), target))
    return edges if shifts is None else (edges, shifts[target, rank])


def open_api(select):
    @torch.no_grad()
    def knn_list_obc(positions: Tensor, k: int, batch: Tensor | None = None) -> Tensor:
        """Return exact open kNN edges (source, target) in target and rank order."""
        return select(positions, k, batch, -1, None, True, compact=True)

    @torch.no_grad()
    def knn_matrix_obc(
        positions: Tensor,
        k: int,
        batch: Tensor | None = None,
        *,
        fill_value: int = -1,
        num_graphs: int | None = None,
        validate: bool = True,
    ) -> tuple[Tensor, Tensor]:
        """Return ranked int32 source indices (N,k) and valid counts (N,)."""
        return select(positions, k, batch, fill_value, num_graphs, validate)

    return knn_list_obc, knn_matrix_obc
