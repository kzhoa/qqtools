"""Graph grouping and spatial ordering shared by exact CUDA kNN kernels."""

import torch

from .._boundary import validate_fill_value
from .._knn import FP32_SAFE_PEAK, allocate, inputs, validate_values

BLOCK = 64
SUPER = 16


def _spatial_order(pos, labels, low=None, high=None):
    # 21-bit Morton order is only a locality heuristic. Exact Cartesian bounds
    # on each block determine pruning, even with coincident or distant outliers.
    if low is None or high is None:
        low, high = torch.aminmax(pos, dim=0)
    eps = 1e-30 if pos.dtype == torch.float32 else 1e-150
    span = (high - low).clamp_min(eps)
    xyz = ((pos - low) / span * 2097151.0).clamp(0.0, 2097151.0).long()
    for bits, mask in (
        (32, 0x001F00000000FFFF),
        (16, 0x001F0000FF0000FF),
        (8, 0x100F00F00F00F00F),
        (4, 0x10C30C30C30C30C3),
        (2, 0x1249249249249249),
    ):
        xyz = (xyz | (xyz << bits)) & mask
    x, y, z = xyz.unbind(1)
    perm = (x | (y << 1) | (z << 2)).argsort()
    if labels is None:
        return perm
    return perm[labels[perm].argsort(stable=True)]


def _boxes(pos):
    pad = -len(pos) % BLOCK
    padded = torch.cat((pos, pos[-1:].expand(pad, 3))) if pad else pos
    low, high = torch.aminmax(padded.view(-1, BLOCK, 3), dim=1)
    boxes = torch.cat((low, high), dim=1)
    n_boxes = len(boxes)
    if n_boxes < SUPER * 2:
        return boxes, None
    spad = -n_boxes % SUPER
    lo_b = torch.cat((low, low[-1:].expand(spad, 3))) if spad else low
    hi_b = torch.cat((high, high[-1:].expand(spad, 3))) if spad else high
    s_low = lo_b.view(-1, SUPER, 3).amin(dim=1)
    s_high = hi_b.view(-1, SUPER, 3).amax(dim=1)
    return boxes, torch.cat((s_low, s_high), dim=1)


def cuda_select(launch, pack):
    def select(positions, k, batch, fill_value, num_graphs, validate, *, compact=False):
        fill_val = validate_fill_value(fill_value)
        pos, labels, k = inputs(positions, k, batch, "cuda", num_graphs, compact, double=False, allow_none_batch=True)
        n = len(pos)
        if not n:
            if compact:
                return torch.empty((2, 0), dtype=torch.long, device=pos.device)
            return allocate(pos, k, fill_val)

        with torch.cuda.device(pos.device):
            low = high = None
            if labels is None:
                maximum = n
                total = n * min(k, max(n - 1, 0))
                if validate:
                    peak, low, high, _ = validate_values(pos, None, num_graphs)
                    if pos.dtype == torch.float32 and peak > FP32_SAFE_PEAK:
                        pos = pos.double()
                        low, high = low.double(), high.double()
                if compact:
                    k = min(k, maximum - 1)
                    if not k:
                        return torch.empty((2, 0), dtype=torch.long, device=pos.device)
                if maximum < 2:
                    return allocate(pos, k, fill_val)
                start = torch.zeros(n, dtype=torch.int32, device=pos.device)
                end = torch.full((n,), n, dtype=torch.int32, device=pos.device)
                order = torch.arange(n, dtype=torch.long, device=pos.device)
                boxes = super_boxes = None
                if maximum >= 4096:
                    order = _spatial_order(pos, None, low, high)
                    pos = pos[order]
                    boxes, super_boxes = _boxes(pos)
            else:
                if validate:
                    needs_sort_t = (labels[1:] < labels[:-1]).any()
                    start = torch.searchsorted(labels, labels, out_int32=True)
                    end = torch.searchsorted(labels, labels, right=True, out_int32=True)
                    sizes = end - start
                    extra = [needs_sort_t, sizes.max()]
                    if compact:
                        extra.append((sizes - 1).clamp_max(k).sum())
                    peak, low, high, vals = validate_values(pos, labels, num_graphs, *extra)
                    needs_sort = bool(vals[0])
                    maximum = vals[1]
                    total = vals[2] if compact else 0
                    if pos.dtype == torch.float32 and peak > FP32_SAFE_PEAK:
                        pos = pos.double()
                        low, high = low.double(), high.double()
                    if needs_sort:
                        groups, order = labels.sort(stable=True)
                        start = torch.searchsorted(groups, groups, out_int32=True)
                        end = torch.searchsorted(groups, groups, right=True, out_int32=True)
                        sizes = end - start
                        if compact:
                            maximum, total = torch.stack(
                                (sizes.max().double(), (sizes - 1).clamp_max(k).sum().double())
                            ).tolist()
                            maximum, total = int(maximum), int(total)
                        else:
                            maximum = int(sizes.max())
                    else:
                        order = torch.arange(n, dtype=torch.long, device=pos.device)
                else:
                    needs_sort = False
                    order = torch.arange(n, dtype=torch.long, device=pos.device)
                    start = torch.searchsorted(labels, labels, out_int32=True)
                    end = torch.searchsorted(labels, labels, right=True, out_int32=True)
                    maximum = n
                    total = 0

                if compact:
                    k = min(k, maximum - 1)
                    if not k:
                        return torch.empty((2, 0), dtype=torch.long, device=pos.device)
                if maximum < 2:
                    return allocate(pos, k, fill_val)
                boxes = super_boxes = None
                if maximum >= 4096:
                    order = _spatial_order(pos, labels, low, high)
                    pos = pos[order]
                    boxes, super_boxes = _boxes(pos)
                elif needs_sort:
                    pos = pos[order]

            indices = torch.empty((n, k), dtype=torch.int32, device=pos.device)
            counts = torch.empty(n, dtype=torch.int32, device=pos.device)
            launch(pos, order, start, end, indices, counts, maximum, boxes, super_boxes, fill_val)
            if not compact:
                return indices, counts
            # Open graph sizes determine E before selection, so packing
            # needs neither a second host transfer nor a slot mask.
            edges = torch.empty((2, total), dtype=torch.long, device=pos.device)
            pack(indices, counts, counts.cumsum(0, dtype=torch.int32), edges)
            return edges

    return select
