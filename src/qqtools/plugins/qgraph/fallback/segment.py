from __future__ import annotations

import math

import torch
from torch import Tensor

from .bilinear import _DEFAULT_CHUNK_EDGES, _iter_row_blocks


def segment_sum_forward_impl(
    edge_feat: Tensor,
    row_ptr: Tensor,
    *,
    chunk_edges: int = _DEFAULT_CHUNK_EDGES,
) -> Tensor:
    """Deterministic zero-atomic pure-PyTorch CSR segment sum."""
    num_dst = row_ptr.shape[0] - 1
    num_edges = edge_feat.shape[0]
    trailing = edge_feat.shape[1:]
    d_total = math.prod(trailing) if trailing else 1

    out = torch.zeros((num_dst, *trailing), dtype=edge_feat.dtype, device=edge_feat.device)
    if num_dst == 0 or num_edges == 0 or d_total == 0:
        return out

    x_2d = edge_feat.contiguous().view(num_edges, d_total)
    out_2d = out.view(num_dst, d_total)
    ptr_list = row_ptr.detach().cpu().tolist()
    device = edge_feat.device

    for r0, r1, max_deg in _iter_row_blocks(ptr_list, chunk_edges):
        if r1 - r0 == 1:
            e0 = ptr_list[r0]
            e1 = ptr_list[r1]
            acc = torch.zeros((d_total,), dtype=edge_feat.dtype, device=device)
            for s in range(e0, e1, chunk_edges):
                t = min(s + chunk_edges, e1)
                acc = acc + x_2d[s:t].sum(dim=0)
            out_2d[r0] = acc
            continue

        starts = row_ptr[r0:r1].unsqueeze(1)
        ends = row_ptr[r0 + 1 : r1 + 1].unsqueeze(1)
        offsets = torch.arange(max_deg, dtype=torch.int64, device=device).unsqueeze(0)
        slots = starts + offsets
        valid = slots < ends
        safe_slots = slots.clamp_max(num_edges - 1)
        vals = x_2d.index_select(0, safe_slots.reshape(-1)).view(r1 - r0, max_deg, d_total)
        valid_mask = valid.unsqueeze(-1)
        out_2d[r0:r1] = torch.where(valid_mask, vals, torch.zeros_like(vals)).sum(dim=1)

    return out


def segment_gather_forward_impl(
    node_feat: Tensor,
    edge_dst: Tensor,
) -> Tensor:
    """Deterministic pure-PyTorch CSR segment gather: ``out[e] = node_feat[edge_dst[e]]``."""
    num_edges = edge_dst.shape[0]
    trailing = node_feat.shape[1:]
    if num_edges == 0:
        return torch.zeros((0, *trailing), dtype=node_feat.dtype, device=node_feat.device)
    return node_feat.contiguous().index_select(0, edge_dst).contiguous()
