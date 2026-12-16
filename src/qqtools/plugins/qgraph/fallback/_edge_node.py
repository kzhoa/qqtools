from __future__ import annotations

import torch
from torch import Tensor

from .bilinear import _DEFAULT_CHUNK_EDGES, _iter_row_blocks


def edge_node_dot_forward_impl(
    edge_basis: Tensor,
    node_feat: Tensor,
    side_idx: Tensor,
    group_offsets: Tensor,
    *,
    chunk_edges: int = _DEFAULT_CHUNK_EDGES,
) -> Tensor:
    """Deterministic chunked pure-PyTorch ``edge x node -> edge`` grouped dot product."""
    num_edges = edge_basis.shape[0]
    num_groups = group_offsets.shape[0] - 1
    c_dim = node_feat.shape[2]

    out = torch.zeros((num_edges, num_groups, c_dim), dtype=node_feat.dtype, device=node_feat.device)
    if num_edges == 0 or num_groups == 0 or c_dim == 0:
        return out

    b_c = edge_basis.contiguous()
    x_c = node_feat.contiguous()
    offsets = group_offsets.detach().cpu().tolist()

    for s in range(0, num_edges, chunk_edges):
        t = min(s + chunk_edges, num_edges)
        b_blk = b_c[s:t]  # [B, M]
        x_blk = x_c.index_select(0, side_idx[s:t])  # [B, M, C]
        for g in range(num_groups):
            m0, m1 = offsets[g], offsets[g + 1]
            out[s:t, g, :] = (b_blk[:, m0:m1].unsqueeze(-1) * x_blk[:, m0:m1, :]).sum(dim=1)

    return out


def edge_basis_grad_forward_impl(
    grad_out: Tensor,
    node_feat: Tensor,
    side_idx: Tensor,
    m_to_group: Tensor,
    *,
    chunk_edges: int = _DEFAULT_CHUNK_EDGES,
) -> Tensor:
    """Deterministic chunked pure-PyTorch basis gradient ``dB[e, m] = sum_c U[e, g(m), c] X[node(e), m, c]``."""
    num_edges = grad_out.shape[0]
    m_dim = m_to_group.shape[0]
    c_dim = node_feat.shape[2]

    out = torch.zeros((num_edges, m_dim), dtype=node_feat.dtype, device=node_feat.device)
    if num_edges == 0 or m_dim == 0 or c_dim == 0:
        return out

    u_c = grad_out.contiguous()
    x_c = node_feat.contiguous()

    for s in range(0, num_edges, chunk_edges):
        t = min(s + chunk_edges, num_edges)
        u_blk = u_c[s:t].index_select(1, m_to_group)  # [B, M, C]
        x_blk = x_c.index_select(0, side_idx[s:t])  # [B, M, C]
        out[s:t] = (u_blk * x_blk).sum(dim=2)

    return out


def node_aggregate_forward_impl(
    edge_basis: Tensor,
    grad_out: Tensor,
    agg_ptr: Tensor,
    agg_edge: Tensor | None,
    m_to_group: Tensor,
    *,
    chunk_edges: int = _DEFAULT_CHUNK_EDGES,
) -> Tensor:
    """Deterministic zero-atomic pure-PyTorch CSR node aggregation for ``edge_node_dot``."""
    num_nodes = agg_ptr.shape[0] - 1
    num_edges = edge_basis.shape[0]
    m_dim = m_to_group.shape[0]
    c_dim = grad_out.shape[2]

    out = torch.zeros((num_nodes, m_dim, c_dim), dtype=grad_out.dtype, device=grad_out.device)
    if num_nodes == 0 or num_edges == 0 or m_dim == 0 or c_dim == 0:
        return out

    b_c = edge_basis.contiguous()
    u_c = grad_out.contiguous()
    ptr_list = agg_ptr.detach().cpu().tolist()
    device = grad_out.device

    for r0, r1, max_deg in _iter_row_blocks(ptr_list, chunk_edges):
        if r1 - r0 == 1:
            t0 = ptr_list[r0]
            t1 = ptr_list[r1]
            acc = torch.zeros((m_dim, c_dim), dtype=grad_out.dtype, device=device)
            for s in range(t0, t1, chunk_edges):
                t = min(s + chunk_edges, t1)
                if agg_edge is None:
                    b_blk = b_c[s:t]  # [B, M]
                    u_blk = u_c[s:t].index_select(1, m_to_group)  # [B, M, C]
                else:
                    e_idx = agg_edge[s:t]
                    b_blk = b_c.index_select(0, e_idx)
                    u_blk = u_c.index_select(0, e_idx).index_select(1, m_to_group)
                acc = acc + (b_blk.unsqueeze(-1) * u_blk).sum(dim=0)
            out[r0] = acc
            continue

        starts = agg_ptr[r0:r1].unsqueeze(1)
        ends = agg_ptr[r0 + 1 : r1 + 1].unsqueeze(1)
        offsets = torch.arange(max_deg, dtype=torch.int64, device=device).unsqueeze(0)
        slots = starts + offsets
        valid = slots < ends
        safe_slots = slots.clamp_max(num_edges - 1)
        flat_slots = safe_slots.reshape(-1)
        edge_ids = flat_slots if agg_edge is None else agg_edge.index_select(0, flat_slots)

        b_blk = b_c.index_select(0, edge_ids).view(r1 - r0, max_deg, m_dim, 1)
        u_blk = u_c.index_select(0, edge_ids).index_select(1, m_to_group).view(r1 - r0, max_deg, m_dim, c_dim)
        valid_mask = valid.view(r1 - r0, max_deg, 1, 1)
        prod = b_blk * u_blk
        out[r0:r1] = torch.where(valid_mask, prod, torch.zeros_like(prod)).sum(dim=1)

    return out
