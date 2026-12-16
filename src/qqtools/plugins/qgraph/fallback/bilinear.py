from __future__ import annotations

import math

import torch
from torch import Tensor

_DEFAULT_CHUNK_EDGES = 4096
_MAX_ROWS_PER_BLOCK = 512


def _iter_row_blocks(ptr_list: list[int], chunk_edges: int = _DEFAULT_CHUNK_EDGES):
    """Yield ``(r0, r1, max_deg)`` blocks for deterministic CSR row reduction."""
    num_rows = len(ptr_list) - 1
    r = 0
    while r < num_rows:
        deg = ptr_list[r + 1] - ptr_list[r]
        if deg == 0:
            r += 1
            continue
        if deg >= chunk_edges:
            yield r, r + 1, deg
            r += 1
            continue
        r0 = r
        max_deg = deg
        r += 1
        while r < num_rows and (r - r0) < _MAX_ROWS_PER_BLOCK:
            next_deg = ptr_list[r + 1] - ptr_list[r]
            next_max = max_deg if next_deg <= max_deg else next_deg
            if (r - r0 + 1) * next_max > chunk_edges:
                break
            max_deg = next_max
            r += 1
        yield r0, r, max_deg


def spmm_forward_impl(
    weight: Tensor,
    x: Tensor,
    edge_src: Tensor,
    row_ptr: Tensor,
    *,
    chunk_edges: int = _DEFAULT_CHUNK_EDGES,
) -> Tensor:
    """Deterministic zero-atomic pure-PyTorch CSR SpMM."""
    num_dst = row_ptr.shape[0] - 1
    num_edges = weight.shape[0]
    num_heads = weight.shape[1]
    m_dims = x.shape[1:-1]
    m_prod = math.prod(m_dims) if m_dims else 1
    c_total = x.shape[-1]
    k_dim = c_total // num_heads

    out = torch.zeros((num_dst, *m_dims, c_total), dtype=x.dtype, device=x.device)
    if num_dst == 0 or num_edges == 0 or m_prod == 0 or c_total == 0:
        return out

    x_4d = x.contiguous().view(x.shape[0], m_prod, num_heads, k_dim)
    out_4d = out.view(num_dst, m_prod, num_heads, k_dim)
    w_2d = weight.contiguous()
    ptr_list = row_ptr.detach().cpu().tolist()
    device = x.device

    for r0, r1, max_deg in _iter_row_blocks(ptr_list, chunk_edges):
        if r1 - r0 == 1:
            e0 = ptr_list[r0]
            e1 = ptr_list[r1]
            acc = torch.zeros((m_prod, num_heads, k_dim), dtype=x.dtype, device=device)
            for s in range(e0, e1, chunk_edges):
                t = min(s + chunk_edges, e1)
                w_c = w_2d[s:t].unsqueeze(1).unsqueeze(-1)
                x_c = x_4d.index_select(0, edge_src[s:t])
                acc = acc + (w_c * x_c).sum(dim=0)
            out_4d[r0] = acc
            continue

        starts = row_ptr[r0:r1].unsqueeze(1)
        ends = row_ptr[r0 + 1 : r1 + 1].unsqueeze(1)
        offsets = torch.arange(max_deg, dtype=torch.int64, device=device).unsqueeze(0)
        slots = starts + offsets
        valid = slots < ends
        safe_slots = slots.clamp_max(num_edges - 1)
        flat_slots = safe_slots.reshape(-1)
        src_idx = edge_src.index_select(0, flat_slots)
        w_blk = w_2d.index_select(0, flat_slots).view(r1 - r0, max_deg, 1, num_heads, 1)
        x_blk = x_4d.index_select(0, src_idx).view(r1 - r0, max_deg, m_prod, num_heads, k_dim)
        valid_mask = valid.view(r1 - r0, max_deg, 1, 1, 1)
        prod = w_blk * x_blk
        out_4d[r0:r1] = torch.where(valid_mask, prod, torch.zeros_like(prod)).sum(dim=1)

    return out


def spmm_transpose_forward_impl(
    weight: Tensor,
    x: Tensor,
    col_dst: Tensor,
    col_edge: Tensor,
    col_ptr: Tensor,
    *,
    chunk_edges: int = _DEFAULT_CHUNK_EDGES,
) -> Tensor:
    """Deterministic zero-atomic pure-PyTorch transpose CSR SpMM."""
    num_src = col_ptr.shape[0] - 1
    num_edges = weight.shape[0]
    num_heads = weight.shape[1]
    m_dims = x.shape[1:-1]
    m_prod = math.prod(m_dims) if m_dims else 1
    c_total = x.shape[-1]
    k_dim = c_total // num_heads

    out = torch.zeros((num_src, *m_dims, c_total), dtype=x.dtype, device=x.device)
    if num_src == 0 or num_edges == 0 or m_prod == 0 or c_total == 0:
        return out

    x_4d = x.contiguous().view(x.shape[0], m_prod, num_heads, k_dim)
    out_4d = out.view(num_src, m_prod, num_heads, k_dim)
    w_2d = weight.contiguous()
    ptr_list = col_ptr.detach().cpu().tolist()
    device = x.device

    for c0, c1, max_deg in _iter_row_blocks(ptr_list, chunk_edges):
        if c1 - c0 == 1:
            t0 = ptr_list[c0]
            t1 = ptr_list[c1]
            acc = torch.zeros((m_prod, num_heads, k_dim), dtype=x.dtype, device=device)
            for s in range(t0, t1, chunk_edges):
                t = min(s + chunk_edges, t1)
                w_c = w_2d.index_select(0, col_edge[s:t]).unsqueeze(1).unsqueeze(-1)
                x_c = x_4d.index_select(0, col_dst[s:t])
                acc = acc + (w_c * x_c).sum(dim=0)
            out_4d[c0] = acc
            continue

        starts = col_ptr[c0:c1].unsqueeze(1)
        ends = col_ptr[c0 + 1 : c1 + 1].unsqueeze(1)
        offsets = torch.arange(max_deg, dtype=torch.int64, device=device).unsqueeze(0)
        slots = starts + offsets
        valid = slots < ends
        safe_slots = slots.clamp_max(num_edges - 1)
        flat_slots = safe_slots.reshape(-1)
        dst_idx = col_dst.index_select(0, flat_slots)
        edge_idx = col_edge.index_select(0, flat_slots)
        w_blk = w_2d.index_select(0, edge_idx).view(c1 - c0, max_deg, 1, num_heads, 1)
        x_blk = x_4d.index_select(0, dst_idx).view(c1 - c0, max_deg, m_prod, num_heads, k_dim)
        valid_mask = valid.view(c1 - c0, max_deg, 1, 1, 1)
        prod = w_blk * x_blk
        out_4d[c0:c1] = torch.where(valid_mask, prod, torch.zeros_like(prod)).sum(dim=1)

    return out


def sddmm_forward_impl(
    a: Tensor,
    b: Tensor,
    edge_dst: Tensor,
    edge_src: Tensor,
    num_heads: int,
    *,
    chunk_edges: int = _DEFAULT_CHUNK_EDGES,
) -> Tensor:
    """Deterministic chunked pure-PyTorch SDDMM."""
    num_edges = edge_dst.shape[0]
    m_dims = a.shape[1:-1]
    m_prod = math.prod(m_dims) if m_dims else 1
    c_total = a.shape[-1]
    k_dim = c_total // num_heads

    out = torch.zeros((num_edges, num_heads), dtype=a.dtype, device=a.device)
    if num_edges == 0 or m_prod == 0 or c_total == 0:
        return out

    a_4d = a.contiguous().view(a.shape[0], m_prod, num_heads, k_dim)
    b_4d = b.contiguous().view(b.shape[0], m_prod, num_heads, k_dim)

    for s in range(0, num_edges, chunk_edges):
        t = min(s + chunk_edges, num_edges)
        a_c = a_4d.index_select(0, edge_dst[s:t])
        b_c = b_4d.index_select(0, edge_src[s:t])
        out[s:t] = (a_c * b_c).sum(dim=(1, 3))

    return out
