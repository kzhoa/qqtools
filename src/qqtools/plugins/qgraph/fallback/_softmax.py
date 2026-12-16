from __future__ import annotations

import torch
from torch import Tensor

from .bilinear import _DEFAULT_CHUNK_EDGES, _iter_row_blocks


def _expand_edge_weight(edge_weight: Tensor, num_edges: int, num_heads: int) -> Tensor:
    if edge_weight.ndim == 1:
        return edge_weight.unsqueeze(1).expand(num_edges, num_heads)
    if edge_weight.shape[1] == 1:
        return edge_weight.expand(num_edges, num_heads)
    return edge_weight


def _expand_sink_logit(sink_logit: Tensor, num_dst: int, num_heads: int) -> Tensor:
    if sink_logit.ndim == 0:
        return sink_logit.view(1, 1).expand(num_dst, num_heads)
    if sink_logit.ndim == 1:
        return sink_logit.unsqueeze(0).expand(num_dst, num_heads)
    return sink_logit


def softmax_std_forward_impl(
    logits: Tensor,
    row_ptr: Tensor,
    *,
    chunk_edges: int = _DEFAULT_CHUNK_EDGES,
) -> Tensor:
    """Deterministic zero-atomic pure-PyTorch standard CSR softmax."""
    num_edges, num_heads = logits.shape
    num_dst = row_ptr.shape[0] - 1
    out = torch.zeros((num_edges, num_heads), dtype=logits.dtype, device=logits.device)
    if num_edges == 0 or num_dst == 0 or num_heads == 0:
        return out

    z_c = logits.contiguous()
    ptr_list = row_ptr.detach().cpu().tolist()
    device = logits.device
    neg_inf = float("-inf")

    for r0, r1, max_deg in _iter_row_blocks(ptr_list, chunk_edges):
        if r1 - r0 == 1:
            e0 = ptr_list[r0]
            e1 = ptr_list[r1]
            row_z = z_c[e0:e1]
            active = row_z > neg_inf
            valid_col = active.any(dim=0)
            row_max = torch.where(
                valid_col,
                row_z.max(dim=0).values,
                torch.zeros((num_heads,), dtype=logits.dtype, device=device),
            )
            shifted = torch.where(active, row_z - row_max.unsqueeze(0), torch.zeros_like(row_z))
            exp_z = torch.where(active, torch.exp(shifted), torch.zeros_like(row_z))
            denom = exp_z.sum(dim=0, keepdim=True)
            out[e0:e1] = torch.where(
                active & valid_col.unsqueeze(0),
                exp_z / denom.clamp_min(torch.finfo(logits.dtype).tiny),
                torch.zeros_like(row_z),
            )
            continue

        starts = row_ptr[r0:r1].unsqueeze(1)
        ends = row_ptr[r0 + 1 : r1 + 1].unsqueeze(1)
        offsets = torch.arange(max_deg, dtype=torch.int64, device=device).unsqueeze(0)
        slots = starts + offsets
        in_row = slots < ends
        safe_slots = slots.clamp_max(num_edges - 1)
        flat_slots = safe_slots.reshape(-1)

        z_blk = z_c.index_select(0, flat_slots).view(r1 - r0, max_deg, num_heads)
        active = in_row.unsqueeze(-1) & (z_blk > neg_inf)
        z_masked = torch.where(active, z_blk, torch.full_like(z_blk, neg_inf))
        valid_row = active.any(dim=1)  # [B, H]
        row_max = torch.where(
            valid_row,
            z_masked.max(dim=1).values,
            torch.zeros((r1 - r0, num_heads), dtype=logits.dtype, device=device),
        )
        shifted = torch.where(active, z_blk - row_max.unsqueeze(1), torch.zeros_like(z_blk))
        exp_z = torch.where(active, torch.exp(shifted), torch.zeros_like(z_blk))
        denom = exp_z.sum(dim=1, keepdim=True)
        p_blk = torch.where(
            active & valid_row.unsqueeze(1),
            exp_z / denom.clamp_min(torch.finfo(logits.dtype).tiny),
            torch.zeros_like(z_blk),
        )
        valid_flat = in_row.reshape(-1)
        out[flat_slots[valid_flat]] = p_blk.reshape(-1, num_heads)[valid_flat]

    return out


def softmax_std_backward_impl(
    p: Tensor,
    grad_out: Tensor,
    row_ptr: Tensor,
    *,
    chunk_edges: int = _DEFAULT_CHUNK_EDGES,
) -> Tensor:
    """Deterministic zero-atomic pure-PyTorch standard CSR softmax backward."""
    num_edges, num_heads = p.shape
    num_dst = row_ptr.shape[0] - 1
    out = torch.zeros((num_edges, num_heads), dtype=p.dtype, device=p.device)
    if num_edges == 0 or num_dst == 0 or num_heads == 0:
        return out

    p_c = p.contiguous()
    g_c = grad_out.contiguous()
    ptr_list = row_ptr.detach().cpu().tolist()
    device = p.device

    for r0, r1, max_deg in _iter_row_blocks(ptr_list, chunk_edges):
        if r1 - r0 == 1:
            e0 = ptr_list[r0]
            e1 = ptr_list[r1]
            p_r = p_c[e0:e1]
            g_r = g_c[e0:e1]
            s = (p_r * g_r).sum(dim=0, keepdim=True)
            out[e0:e1] = p_r * (g_r - s)
            continue

        starts = row_ptr[r0:r1].unsqueeze(1)
        ends = row_ptr[r0 + 1 : r1 + 1].unsqueeze(1)
        offsets = torch.arange(max_deg, dtype=torch.int64, device=device).unsqueeze(0)
        slots = starts + offsets
        in_row = slots < ends
        safe_slots = slots.clamp_max(num_edges - 1)
        flat_slots = safe_slots.reshape(-1)

        p_blk = p_c.index_select(0, flat_slots).view(r1 - r0, max_deg, num_heads)
        g_blk = g_c.index_select(0, flat_slots).view(r1 - r0, max_deg, num_heads)
        valid_mask = in_row.unsqueeze(-1)
        prod = p_blk * g_blk
        s = torch.where(valid_mask, prod, torch.zeros_like(prod)).sum(dim=1, keepdim=True)
        h_blk = p_blk * (g_blk - s)
        valid_flat = in_row.reshape(-1)
        out[flat_slots[valid_flat]] = h_blk.reshape(-1, num_heads)[valid_flat]

    return out


def softmax_weighted_forward_impl(
    logits: Tensor,
    edge_weight: Tensor | None,
    sink_logit: Tensor | None,
    row_ptr: Tensor,
    *,
    chunk_edges: int = _DEFAULT_CHUNK_EDGES,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Deterministic zero-atomic pure-PyTorch two-stage centered weighted/sink CSR softmax.

    Returns:
        ``(p, tilde_lse, row_shift, valid_row)`` where ``row_shift`` is the stage-1
        raw-logit reference ``a_{i,h}`` and ``tilde_lse`` is ``L_{i,h}``.
    """
    num_edges, num_heads = logits.shape
    num_dst = row_ptr.shape[0] - 1
    dtype = logits.dtype
    device = logits.device
    neg_inf = float("-inf")

    p = torch.zeros((num_edges, num_heads), dtype=dtype, device=device)
    tilde_lse = torch.zeros((num_dst, num_heads), dtype=dtype, device=device)
    row_shift = torch.zeros((num_dst, num_heads), dtype=dtype, device=device)
    valid_row = torch.zeros((num_dst, num_heads), dtype=torch.bool, device=device)

    if num_dst == 0 or num_heads == 0:
        return p, tilde_lse, row_shift, valid_row

    b_full = _expand_sink_logit(sink_logit, num_dst, num_heads).contiguous() if sink_logit is not None else None
    if num_edges == 0:
        if b_full is not None:
            s_act = b_full > neg_inf
            valid_row.copy_(s_act)
            row_shift.copy_(torch.where(s_act, b_full, torch.zeros_like(b_full)))
            # When only sink is active: a_i = b_i, v_b = 0, L_i = log(exp(0)) = 0
        return p, tilde_lse, row_shift, valid_row

    z_c = logits.contiguous()
    c_full = _expand_edge_weight(edge_weight, num_edges, num_heads).contiguous() if edge_weight is not None else None

    # First initialize empty rows that have an active sink
    if b_full is not None:
        s_act_all = b_full > neg_inf
        valid_row.copy_(s_act_all)
        row_shift.copy_(torch.where(s_act_all, b_full, torch.zeros_like(b_full)))

    ptr_list = row_ptr.detach().cpu().tolist()

    for r0, r1, max_deg in _iter_row_blocks(ptr_list, chunk_edges):
        b_blk = b_full[r0:r1] if b_full is not None else None  # [B, H] or None
        s_act = (
            (b_blk > neg_inf)
            if b_blk is not None
            else torch.zeros((r1 - r0, num_heads), dtype=torch.bool, device=device)
        )

        if r1 - r0 == 1:
            e0 = ptr_list[r0]
            e1 = ptr_list[r1]
            z_r = z_c[e0:e1]  # [deg, H]
            c_r = c_full[e0:e1] if c_full is not None else None
            a_mask = (z_r > neg_inf) if c_r is None else ((c_r > 0) & (z_r > neg_inf))
            row_valid = s_act[0] | a_mask.any(dim=0)
            valid_row[r0] = row_valid

            z_for_max = torch.where(a_mask, z_r, torch.full_like(z_r, neg_inf))
            edge_z_max = z_for_max.max(dim=0).values
            if b_blk is not None:
                b_for_max = torch.where(s_act[0], b_blk[0], torch.full_like(b_blk[0], neg_inf))
                a_i = torch.maximum(edge_z_max, b_for_max)
            else:
                a_i = edge_z_max
            a_i = torch.where(row_valid, a_i, torch.zeros_like(a_i))
            row_shift[r0] = a_i

            # Stage 2: centered effective log-masses v_e = (z_e - a_i) + log(c_e)
            if c_r is not None:
                safe_c = torch.where(a_mask, c_r, torch.ones_like(c_r))
                v_e = torch.where(
                    a_mask,
                    (z_r - a_i.unsqueeze(0)) + torch.log(safe_c),
                    torch.full_like(z_r, neg_inf),
                )
            else:
                v_e = torch.where(
                    a_mask,
                    z_r - a_i.unsqueeze(0),
                    torch.full_like(z_r, neg_inf),
                )
            v_e_max = v_e.max(dim=0).values
            if b_blk is not None:
                v_b = torch.where(s_act[0], b_blk[0] - a_i, torch.full_like(a_i, neg_inf))
                v_max = torch.maximum(v_e_max, v_b)
            else:
                v_b = None
                v_max = v_e_max
            v_max_safe = torch.where(row_valid, v_max, torch.zeros_like(v_max))

            exp_e = torch.where(a_mask, torch.exp(v_e - v_max_safe.unsqueeze(0)), torch.zeros_like(v_e))
            sum_exp = exp_e.sum(dim=0)
            if v_b is not None:
                sum_exp = sum_exp + torch.where(s_act[0], torch.exp(v_b - v_max_safe), torch.zeros_like(sum_exp))
            l_i = torch.where(
                row_valid,
                v_max_safe + torch.log(sum_exp.clamp_min(torch.finfo(dtype).tiny)),
                torch.zeros_like(v_max_safe),
            )
            tilde_lse[r0] = l_i
            p[e0:e1] = torch.where(a_mask, torch.exp(v_e - l_i.unsqueeze(0)), torch.zeros_like(v_e))
            continue

        starts = row_ptr[r0:r1].unsqueeze(1)
        ends = row_ptr[r0 + 1 : r1 + 1].unsqueeze(1)
        offsets = torch.arange(max_deg, dtype=torch.int64, device=device).unsqueeze(0)
        slots = starts + offsets
        in_row = slots < ends
        safe_slots = slots.clamp_max(num_edges - 1)
        flat_slots = safe_slots.reshape(-1)

        z_blk = z_c.index_select(0, flat_slots).view(r1 - r0, max_deg, num_heads)
        c_blk = c_full.index_select(0, flat_slots).view(r1 - r0, max_deg, num_heads) if c_full is not None else None
        a_mask = (
            in_row.unsqueeze(-1) & (z_blk > neg_inf)
            if c_blk is None
            else in_row.unsqueeze(-1) & (c_blk > 0) & (z_blk > neg_inf)
        )
        row_valid = s_act | a_mask.any(dim=1)  # [B, H]
        valid_row[r0:r1] = row_valid

        z_for_max = torch.where(a_mask, z_blk, torch.full_like(z_blk, neg_inf))
        edge_z_max = z_for_max.max(dim=1).values
        if b_blk is not None:
            b_for_max = torch.where(s_act, b_blk, torch.full_like(b_blk, neg_inf))
            a_i = torch.maximum(edge_z_max, b_for_max)
        else:
            a_i = edge_z_max
        a_i = torch.where(row_valid, a_i, torch.zeros_like(a_i))
        row_shift[r0:r1] = a_i

        if c_blk is not None:
            safe_c = torch.where(a_mask, c_blk, torch.ones_like(c_blk))
            v_e = torch.where(
                a_mask,
                (z_blk - a_i.unsqueeze(1)) + torch.log(safe_c),
                torch.full_like(z_blk, neg_inf),
            )
        else:
            v_e = torch.where(
                a_mask,
                z_blk - a_i.unsqueeze(1),
                torch.full_like(z_blk, neg_inf),
            )
        v_e_max = v_e.max(dim=1).values
        if b_blk is not None:
            v_b = torch.where(s_act, b_blk - a_i, torch.full_like(a_i, neg_inf))
            v_max = torch.maximum(v_e_max, v_b)
        else:
            v_b = None
            v_max = v_e_max
        v_max_safe = torch.where(row_valid, v_max, torch.zeros_like(v_max))

        exp_e = torch.where(a_mask, torch.exp(v_e - v_max_safe.unsqueeze(1)), torch.zeros_like(v_e))
        sum_exp = exp_e.sum(dim=1)
        if v_b is not None:
            sum_exp = sum_exp + torch.where(s_act, torch.exp(v_b - v_max_safe), torch.zeros_like(sum_exp))
        l_i = torch.where(
            row_valid,
            v_max_safe + torch.log(sum_exp.clamp_min(torch.finfo(dtype).tiny)),
            torch.zeros_like(v_max_safe),
        )
        tilde_lse[r0:r1] = l_i
        p_blk = torch.where(a_mask, torch.exp(v_e - l_i.unsqueeze(1)), torch.zeros_like(v_e))
        valid_flat = in_row.reshape(-1)
        p[flat_slots[valid_flat]] = p_blk.reshape(-1, num_heads)[valid_flat]

    return p, tilde_lse, row_shift, valid_row
