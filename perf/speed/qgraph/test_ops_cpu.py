"""Fast CPU-only contract tests for ``qqtools.plugins.qgraph``.

Heavy Triton/CUDA kernel verification, ``torch.library.opcheck``,
``torch.compile`` qualification, and 2-GPU DDP checks live under
``perf/speed/qgraph/`` to keep routine unit test runs fast.
"""

from __future__ import annotations

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from qqtools.plugins import qgraph
from qqtools.plugins.qgraph import fallback as qgraph_fallback


def _make_topo(num_src: int, num_dst: int, num_edges: int, *, seed: int = 0, build_transpose: bool = True):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if num_edges == 0:
        src = torch.empty((0,), dtype=torch.int64)
        dst = torch.empty((0,), dtype=torch.int64)
    else:
        src = torch.randint(0, num_src, (num_edges,), generator=gen, dtype=torch.int64)
        dst = torch.randint(0, num_dst, (num_edges,), generator=gen, dtype=torch.int64)
    return qgraph.Topology.from_edges(src, dst, num_src=num_src, num_dst=num_dst, build_transpose=build_transpose)


def test_cpu_core_ops_forward_backward_double_backward():
    torch.manual_seed(0)
    g = _make_topo(5, 4, 10, seed=0)
    w = torch.randn(10, 2, dtype=torch.float64, requires_grad=True)
    x = torch.randn(5, 3, 4, dtype=torch.float64, requires_grad=True)
    a = torch.randn(4, 3, 4, dtype=torch.float64, requires_grad=True)
    c = (torch.rand(10, 1, dtype=torch.float64) + 0.1).requires_grad_(True)
    b = torch.randn(2, dtype=torch.float64, requires_grad=True)
    basis = torch.randn(10, 4, dtype=torch.float64, requires_grad=True)
    x_node = torch.randn(5, 4, 3, dtype=torch.float64, requires_grad=True)

    scores = qgraph.sddmm(a, x, g, num_heads=2)
    alpha = qgraph.segment_softmax(scores, g, edge_weight=c, sink_logit=b)
    y = qgraph.spmm(alpha * w, x, g)
    seg = qgraph.segment_sum(alpha, g)
    ed = qgraph.edge_node_dot(basis, x_node, g, groups=(1, 3), side="src")

    loss = y.pow(2).sum() + seg.pow(2).sum() + ed.pow(2).sum()
    g1 = torch.autograd.grad(loss, (w, x, a, c, b, basis, x_node), create_graph=True)
    g2 = torch.autograd.grad(sum(t.pow(2).sum() for t in g1), (w, x, a, c, b, basis, x_node))
    for t in (*g1, *g2):
        assert torch.isfinite(t).all()


@pytest.mark.parametrize("num_src,num_dst,num_edges", [(0, 0, 0), (5, 4, 0), (5, 4, 1)])
def test_cpu_empty_graph_autograd_connectivity(num_src, num_dst, num_edges):
    g = _make_topo(num_src, num_dst, num_edges, seed=1)
    w = torch.randn(num_edges, 2, requires_grad=True)
    x = torch.randn(num_src, 2, 4, requires_grad=True)
    a = torch.randn(num_dst, 2, 4, requires_grad=True)
    c = torch.rand(num_edges, 1, requires_grad=True)
    b = torch.randn(2, requires_grad=True)
    basis = torch.randn(num_edges, 4, requires_grad=True)
    xn = torch.randn(num_src, 4, 3, requires_grad=True)

    y = qgraph.spmm(w, x, g)
    s = qgraph.sddmm(a, x, g, num_heads=2)
    p = qgraph.segment_softmax(s, g, edge_weight=c, sink_logit=b)
    seg = qgraph.segment_sum(p, g)
    ed = qgraph.edge_node_dot(basis, xn, g, groups=(1, 3), side="src")
    (y.sum() + seg.sum() + ed.sum()).backward()

    for t in (w, x, a, c, b, basis, xn):
        assert t.grad is not None and t.grad.shape == t.shape
        if num_edges == 0:
            assert torch.equal(t.grad, torch.zeros_like(t))


def test_cpu_softmax_numerical_stability_and_edge_cases():
    g = qgraph.Topology.from_edges(torch.tensor([0, 1]), torch.tensor([0, 0]), num_src=2, num_dst=1)

    # Large uniform shift + unequal weights
    p_shift = qgraph.segment_softmax(
        torch.tensor([[1e8], [1e8]], dtype=torch.float32),
        g,
        edge_weight=torch.tensor([[0.25], [0.75]], dtype=torch.float32),
    )
    assert torch.allclose(p_shift, torch.tensor([[0.25], [0.75]]), atol=1e-6)

    # Extreme weight ratio
    p_ratio = qgraph.segment_softmax(
        torch.tensor([[0.0], [110.0]], dtype=torch.float32),
        g,
        edge_weight=torch.tensor([[1e30], [1e-30]], dtype=torch.float32),
    )
    assert torch.allclose(p_ratio, torch.tensor([[1.0], [5.918264e-13]]), atol=1e-14, rtol=1e-4)

    # Disabled -inf sink higher-order derivative must not be NaN
    z_neg = torch.tensor([[-1001.0], [-1000.0]], requires_grad=True)
    b_inf = torch.tensor(float("-inf"), requires_grad=True)
    p_neg = qgraph.segment_softmax(z_neg, g, sink_logit=b_inf)
    (dp_db,) = torch.autograd.grad(p_neg[0, 0], b_inf, create_graph=True)
    (d2p,) = torch.autograd.grad(dp_db, z_neg)
    assert torch.equal(d2p, torch.zeros_like(z_neg))

    # Analytic 1st & 2nd derivative at c == 0: p(c) = c / (1 + c)
    g1 = qgraph.Topology.from_edges(torch.tensor([0]), torch.tensor([0]), num_src=1, num_dst=1)
    z0 = torch.zeros((1, 1), dtype=torch.float64, requires_grad=True)
    c0 = torch.zeros((1, 1), dtype=torch.float64, requires_grad=True)
    p0 = qgraph.segment_softmax(z0, g1, edge_weight=c0, sink_logit=0.0)
    (dp_dc,) = torch.autograd.grad(p0.sum(), c0, create_graph=True)
    (d2p_dc2,) = torch.autograd.grad(dp_dc.sum(), c0)
    assert torch.allclose(dp_dc, torch.ones_like(dp_dc))
    assert torch.allclose(d2p_dc2, torch.full_like(d2p_dc2, -2.0))


def test_cpu_build_transpose_false_isolated_row_and_checkpoint():
    # Isolated row stays 0.0 when another row overflows to inf
    g_iso = qgraph.Topology.from_edges(torch.tensor([0, 1]), torch.tensor([0, 2]), num_src=2, num_dst=3)
    out = qgraph_fallback.spmm(torch.tensor([[1.0], [1e30]]), torch.tensor([[1.0], [1e30]]), g_iso)
    assert out[0, 0].item() == 1.0 and out[1, 0].item() == 0.0 and torch.isinf(out[2, 0])

    # build_transpose=False contract
    g_nt = _make_topo(5, 4, 8, seed=2, build_transpose=False)
    w = torch.randn(8, 2, requires_grad=True)
    x = torch.randn(5, 2, 4, requires_grad=True)
    with torch.no_grad():
        assert qgraph.spmm(w, x, g_nt).shape == (4, 2, 4)
    with pytest.raises(ValueError, match="build_transpose=True"):
        qgraph.spmm(w, x, g_nt)

    # Non-reentrant checkpointing with 2nd-order backward
    g_ck = _make_topo(6, 6, 16, seed=3)
    pos = torch.randn(6, 3, requires_grad=True)
    w_lin = torch.randn(3, 4, requires_grad=True)

    def block(p, wl):
        feat = (p @ wl).unsqueeze(1).expand(-1, 2, -1).contiguous()
        ev = p[g_ck.edge_dst] - p[g_ck.edge_src]
        env = torch.exp(-(ev.pow(2).sum(-1) + 1e-4).sqrt())
        alpha = qgraph.segment_softmax(qgraph.sddmm(feat, feat, g_ck, num_heads=2), g_ck, edge_weight=env)
        return qgraph.spmm(alpha, feat, g_ck).pow(2).sum()

    e = checkpoint(block, pos, w_lin, use_reentrant=False)
    (f,) = torch.autograd.grad(e, pos, create_graph=True)
    (e + f.pow(2).sum()).backward()
    assert w_lin.grad is not None and torch.isfinite(w_lin.grad).all()


def test_cpu_bare_dst_row_ptr_and_row_layout_for_softmax_and_segment_sum():
    torch.manual_seed(17)
    # Unsorted dst with isolated node 1 and trailing isolated node 4
    dst = torch.tensor([3, 0, 2, 0, 3, 2, 3], dtype=torch.int64)
    src = torch.arange(dst.numel(), dtype=torch.int64) % 4
    num_dst = 5
    g = qgraph.Topology.from_coo(src, dst, num_src=4, num_dst=num_dst)
    rows = qgraph.RowLayout.from_index(dst, num_rows=num_dst)

    logits = torch.randn(7, 3, dtype=torch.float64, requires_grad=True)
    env = (torch.rand(7, 1, dtype=torch.float64) + 0.1).requires_grad_(True)
    sink = torch.randn(3, dtype=torch.float64, requires_grad=True)
    feat = torch.randn(7, 4, dtype=torch.float64, requires_grad=True)

    # Canonical reference via Topology
    ref_sm_std = g.restore_edges(qgraph.segment_softmax(g.reorder_edges(logits), g))
    ref_sm_w = g.restore_edges(
        qgraph.segment_softmax(g.reorder_edges(logits), g, edge_weight=g.reorder_edges(env), sink_logit=sink)
    )
    ref_seg = qgraph.segment_sum(g.reorder_edges(feat), g)

    # 1. Bare dst= (unsorted, raw order in/out)
    got_sm_std = qgraph.segment_softmax(logits, dst=dst, num_dst=num_dst)
    got_sm_w = qgraph.segment_softmax(logits, dst=dst, num_dst=num_dst, edge_weight=env, sink_logit=sink)
    got_seg = qgraph.segment_sum(feat, dst=dst, num_dst=num_dst)
    assert torch.allclose(got_sm_std, ref_sm_std, atol=1e-12, rtol=1e-12)
    assert torch.allclose(got_sm_w, ref_sm_w, atol=1e-12, rtol=1e-12)
    assert torch.allclose(got_seg, ref_seg, atol=1e-12, rtol=1e-12)

    # Inferred num_dst when omitted
    got_seg_inferred = qgraph.segment_sum(feat, dst=dst)
    assert got_seg_inferred.shape == (4, 4)
    assert torch.allclose(got_seg_inferred, ref_seg[:4], atol=1e-12, rtol=1e-12)

    # 2. Bare row_ptr= (CSR order in/out)
    got_sm_csr = qgraph.segment_softmax(
        g.reorder_edges(logits), row_ptr=g.row_ptr, edge_weight=g.reorder_edges(env), sink_logit=sink
    )
    got_seg_csr = qgraph.segment_sum(g.reorder_edges(feat), row_ptr=g.row_ptr)
    assert torch.allclose(g.restore_edges(got_sm_csr), ref_sm_w, atol=1e-12, rtol=1e-12)
    assert torch.allclose(got_seg_csr, ref_seg, atol=1e-12, rtol=1e-12)

    # 3. RowLayout (canonical order)
    got_sm_rows = qgraph.segment_softmax(
        rows.reorder_edges(logits), rows, edge_weight=rows.reorder_edges(env), sink_logit=sink
    )
    got_seg_rows = qgraph.segment_sum(rows.reorder_edges(feat), rows)
    assert torch.allclose(rows.restore_edges(got_sm_rows), ref_sm_w, atol=1e-12, rtol=1e-12)
    assert torch.allclose(got_seg_rows, ref_seg, atol=1e-12, rtol=1e-12)

    # 1st + 2nd order gradients through bare dst= and row_ptr=
    loss = got_sm_w.pow(2).sum() + got_seg.pow(2).sum() + got_sm_csr.pow(2).sum() + got_seg_csr.pow(2).sum()
    g1 = torch.autograd.grad(loss, (logits, env, sink, feat), create_graph=True)
    g2 = torch.autograd.grad(sum(t.pow(2).sum() for t in g1), (logits, env, sink, feat))
    for t in (*g1, *g2):
        assert torch.isfinite(t).all()

    # Empty graph bare calls preserve autograd
    e_logits = torch.empty((0, 3), dtype=torch.float64, requires_grad=True)
    e_dst = torch.empty((0,), dtype=torch.int64)
    e_ptr = torch.zeros((4,), dtype=torch.int64)
    assert qgraph.segment_softmax(e_logits, dst=e_dst, num_dst=3).shape == (0, 3)
    assert qgraph.segment_softmax(e_logits, row_ptr=e_ptr).shape == (0, 3)
    assert qgraph.segment_sum(e_logits, dst=e_dst, num_dst=3).shape == (3, 3)
    assert qgraph.segment_sum(e_logits, row_ptr=e_ptr).shape == (3, 3)

    # Mutual exclusivity and num_dst contract checks
    with pytest.raises(ValueError, match="exactly one"):
        qgraph.segment_softmax(logits)
    with pytest.raises(ValueError, match="exactly one"):
        qgraph.segment_softmax(logits, g, dst=dst)
    with pytest.raises(ValueError, match="num_dst is only valid when dst is provided"):
        qgraph.segment_sum(feat, row_ptr=g.row_ptr, num_dst=num_dst)
    with pytest.raises(ValueError, match="num_dst is only valid when dst is provided"):
        qgraph.segment_softmax(logits, g, num_dst=num_dst)
