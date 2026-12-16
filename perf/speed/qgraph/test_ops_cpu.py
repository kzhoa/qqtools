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
    alpha = qgraph.softmax(scores, g, edge_weight=c, sink_logit=b)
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
    p = qgraph.softmax(s, g, edge_weight=c, sink_logit=b)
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
    p_shift = qgraph.softmax(
        torch.tensor([[1e8], [1e8]], dtype=torch.float32),
        g,
        edge_weight=torch.tensor([[0.25], [0.75]], dtype=torch.float32),
    )
    assert torch.allclose(p_shift, torch.tensor([[0.25], [0.75]]), atol=1e-6)

    # Extreme weight ratio
    p_ratio = qgraph.softmax(
        torch.tensor([[0.0], [110.0]], dtype=torch.float32),
        g,
        edge_weight=torch.tensor([[1e30], [1e-30]], dtype=torch.float32),
    )
    assert torch.allclose(p_ratio, torch.tensor([[1.0], [5.918264e-13]]), atol=1e-14, rtol=1e-4)

    # Disabled -inf sink higher-order derivative must not be NaN
    z_neg = torch.tensor([[-1001.0], [-1000.0]], requires_grad=True)
    b_inf = torch.tensor(float("-inf"), requires_grad=True)
    p_neg = qgraph.softmax(z_neg, g, sink_logit=b_inf)
    (dp_db,) = torch.autograd.grad(p_neg[0, 0], b_inf, create_graph=True)
    (d2p,) = torch.autograd.grad(dp_db, z_neg)
    assert torch.equal(d2p, torch.zeros_like(z_neg))

    # Analytic 1st & 2nd derivative at c == 0: p(c) = c / (1 + c)
    g1 = qgraph.Topology.from_edges(torch.tensor([0]), torch.tensor([0]), num_src=1, num_dst=1)
    z0 = torch.zeros((1, 1), dtype=torch.float64, requires_grad=True)
    c0 = torch.zeros((1, 1), dtype=torch.float64, requires_grad=True)
    p0 = qgraph.softmax(z0, g1, edge_weight=c0, sink_logit=0.0)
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
        alpha = qgraph.softmax(qgraph.sddmm(feat, feat, g_ck, num_heads=2), g_ck, edge_weight=env)
        return qgraph.spmm(alpha, feat, g_ck).pow(2).sum()

    e = checkpoint(block, pos, w_lin, use_reentrant=False)
    (f,) = torch.autograd.grad(e, pos, create_graph=True)
    (e + f.pow(2).sum()).backward()
    assert w_lin.grad is not None and torch.isfinite(w_lin.grad).all()
