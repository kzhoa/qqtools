from __future__ import annotations

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from qqtools.plugins import qgraph
from qqtools.plugins.qgraph import _ops
from qqtools.plugins.qgraph import fallback as qgraph_fallback

_HAS_CUDA_TRITON = torch.cuda.is_available() and _ops.has_triton()


def _make_random_topo(
    num_src: int,
    num_dst: int,
    num_edges: int,
    *,
    device: str | torch.device = "cpu",
    seed: int = 0,
    build_transpose: bool = True,
) -> qgraph.Topology:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if num_edges == 0:
        src = torch.empty((0,), dtype=torch.int64, device=device)
        dst = torch.empty((0,), dtype=torch.int64, device=device)
    else:
        src = torch.randint(0, num_src, (num_edges,), generator=gen, dtype=torch.int64).to(device)
        dst = torch.randint(0, num_dst, (num_edges,), generator=gen, dtype=torch.int64).to(device)
    return qgraph.Topology.from_edges(src, dst, num_src=num_src, num_dst=num_dst, build_transpose=build_transpose)


def _ref_edge_node_dot(
    edge_basis: torch.Tensor,
    node_feat: torch.Tensor,
    topo: qgraph.Topology,
    groups: tuple[int, ...],
    side: str,
) -> torch.Tensor:
    idx = topo.edge_src if side == "src" else topo.edge_dst
    if topo.num_edges == 0:
        return node_feat.new_zeros((0, len(groups), node_feat.shape[2]))
    gathered = node_feat[idx]  # [E, M, C]
    chunks = []
    m0 = 0
    for g_len in groups:
        m1 = m0 + g_len
        chunks.append((edge_basis[:, m0:m1].unsqueeze(-1) * gathered[:, m0:m1, :]).sum(dim=1))
        m0 = m1
    return torch.stack(chunks, dim=1)


@pytest.mark.parametrize("side", ["src", "dst"])
@pytest.mark.parametrize("groups", [(1, 3, 5, 7), (2, 5, 3), (1, 1, 1, 1)])
def test_edge_node_dot_fp64_gradcheck_and_gradgradcheck(side, groups):
    torch.manual_seed(17)
    g = _make_random_topo(5, 4, 9, seed=17)
    m_dim = sum(groups)
    n_side = g.num_src if side == "src" else g.num_dst

    b = torch.randn(g.num_edges, m_dim, dtype=torch.float64, requires_grad=True)
    x = torch.randn(n_side, m_dim, 3, dtype=torch.float64, requires_grad=True)

    out = qgraph.edge_node_dot(b, x, g, groups=groups, side=side)
    ref = _ref_edge_node_dot(b, x, g, groups=groups, side=side)
    assert torch.allclose(out, ref, atol=1e-12, rtol=1e-12)

    assert torch.autograd.gradcheck(lambda bb, xx: qgraph.edge_node_dot(bb, xx, g, groups=groups, side=side), (b, x))
    assert torch.autograd.gradgradcheck(
        lambda bb, xx: qgraph.edge_node_dot(bb, xx, g, groups=groups, side=side), (b, x)
    )


def test_edge_node_dot_needs_input_grad_skips_unneeded_kernels(monkeypatch):
    g = _make_random_topo(5, 4, 10, seed=19)
    groups = (1, 3, 5)
    m_dim = sum(groups)
    counts = {"basis_grad": 0, "node_agg": 0}

    orig_bg = _ops.edge_basis_grad_forward_impl
    orig_na = _ops.node_aggregate_forward_impl

    monkeypatch.setattr(
        _ops,
        "edge_basis_grad_forward_impl",
        lambda *args, **kwargs: counts.__setitem__("basis_grad", counts["basis_grad"] + 1) or orig_bg(*args, **kwargs),
    )
    monkeypatch.setattr(
        _ops,
        "node_aggregate_forward_impl",
        lambda *args, **kwargs: counts.__setitem__("node_agg", counts["node_agg"] + 1) or orig_na(*args, **kwargs),
    )

    # Fixed edge_basis (direct-force training) -> MUST skip EdgeBasisGrad
    b_fixed = torch.randn(10, m_dim, requires_grad=False)
    x_req = torch.randn(5, m_dim, 4, requires_grad=True)
    qgraph.edge_node_dot(b_fixed, x_req, g, groups=groups, side="src").pow(2).sum().backward()
    assert counts["basis_grad"] == 0
    assert counts["node_agg"] == 1

    # Fixed node_feat -> MUST skip NodeAggregate
    counts["basis_grad"] = 0
    counts["node_agg"] = 0
    b_req = torch.randn(10, m_dim, requires_grad=True)
    x_fixed = torch.randn(5, m_dim, 4, requires_grad=False)
    qgraph.edge_node_dot(b_req, x_fixed, g, groups=groups, side="src").pow(2).sum().backward()
    assert counts["basis_grad"] == 1
    assert counts["node_agg"] == 0


def test_edge_node_dot_build_transpose_false_and_empty_graphs():
    g_nt = _make_random_topo(5, 4, 8, seed=23, build_transpose=False)
    groups = (1, 3)
    b = torch.randn(8, 4, requires_grad=True)
    x_dst = torch.randn(4, 4, 3, requires_grad=True)
    x_src = torch.randn(5, 4, 3, requires_grad=True)

    # side="dst" works with full gradients even when build_transpose=False
    y_dst = qgraph.edge_node_dot(b, x_dst, g_nt, groups=groups, side="dst")
    y_dst.pow(2).sum().backward()
    assert b.grad is not None and x_dst.grad is not None

    # side="src" fails fast when node_feat requires grad and grad enabled
    with pytest.raises(ValueError, match="build_transpose=True"):
        qgraph.edge_node_dot(b.detach(), x_src, g_nt, groups=groups, side="src")

    # side="src" passes under torch.no_grad()
    with torch.no_grad():
        assert qgraph.edge_node_dot(b, x_src, g_nt, groups=groups, side="src").shape == (8, 2, 3)

    # Empty/degenerate autograd connectivity
    for n_src, n_dst, n_e in [(0, 0, 0), (0, 4, 0), (4, 0, 0), (4, 3, 0), (4, 3, 1)]:
        ge = _make_random_topo(n_src, n_dst, n_e, seed=29)
        be = torch.randn(n_e, 4, requires_grad=True)
        xe_s = torch.randn(n_src, 4, 3, requires_grad=True)
        xe_d = torch.randn(n_dst, 4, 3, requires_grad=True)
        ys = qgraph.edge_node_dot(be, xe_s, ge, groups=groups, side="src")
        yd = qgraph.edge_node_dot(be, xe_d, ge, groups=groups, side="dst")
        (ys.sum() + yd.sum()).backward()
        for t in (be, xe_s, xe_d):
            assert t.grad is not None
            assert t.grad.shape == t.shape
            if n_e == 0:
                assert torch.equal(t.grad, torch.zeros_like(t))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if _HAS_CUDA_TRITON else []))
def test_edge_node_dot_checkpoint_and_opcheck(device):
    torch.manual_seed(37)
    g = _make_random_topo(8, 6, 20, device=device, seed=37)
    groups = (1, 3, 5, 7)
    m_dim = sum(groups)
    b0 = torch.randn(20, m_dim, device=device)
    x_src0 = torch.randn(8, m_dim, 8, device=device)
    x_dst0 = torch.randn(6, m_dim, 8, device=device)

    def block(b, xs, xd):
        yd = qgraph.edge_node_dot(b, xd, g, groups=groups, side="dst")
        ys = qgraph.edge_node_dot(b, xs, g, groups=groups, side="src")
        pair = torch.stack([yd, ys], dim=2).flatten(1)
        return (pair.pow(2)).sum()

    def run(use_ckpt: bool):
        b = b0.clone().requires_grad_(True)
        xs = x_src0.clone().requires_grad_(True)
        xd = x_dst0.clone().requires_grad_(True)
        e = checkpoint(block, b, xs, xd, use_reentrant=False) if use_ckpt else block(b, xs, xd)
        (gb,) = torch.autograd.grad(e, b, create_graph=True)
        (e + gb.pow(2).sum()).backward()
        return e.detach(), gb.detach(), xs.grad.detach(), xd.grad.detach()

    ref = run(False)
    chk = run(True)
    for r, c_val in zip(ref, chk, strict=True):
        assert torch.allclose(c_val, r, atol=1e-4, rtol=1e-4)

    # opcheck on all 3 closed ops
    m2g, offs, ts, te, tg = _ops._get_group_tables(groups, torch.device(device))
    max_g = max(groups)
    b_op = b0.clone().requires_grad_(True)
    x_op = x_src0.clone().requires_grad_(True)
    u_op = torch.randn(20, len(groups), 8, device=device, requires_grad=True)
    for op in (_ops.DEFAULT_OPS, _ops.FALLBACK_OPS):
        torch.library.opcheck(
            op.edge_node_dot,
            (b_op, x_op, g.edge_src, g.col_ptr, g.col_edge, m2g, offs, ts, te, tg, max_g),
        )
        torch.library.opcheck(
            op.edge_basis_grad,
            (u_op, x_op, g.edge_src, g.col_ptr, g.col_edge, m2g, offs, ts, te, tg, max_g),
        )
        torch.library.opcheck(
            op.node_aggregate,
            (b_op, u_op, g.edge_src, g.col_ptr, g.col_edge, m2g, offs, ts, te, tg, max_g),
        )
    torch.library.opcheck(_ops._group_tables_op, (list(groups), torch.device(device)))


def test_edge_node_dot_inference_mode_then_training_and_cold_cache_compile():
    # Regression for P1 #3 (inference_mode cache poisoning) and P2 #5 (cold cache Dynamo recompile)
    groups = (2, 4, 1)  # fresh key
    _ops._GROUP_TABLE_CACHE.pop((groups, torch.device("cpu")), None)

    g = _make_random_topo(4, 3, 6, seed=91)
    b_inf = torch.randn(6, 7)
    x_inf = torch.randn(4, 7, 5)
    with torch.inference_mode():
        _ = qgraph.edge_node_dot(b_inf, x_inf, g, groups=groups, side="src")

    # Subsequent training + double backward must succeed (cached tables are NOT inference tensors)
    b = torch.randn(6, 7, requires_grad=True)
    x = torch.randn(4, 7, 5, requires_grad=True)
    y = qgraph.edge_node_dot(b, x, g, groups=groups, side="src")
    (gb, gx) = torch.autograd.grad(y.pow(2).sum(), (b, x), create_graph=True)
    (gb.pow(2).sum() + gx.pow(2).sum()).backward()
    assert b.grad is not None and x.grad is not None

    # Cold-cache compile must produce exactly 1 Dynamo graph across repeated calls
    cold_groups = (3, 2, 2)
    _ops._GROUP_TABLE_CACHE.pop((cold_groups, torch.device("cpu")), None)
    torch._dynamo.reset()
    compiled = torch.compile(
        lambda bb, xx, topo: qgraph.edge_node_dot(bb, xx, topo, groups=cold_groups, side="src"),
        dynamic=True,
        fullgraph=True,
        backend="eager",
    )
    before = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    for _ in range(3):
        compiled(b.detach().requires_grad_(True), x.detach().requires_grad_(True), g).sum().backward()
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] - before == 1


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires CUDA and Triton")
def test_gpu_group_table_cache_cross_stream_eviction_safety():
    # Regression for R2 P1: cross-stream cache hit + immediate eviction must not corrupt pending kernel
    groups = (2, 5)
    dev = torch.device("cuda")
    _ops._GROUP_TABLE_CACHE.pop((groups, dev), None)

    g = _make_random_topo(4, 4, 16, device=dev, seed=111)
    basis = torch.ones((16, 7), device=dev)
    x = torch.ones((4, 7, 32), device=dev)

    stream_a = torch.cuda.Stream(device=dev)
    stream_b = torch.cuda.Stream(device=dev)
    # Populate cache on stream A
    with torch.cuda.stream(stream_a):
        _ = qgraph.edge_node_dot(basis, x, g, groups=groups, side="src")

    # Queue heavy delay + edge_node_dot on stream B, then evict & overwrite freed memory on default stream
    with torch.cuda.stream(stream_b):
        dummy = torch.randn((1024, 1024), device=dev)
        _ = dummy @ dummy
        out = qgraph.edge_node_dot(basis, x, g, groups=groups, side="src")

    _ops._GROUP_TABLE_CACHE.pop((groups, dev), None)
    # Allocate buffers on default stream to stress caching allocator reuse
    junk = [torch.full((7,), 99, dtype=torch.int64, device=dev) for _ in range(32)]
    del junk
    torch.cuda.synchronize()

    expected = torch.tensor([2.0, 5.0], device=dev).view(1, 2, 1).expand(16, 2, 32)
    assert torch.allclose(out, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires CUDA and Triton")
@pytest.mark.parametrize("side", ["src", "dst"])
def test_gpu_edge_node_dot_triton_vs_fp64_determinism_and_compile(side):
    from qqtools.plugins.qgraph.cuda import triton as qgraph_triton

    torch.manual_seed(43)
    groups = (1, 3, 5, 7)
    m_dim = sum(groups)
    g = _make_random_topo(24, 18, 120, device="cuda", seed=43)
    n_side = g.num_src if side == "src" else g.num_dst

    b64 = torch.randn(120, m_dim, device="cuda", dtype=torch.float64, requires_grad=True)
    x64 = torch.randn(n_side, m_dim, 64, device="cuda", dtype=torch.float64, requires_grad=True)
    b32 = b64.detach().float().requires_grad_(True)
    x32 = x64.detach().float().requires_grad_(True)

    y_ref = _ref_edge_node_dot(b64, x64, g, groups=groups, side=side)
    y_tri = qgraph_triton.edge_node_dot(b32, x32, g, groups=groups, side=side)
    assert torch.allclose(y_tri.double(), y_ref, atol=1e-4, rtol=1e-4)

    v = torch.randn_like(y_ref)
    g1_ref = torch.autograd.grad((y_ref * v).sum(), (b64, x64), create_graph=True)
    g1_tri = torch.autograd.grad((y_tri * v.float()).sum(), (b32, x32), create_graph=True)
    for r, t in zip(g1_ref, g1_tri, strict=True):
        assert torch.allclose(t.double(), r, atol=1e-3, rtol=1e-3)

    d_dirs = [torch.randn_like(t) for t in g1_ref]
    hvp_ref = torch.autograd.grad(sum((gi * di).sum() for gi, di in zip(g1_ref, d_dirs, strict=True)), (b64, x64))
    hvp_tri = torch.autograd.grad(
        sum((gi * di.float()).sum() for gi, di in zip(g1_tri, d_dirs, strict=True)), (b32, x32)
    )
    for r, t in zip(hvp_ref, hvp_tri, strict=True):
        assert torch.allclose(t.double(), r, atol=2e-3, rtol=2e-3)

    # Bitwise determinism (Triton FP32, fallback FP32, and fallback FP64)
    for mod, dt in (
        (qgraph_triton, torch.float32),
        (qgraph_fallback, torch.float32),
        (qgraph_fallback, torch.float64),
    ):
        b0 = b32.detach().to(dt).clone()
        x0 = x32.detach().to(dt).clone()

        def run_det():
            bb = b0.clone().requires_grad_(True)
            xx = x0.clone().requires_grad_(True)
            yy = mod.edge_node_dot(bb, xx, g, groups=groups, side=side)
            gg1 = torch.autograd.grad(yy.pow(2).sum(), (bb, xx), create_graph=True)
            gg2 = torch.autograd.grad(sum(t.pow(2).sum() for t in gg1), (bb, xx))
            return yy.detach(), *[t.detach() for t in gg1], *gg2

        ref_det = run_det()
        for _ in range(3):
            for r, c_val in zip(ref_det, run_det(), strict=True):
                assert torch.equal(r, c_val)

    # torch.compile(dynamic=True, fullgraph=True) zero recompiles across varying sizes
    torch._dynamo.reset()

    def fn(bb, xx, topo):
        return qgraph.edge_node_dot(bb, xx, topo, groups=groups, side=side)

    # Use backend="eager" in unit tests to verify Dynamo fullgraph/0-recompile without Inductor latency
    compiled = torch.compile(fn, dynamic=True, fullgraph=True, backend="eager")
    before_graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    for idx, (n_dst, n_src, n_e) in enumerate([(80, 100, 600), (110, 130, 900), (140, 170, 1200)]):
        gt = _make_random_topo(n_src, n_dst, n_e, device="cuda", seed=700 + idx)
        ns = n_src if side == "src" else n_dst
        bb = torch.randn(n_e, m_dim, device="cuda", requires_grad=True)
        xx = torch.randn(ns, m_dim, 64, device="cuda", requires_grad=True)
        compiled(bb, xx, gt).pow(2).sum().backward()
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] - before_graphs == 1
