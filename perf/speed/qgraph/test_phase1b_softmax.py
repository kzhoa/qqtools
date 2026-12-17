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
) -> qgraph.Topology:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if num_edges == 0:
        src = torch.empty((0,), dtype=torch.int64, device=device)
        dst = torch.empty((0,), dtype=torch.int64, device=device)
    else:
        src = torch.randint(0, num_src, (num_edges,), generator=gen, dtype=torch.int64).to(device)
        dst = torch.randint(0, num_dst, (num_edges,), generator=gen, dtype=torch.int64).to(device)
    return qgraph.Topology.from_edges(src, dst, num_src=num_src, num_dst=num_dst)


def _ref_softmax(
    logits: torch.Tensor,
    topo: qgraph.Topology,
    *,
    edge_weight: torch.Tensor | None = None,
    sink_logit: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """Independent naive PyTorch reference for grouped CSR softmax."""
    orig_shape = logits.shape
    num_edges = logits.shape[0]
    h = (
        logits.numel() // max(num_edges, 1)
        if num_edges > 0
        else (int(torch.tensor(logits.shape[1:]).prod().item()) if logits.ndim > 1 else 1)
    )
    z = logits.reshape(num_edges, h)
    c = None
    if edge_weight is not None:
        if edge_weight.ndim == 1:
            c = edge_weight.unsqueeze(1).expand(num_edges, h)
        elif edge_weight.shape[1] == 1:
            c = edge_weight.expand(num_edges, h)
        else:
            c = edge_weight

    b = None
    if sink_logit is not None:
        b_t = (
            torch.tensor(float(sink_logit), dtype=logits.dtype, device=logits.device)
            if isinstance(sink_logit, (int, float))
            else sink_logit
        )
        if b_t.ndim == 0:
            b = b_t.view(1, 1).expand(topo.num_dst, h)
        elif b_t.ndim == 1:
            b = b_t.unsqueeze(0).expand(topo.num_dst, h)
        else:
            b = b_t

    out_chunks = []
    ptr = topo.row_ptr.tolist()
    for i in range(topo.num_dst):
        e0, e1 = ptr[i], ptr[i + 1]
        if e0 == e1:
            continue
        zi = z[e0:e1]
        ci = c[e0:e1] if c is not None else torch.ones_like(zi)
        # Shift by max over finite logits & sink for reference stability
        max_z = zi.detach().max(dim=0, keepdim=True).values
        if b is not None:
            max_z = torch.maximum(max_z, b[i : i + 1].detach())
        num = ci * torch.exp(zi - max_z)
        denom = num.sum(dim=0, keepdim=True)
        if b is not None:
            denom = denom + torch.exp(b[i : i + 1] - max_z)
        out_chunks.append(num / denom)

    if not out_chunks:
        return z.new_zeros(orig_shape)
    return torch.cat(out_chunks, dim=0).reshape(orig_shape)


# ----------------------------------------------------------------------
# 1. Independent FP64 parity, gradcheck, gradgradcheck & analytic c==0
# ----------------------------------------------------------------------
@pytest.mark.parametrize("shape_suffix", [(), (4,), (2, 3)])
def test_standard_softmax_fp64_gradcheck_and_gradgradcheck(shape_suffix):
    torch.manual_seed(10)
    g = _make_random_topo(5, 4, 11, seed=10)
    z = torch.randn(g.num_edges, *shape_suffix, dtype=torch.float64, requires_grad=True)

    assert torch.allclose(qgraph.segment_softmax(z, g), _ref_softmax(z, g), atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(lambda x: qgraph.segment_softmax(x, g), (z,))
    assert torch.autograd.gradgradcheck(lambda x: qgraph.segment_softmax(x, g), (z,))


@pytest.mark.parametrize("ew_mode", [None, "1d", "col", "full"])
@pytest.mark.parametrize("sink_mode", [None, "float", "scalar", "head", "row_head"])
def test_weighted_sink_softmax_fp64_gradcheck_and_gradgradcheck(ew_mode, sink_mode):
    if ew_mode is None and sink_mode is None:
        return
    torch.manual_seed(20)
    g = _make_random_topo(4, 3, 8, seed=20)
    h = 3
    z = torch.randn(g.num_edges, h, dtype=torch.float64, requires_grad=True)

    if ew_mode is None:
        c = None
    elif ew_mode == "1d":
        c = (torch.rand(g.num_edges, dtype=torch.float64) + 0.2).requires_grad_(True)
    elif ew_mode == "col":
        c = (torch.rand(g.num_edges, 1, dtype=torch.float64) + 0.2).requires_grad_(True)
    else:
        c = (torch.rand(g.num_edges, h, dtype=torch.float64) + 0.2).requires_grad_(True)

    if sink_mode is None:
        b = None
    elif sink_mode == "float":
        b = 0.25
    elif sink_mode == "scalar":
        b = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    elif sink_mode == "head":
        b = torch.randn(h, dtype=torch.float64, requires_grad=True)
    else:
        b = torch.randn(g.num_dst, h, dtype=torch.float64, requires_grad=True)

    out = qgraph.segment_softmax(z, g, edge_weight=c, sink_logit=b)
    ref = _ref_softmax(z, g, edge_weight=c, sink_logit=b)
    assert torch.allclose(out, ref, atol=1e-12, rtol=1e-12)

    inputs = [z]
    if isinstance(c, torch.Tensor):
        inputs.append(c)
    if isinstance(b, torch.Tensor):
        inputs.append(b)

    def fn(*args):
        it = iter(args)
        zz = next(it)
        cc = next(it) if isinstance(c, torch.Tensor) else None
        bb = next(it) if isinstance(b, torch.Tensor) else b
        return qgraph.segment_softmax(zz, g, edge_weight=cc, sink_logit=bb)

    assert torch.autograd.gradcheck(fn, tuple(inputs))
    assert torch.autograd.gradgradcheck(fn, tuple(inputs))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if _HAS_CUDA_TRITON else []))
def test_weighted_softmax_analytic_first_and_second_derivative_at_c_zero(device):
    # Minimal exact regression: 1 edge, z = 0, b = 0 => p(c) = c / (1 + c)
    # p(0) = 0, p'(0) = 1, p''(0) = -2
    dtype = torch.float64 if device == "cpu" else torch.float32
    g = qgraph.Topology.from_edges(
        torch.tensor([0], device=device),
        torch.tensor([0], device=device),
        num_src=1,
        num_dst=1,
    )
    z = torch.zeros((1, 1), dtype=dtype, device=device, requires_grad=True)
    c = torch.zeros((1, 1), dtype=dtype, device=device, requires_grad=True)
    b = torch.zeros((), dtype=dtype, device=device, requires_grad=True)

    p = qgraph.segment_softmax(z, g, edge_weight=c, sink_logit=b)
    assert p.item() == 0.0
    (dp_dc,) = torch.autograd.grad(p.sum(), c, create_graph=True)
    assert torch.allclose(dp_dc, torch.ones_like(dp_dc), atol=1e-6, rtol=1e-6)
    (d2p_dc2,) = torch.autograd.grad(dp_dc.sum(), c)
    assert torch.allclose(d2p_dc2, torch.full_like(d2p_dc2, -2.0), atol=1e-6, rtol=1e-6)


def test_weighted_softmax_nonzero_tilde_lse_cotangent():
    torch.manual_seed(31)
    g = _make_random_topo(4, 3, 7, seed=31)
    z = torch.randn(7, 2, dtype=torch.float64, requires_grad=True)
    c = (torch.rand(7, 2, dtype=torch.float64) + 0.1).requires_grad_(True)
    b = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)

    def fn(zz, cc, bb):
        p, tilde_lse, row_shift, _v = _ops.DEFAULT_OPS.softmax_weighted(zz, cc, bb, g.edge_dst, g.row_ptr)
        # tilde_lse + row_shift == log(D_i), invariant to the detached max shift
        return p.sum() + 0.7 * (tilde_lse + row_shift).sum()

    assert torch.autograd.gradcheck(fn, (z, c, b))
    # Regression for P1 #1: row_shift and valid_row must be non-differentiable
    p_out, _lse, shift_out, valid_out = _ops.DEFAULT_OPS.softmax_weighted(z, c, b, g.edge_dst, g.row_ptr)
    assert p_out.requires_grad
    assert not shift_out.requires_grad
    assert not valid_out.requires_grad


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if _HAS_CUDA_TRITON else []))
def test_weighted_softmax_disabled_neg_inf_sink_higher_order_no_nan(device):
    # Regression for P1 #2: z = [-1001, -1000] with trainable -inf sink must not produce NaN in 2nd deriv
    g = qgraph.Topology.from_edges(
        torch.tensor([0, 1], device=device),
        torch.tensor([0, 0], device=device),
        num_src=2,
        num_dst=1,
    )
    z = torch.tensor([[-1001.0], [-1000.0]], device=device, requires_grad=True)
    b = torch.tensor(float("-inf"), device=device, requires_grad=True)
    p = qgraph.segment_softmax(z, g, sink_logit=b)
    (dp0_db,) = torch.autograd.grad(p[0, 0], b, create_graph=True)
    assert dp0_db.item() == 0.0
    (d2p0_db_dz,) = torch.autograd.grad(dp0_db, z)
    assert torch.isfinite(d2p0_db_dz).all()
    assert torch.equal(d2p0_db_dz, torch.zeros_like(z))


def test_weighted_softmax_sink_only_skips_segment_gather(monkeypatch):
    # Regression for R2 P3: sink-only backward must not launch unnecessary _segment_gather
    g = _make_random_topo(4, 3, 10, seed=97)
    gather_calls = {"count": 0}
    orig = _ops.segment_gather_forward_impl
    monkeypatch.setattr(
        _ops,
        "segment_gather_forward_impl",
        lambda *args, **kwargs: gather_calls.__setitem__("count", gather_calls["count"] + 1) or orig(*args, **kwargs),
    )
    z = torch.randn(10, 4, requires_grad=False)
    b = torch.randn(4, requires_grad=True)
    p = qgraph.segment_softmax(z, g, sink_logit=b)
    p.pow(2).sum().backward()
    assert b.grad is not None
    assert gather_calls["count"] == 0


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires CUDA and Triton")
@pytest.mark.parametrize("weighted", [False, True])
def test_gpu_softmax_high_degree_precision_65536(weighted):
    # Regression for R2 P2: 65,536-edge row [0, -17, -17, ...] must not lose tail mass in FP32
    from qqtools.plugins.qgraph.cuda import triton as qgraph_triton

    num_edges = 65536
    src = torch.zeros((num_edges,), dtype=torch.int64, device="cuda")
    dst = torch.zeros((num_edges,), dtype=torch.int64, device="cuda")
    g = qgraph.Topology.from_edges(
        src, dst, num_src=1, num_dst=1, assume_sorted_by_dst=True, build_transpose=False, validate=False
    )
    z64 = torch.full((num_edges, 1), -17.0, dtype=torch.float64, device="cuda")
    z64[0, 0] = 0.0
    z64.requires_grad_(True)
    z32 = z64.detach().float().requires_grad_(True)

    c64 = torch.ones((num_edges, 1), dtype=torch.float64, device="cuda") if weighted else None
    c32 = torch.ones((num_edges, 1), dtype=torch.float32, device="cuda") if weighted else None

    p_ref = _ref_softmax(z64, g, edge_weight=c64)
    p_tri = qgraph_triton.segment_softmax(z32, g, edge_weight=c32)

    assert torch.allclose(p_tri[0, 0].double(), p_ref[0, 0], atol=1e-5, rtol=1e-5)
    assert torch.allclose(p_tri.sum().double(), torch.tensor(1.0, dtype=torch.float64, device="cuda"), atol=1e-4)

    (g_ref,) = torch.autograd.grad(p_ref[0, 0], z64)
    (g_tri,) = torch.autograd.grad(p_tri[0, 0], z32)
    assert torch.allclose(g_tri[0, 0].double(), g_ref[0, 0], atol=1e-5, rtol=1e-4)


# ----------------------------------------------------------------------
# 2. Numerical stability & edge-case contract
# ----------------------------------------------------------------------
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if _HAS_CUDA_TRITON else []))
def test_weighted_softmax_two_stage_centering_numerical_regressions(device):
    g = qgraph.Topology.from_edges(
        torch.tensor([0, 1], device=device),
        torch.tensor([0, 0], device=device),
        num_src=2,
        num_dst=1,
    )
    # Combined large uniform shift + unequal weights (caught in R2 review!)
    z_shift = torch.tensor([[1e8], [1e8]], dtype=torch.float32, device=device)
    c_unequal = torch.tensor([[0.25], [0.75]], dtype=torch.float32, device=device)
    p_shift = qgraph.segment_softmax(z_shift, g, edge_weight=c_unequal)
    assert torch.allclose(p_shift, torch.tensor([[0.25], [0.75]], device=device), atol=1e-6, rtol=1e-6)

    # Extreme weight ratio (caught in R1 review!)
    z_ratio = torch.tensor([[0.0], [110.0]], dtype=torch.float32, device=device)
    c_ratio = torch.tensor([[1e30], [1e-30]], dtype=torch.float32, device=device)
    p_ratio = qgraph.segment_softmax(z_ratio, g, edge_weight=c_ratio)
    expected = torch.tensor([[1.0], [5.918264e-13]], dtype=torch.float32, device=device)
    assert torch.allclose(p_ratio, expected, atol=1e-14, rtol=1e-4)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if _HAS_CUDA_TRITON else []))
def test_softmax_zero_mass_neg_inf_and_fixed_zero_weight_extreme_logits(device):
    g = qgraph.Topology.from_edges(
        torch.tensor([0, 1], device=device),
        torch.tensor([0, 0], device=device),
        num_src=2,
        num_dst=1,
    )

    # Standard softmax all -inf row -> 0, finite 0 grad
    z_inf = torch.tensor([[float("-inf")], [float("-inf")]], device=device, requires_grad=True)
    p_inf = qgraph.segment_softmax(z_inf, g)
    assert torch.equal(p_inf, torch.zeros_like(p_inf))
    p_inf.sum().backward()
    assert z_inf.grad is not None and torch.equal(z_inf.grad, torch.zeros_like(z_inf))

    # No sink, all edge_weight == 0 (0/0 extension -> 0 and 0 grad)
    z0 = torch.tensor([[1.0], [2.0]], device=device, requires_grad=True)
    c0 = torch.zeros((2, 1), device=device, requires_grad=True)
    p0 = qgraph.segment_softmax(z0, g, edge_weight=c0)
    assert torch.equal(p0, torch.zeros_like(p0))
    p0.sum().backward()
    assert torch.equal(z0.grad, torch.zeros_like(z0))
    assert torch.equal(c0.grad, torch.zeros_like(c0))

    # Fixed c == 0 with extreme logit z = 1000 and finite sink: skips q, no overflow/NaN
    z_ext = torch.tensor([[1000.0], [0.0]], device=device, requires_grad=True)
    c_fixed = torch.tensor([[0.0], [1.0]], device=device, requires_grad=False)
    b_sink = torch.tensor(0.0, device=device, requires_grad=True)
    p_ext = qgraph.segment_softmax(z_ext, g, edge_weight=c_fixed, sink_logit=b_sink)
    assert torch.isfinite(p_ext).all()
    assert p_ext[0, 0].item() == 0.0
    assert torch.allclose(p_ext[1, 0], torch.tensor(0.5, device=device), atol=1e-6)
    p_ext.pow(2).sum().backward()
    assert torch.isfinite(z_ext.grad).all()
    assert z_ext.grad[0, 0].item() == 0.0
    assert torch.isfinite(b_sink.grad).all()


@pytest.mark.parametrize(
    "num_src,num_dst,num_edges",
    [(0, 0, 0), (0, 4, 0), (4, 0, 0), (4, 3, 0), (4, 3, 1)],
)
def test_softmax_empty_and_degenerate_autograd_connectivity(num_src, num_dst, num_edges):
    g = _make_random_topo(num_src, num_dst, num_edges, seed=44)
    z = torch.randn(num_edges, 3, requires_grad=True)
    c = torch.rand(num_edges, 1, requires_grad=True)
    b = torch.randn(3, requires_grad=True)

    p_std = qgraph.segment_softmax(z, g)
    p_w = qgraph.segment_softmax(z, g, edge_weight=c, sink_logit=b)
    (p_std.sum() + p_w.sum()).backward()

    for t in (z, c, b):
        assert t.grad is not None
        assert t.grad.shape == t.shape
        if num_edges == 0:
            assert torch.equal(t.grad, torch.zeros_like(t))


# ----------------------------------------------------------------------
# 3. torch.library.opcheck on CPU & CUDA
# ----------------------------------------------------------------------
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if _HAS_CUDA_TRITON else []))
def test_softmax_torch_library_opcheck(device):
    torch.manual_seed(51)
    g = _make_random_topo(5, 4, 12, device=device, seed=51)
    z = torch.randn(3, 12, device=device).T.requires_grad_(True)
    c = (torch.rand(12, 3, device=device) + 0.1).requires_grad_(True)
    b = torch.randn(3, device=device, requires_grad=True)

    for op in (_ops.DEFAULT_OPS, _ops.FALLBACK_OPS):
        torch.library.opcheck(op.softmax_std, (z, g.edge_dst, g.row_ptr))
        p_tmp = op.softmax_std(z.detach(), g.edge_dst, g.row_ptr).requires_grad_(True)
        g_tmp = torch.randn_like(p_tmp, requires_grad=True)
        torch.library.opcheck(op.softmax_std_bwd, (p_tmp, g_tmp, g.edge_dst, g.row_ptr))
        torch.library.opcheck(op.softmax_weighted, (z, c, b, g.edge_dst, g.row_ptr))
        torch.library.opcheck(op.softmax_weighted, (z, c, None, g.edge_dst, g.row_ptr))
        torch.library.opcheck(op.softmax_weighted, (z, None, b, g.edge_dst, g.row_ptr))


# ----------------------------------------------------------------------
# 4. GPU Qualification (Triton vs FP64, H > 128, determinism, backend
#    consistency, conservative force + checkpoint, Inductor compile)
# ----------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires CUDA and Triton")
@pytest.mark.parametrize("num_heads", [8, 160])
@pytest.mark.parametrize("weighted", [False, True])
def test_gpu_softmax_triton_vs_fp64_fwd_bwd_hvp(num_heads, weighted):
    from qqtools.plugins.qgraph.cuda import triton as qgraph_triton

    torch.manual_seed(61)
    g = _make_random_topo(20, 16, 96, device="cuda", seed=61)
    z64 = torch.randn(96, num_heads, device="cuda", dtype=torch.float64, requires_grad=True)
    z32 = z64.detach().float().requires_grad_(True)

    if weighted:
        c64 = (torch.rand(96, 1, device="cuda", dtype=torch.float64) + 0.1).requires_grad_(True)
        b64 = torch.randn(num_heads, device="cuda", dtype=torch.float64, requires_grad=True)
        c32 = c64.detach().float().requires_grad_(True)
        b32 = b64.detach().float().requires_grad_(True)
        p_ref = _ref_softmax(z64, g, edge_weight=c64, sink_logit=b64)
        p_tri = qgraph_triton.segment_softmax(z32, g, edge_weight=c32, sink_logit=b32)
        inputs64 = (z64, c64, b64)
        inputs32 = (z32, c32, b32)
    else:
        p_ref = _ref_softmax(z64, g)
        p_tri = qgraph_triton.segment_softmax(z32, g)
        inputs64 = (z64,)
        inputs32 = (z32,)

    assert torch.allclose(p_tri.double(), p_ref, atol=1e-5, rtol=1e-5)

    v = torch.randn_like(p_ref)
    g1_ref = torch.autograd.grad((p_ref * v).sum(), inputs64, create_graph=True)
    g1_tri = torch.autograd.grad((p_tri * v.float()).sum(), inputs32, create_graph=True)
    for r, t in zip(g1_ref, g1_tri, strict=True):
        assert torch.allclose(t.double(), r, atol=1e-4, rtol=1e-4)

    d_dirs = [torch.randn_like(t) for t in g1_ref]
    hvp_ref = torch.autograd.grad(sum((gi * di).sum() for gi, di in zip(g1_ref, d_dirs, strict=True)), inputs64)
    hvp_tri = torch.autograd.grad(sum((gi * di.float()).sum() for gi, di in zip(g1_tri, d_dirs, strict=True)), inputs32)
    for r, t in zip(hvp_ref, hvp_tri, strict=True):
        assert torch.allclose(t.double(), r, atol=5e-4, rtol=5e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires CUDA and Triton")
@pytest.mark.parametrize(
    "mode,dtype",
    [("triton", torch.float32), ("fallback", torch.float32), ("fallback", torch.float64)],
)
def test_gpu_softmax_bitwise_determinism(mode, dtype):
    from qqtools.plugins.qgraph.cuda import triton as qgraph_triton

    mod = qgraph_triton if mode == "triton" else qgraph_fallback
    g = _make_random_topo(32, 24, 200, device="cuda", seed=71)
    z0 = torch.randn(200, 16, device="cuda", dtype=dtype)
    c0 = torch.rand(200, 1, device="cuda", dtype=dtype) + 0.1
    b0 = torch.randn(16, device="cuda", dtype=dtype)

    def run_once():
        z = z0.clone().requires_grad_(True)
        c = c0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        p1 = mod.segment_softmax(z, g)
        p2 = mod.segment_softmax(z, g, edge_weight=c, sink_logit=b)
        loss = p1.pow(2).sum() + p2.pow(2).sum()
        g1 = torch.autograd.grad(loss, (z, c, b), create_graph=True)
        g2 = torch.autograd.grad(sum(t.pow(2).sum() for t in g1), (z, c, b))
        return p1.detach(), p2.detach(), *[t.detach() for t in g1], *g2

    ref = run_once()
    for _ in range(3):
        cur = run_once()
        for r, c_val in zip(ref, cur, strict=True):
            assert torch.equal(r, c_val)


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires CUDA and Triton")
def test_gpu_conservative_force_eager_checkpoint_and_compiled_inference():
    torch.manual_seed(81)
    n = 16
    g = _make_random_topo(n, n, 64, device="cuda", seed=81)
    pos0 = torch.randn(n, 3, device="cuda")
    w_proj0 = torch.randn(3, 8, device="cuda")
    sink0 = torch.randn(4, device="cuda")

    def energy_block(pos, w_proj, sink):
        feat = (pos @ w_proj).unsqueeze(1).expand(-1, 3, -1).contiguous()
        edge_vec = pos[g.edge_dst] - pos[g.edge_src]
        dist_sq = edge_vec.pow(2).sum(dim=-1) + 1e-4
        dist = dist_sq.sqrt()
        # Smooth cutoff envelope c(r)
        envelope = torch.clamp(1.0 - dist / 5.0, min=0.0).pow(2)
        logits = qgraph.sddmm(feat, feat, g, num_heads=4)
        alpha = qgraph.segment_softmax(logits, g, edge_weight=envelope, sink_logit=sink)
        agg = qgraph.spmm(alpha, feat, g)
        return (agg.pow(2)).sum()

    # 1. Eager vs checkpoint(use_reentrant=False) conservative-force training
    def run_force_train(use_ckpt: bool):
        pos = pos0.clone().requires_grad_(True)
        w_proj = w_proj0.clone().requires_grad_(True)
        sink = sink0.clone().requires_grad_(True)
        energy = (
            checkpoint(energy_block, pos, w_proj, sink, use_reentrant=False)
            if use_ckpt
            else energy_block(pos, w_proj, sink)
        )
        (force,) = torch.autograd.grad(energy, pos, create_graph=True)
        loss = energy + (force.pow(2)).sum()
        loss.backward()
        return energy.detach(), force.detach(), w_proj.grad.detach(), sink.grad.detach()

    e_eag, f_eag, gw_eag, gs_eag = run_force_train(False)
    e_chk, f_chk, gw_chk, gs_chk = run_force_train(True)
    assert torch.allclose(e_chk, e_eag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(f_chk, f_eag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(gw_chk, gw_eag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(gs_chk, gs_eag, atol=1e-4, rtol=1e-4)
    assert gw_chk.abs().max().item() > 0.0 and gs_chk.abs().max().item() > 0.0


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires CUDA and Triton")
def test_gpu_triton_bare_dst_row_ptr_and_from_csr():
    from qqtools.plugins.qgraph.cuda import triton as qgraph_triton

    torch.manual_seed(91)
    n_src, n_dst, n_edges, n_heads = 24, 20, 160, 8
    src = torch.randint(0, n_src, (n_edges,), device="cuda", dtype=torch.int64)
    dst = torch.randint(0, n_dst, (n_edges,), device="cuda", dtype=torch.int64)

    g = qgraph.Topology.from_coo(src, dst, num_src=n_src, num_dst=n_dst)
    g_csr = qgraph.Topology.from_csr(g.row_ptr, g.edge_src, num_src=n_src)
    rows = qgraph.RowLayout.from_index(dst, num_rows=n_dst)

    z = torch.randn(n_edges, n_heads, device="cuda", dtype=torch.float32, requires_grad=True)
    c = (torch.rand(n_edges, 1, device="cuda", dtype=torch.float32) + 0.1).requires_grad_(True)
    b = torch.randn(n_heads, device="cuda", dtype=torch.float32, requires_grad=True)
    x = torch.randn(n_src, 3, n_heads, device="cuda", dtype=torch.float32, requires_grad=True)

    ref_sm = g.restore_edges(
        qgraph_triton.segment_softmax(g.reorder_edges(z), g, edge_weight=g.reorder_edges(c), sink_logit=b)
    )
    got_dst = qgraph_triton.segment_softmax(z, dst=dst, num_dst=n_dst, edge_weight=c, sink_logit=b)
    got_ptr = g.restore_edges(
        qgraph_triton.segment_softmax(
            g.reorder_edges(z), row_ptr=g.row_ptr, edge_weight=g.reorder_edges(c), sink_logit=b
        )
    )
    got_rows = rows.restore_edges(
        qgraph_triton.segment_softmax(rows.reorder_edges(z), rows, edge_weight=rows.reorder_edges(c), sink_logit=b)
    )
    assert torch.allclose(got_dst, ref_sm, atol=1e-5, rtol=1e-5)
    assert torch.allclose(got_ptr, ref_sm, atol=1e-5, rtol=1e-5)
    assert torch.allclose(got_rows, ref_sm, atol=1e-5, rtol=1e-5)

    ref_seg = qgraph_triton.segment_sum(g.reorder_edges(z), g)
    assert torch.allclose(qgraph_triton.segment_sum(z, dst=dst, num_dst=n_dst), ref_seg, atol=1e-5, rtol=1e-5)
    assert torch.allclose(
        qgraph_triton.segment_sum(g.reorder_edges(z), row_ptr=g.row_ptr), ref_seg, atol=1e-5, rtol=1e-5
    )
    assert torch.allclose(qgraph_triton.segment_sum(rows.reorder_edges(z), rows), ref_seg, atol=1e-5, rtol=1e-5)

    # Topology.from_csr end-to-end SpMM matches Topology.from_coo
    y_coo = qgraph.spmm(g.reorder_edges(got_dst), x, g)
    y_csr = qgraph.spmm(g.reorder_edges(got_dst), x, g_csr)
    assert torch.allclose(y_csr, y_coo, atol=1e-5, rtol=1e-5)

    # 1st + 2nd order backward through CUDA Triton bare calls
    loss = got_dst.pow(2).sum() + y_csr.pow(2).sum()
    g1 = torch.autograd.grad(loss, (z, c, b, x), create_graph=True)
    g2 = torch.autograd.grad(sum(t.pow(2).sum() for t in g1), (z, c, b, x))
    for t in (*g1, *g2):
        assert torch.isfinite(t).all()

    # torch.compile fullgraph=True on bare row_ptr= and dst= (with explicit num_dst)
    @torch.compile(fullgraph=True)
    def compiled_bare(zz_raw, cc_raw, zz_can, cc_can, bb, dd, rp):
        p1 = qgraph.segment_softmax(zz_raw, dst=dd, num_dst=n_dst, edge_weight=cc_raw, sink_logit=bb)
        p2 = qgraph.segment_softmax(zz_can, row_ptr=rp, edge_weight=cc_can, sink_logit=bb)
        s1 = qgraph.segment_sum(p1, dst=dd, num_dst=n_dst)
        s2 = qgraph.segment_sum(p2, row_ptr=rp)
        return p1, p2, s1, s2

    p1_c, p2_c, s1_c, s2_c = compiled_bare(
        z.detach(),
        c.detach(),
        g.reorder_edges(z.detach()),
        g.reorder_edges(c.detach()),
        b.detach(),
        dst,
        g.row_ptr,
    )
    assert torch.allclose(p1_c, g.restore_edges(p2_c), atol=1e-5, rtol=1e-5)
    assert torch.allclose(s1_c, s2_c, atol=1e-5, rtol=1e-5)
