from __future__ import annotations

import math

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from qqtools.plugins import qgraph
from qqtools.plugins.qgraph import _ops
from qqtools.plugins.qgraph import fallback as qgraph_fallback

_HAS_CUDA_TRITON = torch.cuda.is_available() and _ops.has_triton()


# ----------------------------------------------------------------------
# Independent naive FP64 math references (do NOT share _ops.py autograd)
# ----------------------------------------------------------------------
def _ref_spmm(weight: torch.Tensor, x: torch.Tensor, topo: qgraph.Topology) -> torch.Tensor:
    num_dst = topo.num_dst
    num_heads = weight.shape[1]
    m_dims = x.shape[1:-1]
    m_prod = math.prod(m_dims) if m_dims else 1
    k_dim = x.shape[-1] // num_heads
    x_4d = x.reshape(x.shape[0], m_prod, num_heads, k_dim)
    out = x.new_zeros((num_dst, m_prod, num_heads, k_dim))
    if topo.num_edges > 0:
        msg = weight.unsqueeze(1).unsqueeze(-1) * x_4d[topo.edge_src]
        out = out.index_add(0, topo.edge_dst, msg)
    return out.reshape((num_dst, *m_dims, x.shape[-1]))


def _ref_sddmm(a: torch.Tensor, b: torch.Tensor, topo: qgraph.Topology, num_heads: int | None = None) -> torch.Tensor:
    h = a.shape[-1] if num_heads is None else num_heads
    m_dims = a.shape[1:-1]
    m_prod = math.prod(m_dims) if m_dims else 1
    k_dim = a.shape[-1] // h
    a_4d = a.reshape(a.shape[0], m_prod, h, k_dim)
    b_4d = b.reshape(b.shape[0], m_prod, h, k_dim)
    if topo.num_edges == 0:
        return a.new_zeros((0, h))
    return (a_4d[topo.edge_dst] * b_4d[topo.edge_src]).sum(dim=(1, 3))


def _ref_segment_sum(edge_feat: torch.Tensor, topo: qgraph.Topology) -> torch.Tensor:
    out = edge_feat.new_zeros((topo.num_dst, *edge_feat.shape[1:]))
    if topo.num_edges > 0:
        out = out.index_add(0, topo.edge_dst, edge_feat)
    return out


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


# ----------------------------------------------------------------------
# 1. Independent FP64 parity, gradcheck, gradgradcheck & 3rd-order AD
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "m_dims,num_heads,k_dim",
    [
        ((), 4, 1),
        ((3,), 4, 2),
        ((2, 3), 3, 2),
    ],
)
def test_spmm_sddmm_segment_sum_fp64_gradcheck_and_gradgradcheck(m_dims, num_heads, k_dim):
    torch.manual_seed(42)
    g = _make_random_topo(5, 4, 11, seed=7)
    c_total = num_heads * k_dim

    w = torch.randn(g.num_edges, num_heads, dtype=torch.float64, requires_grad=True)
    x = torch.randn(g.num_src, *m_dims, c_total, dtype=torch.float64, requires_grad=True)
    a = torch.randn(g.num_dst, *m_dims, c_total, dtype=torch.float64, requires_grad=True)
    ef = torch.randn(g.num_edges, *m_dims, c_total, dtype=torch.float64, requires_grad=True)

    assert torch.allclose(qgraph.spmm(w, x, g), _ref_spmm(w, x, g), atol=1e-12, rtol=1e-12)
    assert torch.allclose(
        qgraph.sddmm(a, x, g, num_heads=num_heads),
        _ref_sddmm(a, x, g, num_heads=num_heads),
        atol=1e-12,
        rtol=1e-12,
    )
    assert torch.allclose(qgraph.segment_sum(ef, g), _ref_segment_sum(ef, g), atol=1e-12, rtol=1e-12)

    assert torch.autograd.gradcheck(lambda ww, xx: qgraph.spmm(ww, xx, g), (w, x))
    assert torch.autograd.gradgradcheck(lambda ww, xx: qgraph.spmm(ww, xx, g), (w, x))

    assert torch.autograd.gradcheck(lambda aa, bb: qgraph.sddmm(aa, bb, g, num_heads=num_heads), (a, x))
    assert torch.autograd.gradgradcheck(lambda aa, bb: qgraph.sddmm(aa, bb, g, num_heads=num_heads), (a, x))

    assert torch.autograd.gradcheck(lambda e: qgraph.segment_sum(e, g), (ef,))
    assert torch.autograd.gradgradcheck(lambda e: qgraph.segment_sum(e, g), (ef,))


def test_third_order_mixed_derivative_parity():
    torch.manual_seed(123)
    g = _make_random_topo(4, 3, 9, seed=11)

    def run_third_order(spmm_fn, sddmm_fn, seg_fn):
        w = torch.randn(g.num_edges, 2, dtype=torch.float64, requires_grad=True)
        x = torch.randn(g.num_src, 2, 4, dtype=torch.float64, requires_grad=True)
        a = torch.randn(g.num_dst, 2, 4, dtype=torch.float64, requires_grad=True)
        # Nonlinear composition so 3rd-order mixed derivative is non-trivial
        y = spmm_fn(w, x, g)
        s = sddmm_fn(a + torch.sin(y), x, g, num_heads=2)
        out = seg_fn(s**2, g).pow(2).sum()
        g1_x, g1_w = torch.autograd.grad(out, (x, w), create_graph=True)
        h = g1_x.pow(2).sum() + g1_w.pow(2).sum()
        g2_a, g2_x = torch.autograd.grad(h, (a, x), create_graph=True)
        t = torch.cos(g2_a).sum() + g2_x.pow(2).sum()
        return torch.autograd.grad(t, (w, x, a))

    torch.manual_seed(99)
    grads_q = run_third_order(qgraph.spmm, qgraph.sddmm, qgraph.segment_sum)
    torch.manual_seed(99)
    grads_ref = run_third_order(_ref_spmm, _ref_sddmm, _ref_segment_sum)
    for gq, gr in zip(grads_q, grads_ref, strict=True):
        assert torch.allclose(gq, gr, atol=1e-10, rtol=1e-10)
        assert gq.abs().max().item() > 0.0


# ----------------------------------------------------------------------
# 2. Empty/degenerate graphs (universal DDP autograd connectivity)
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "num_src,num_dst,num_edges",
    [(0, 0, 0), (0, 5, 0), (5, 0, 0), (5, 4, 0), (5, 4, 1)],
)
def test_empty_and_degenerate_autograd_connectivity(num_src, num_dst, num_edges):
    g = _make_random_topo(num_src, num_dst, num_edges, seed=3)
    w = torch.randn(num_edges, 3, dtype=torch.float32, requires_grad=True)
    x = torch.randn(num_src, 2, 6, dtype=torch.float32, requires_grad=True)
    a = torch.randn(num_dst, 2, 6, dtype=torch.float32, requires_grad=True)
    ef = torch.randn(num_edges, 2, 6, dtype=torch.float32, requires_grad=True)

    y = qgraph.spmm(w, x, g)
    s = qgraph.sddmm(a, x, g, num_heads=3)
    seg = qgraph.segment_sum(ef, g)

    assert y.shape == (num_dst, 2, 6)
    assert s.shape == (num_edges, 3)
    assert seg.shape == (num_dst, 2, 6)

    loss = y.sum() + s.sum() + seg.sum()
    loss.backward()

    for t in (w, x, a, ef):
        assert t.grad is not None
        assert t.grad.shape == t.shape
        if num_edges == 0:
            assert torch.equal(t.grad, torch.zeros_like(t))


# ----------------------------------------------------------------------
# 3. build_transpose=False contract & shape validation
# ----------------------------------------------------------------------
def test_build_transpose_false_contract():
    g = _make_random_topo(6, 4, 10, seed=5, build_transpose=False)
    w = torch.randn(10, 2, requires_grad=True)
    x = torch.randn(6, 3, 4, requires_grad=True)
    a = torch.randn(4, 3, 4, requires_grad=True)

    # Passes under torch.no_grad() even when tensors have requires_grad=True
    with torch.no_grad():
        out_spmm = qgraph.spmm(w, x, g)
        out_sddmm = qgraph.sddmm(a, x, g, num_heads=2)
        assert out_spmm.shape == (4, 3, 4)
        assert out_sddmm.shape == (10, 2)

    # Fails fast when grad enabled and source-side tensor requires grad
    with pytest.raises(ValueError, match="build_transpose=True"):
        qgraph.spmm(w, x, g)
    with pytest.raises(ValueError, match="build_transpose=True"):
        qgraph.sddmm(a, x, g, num_heads=2)

    # Allows dw-only and da-only backward without transpose
    x_fixed = x.detach()
    y = qgraph.spmm(w, x_fixed, g)
    y.pow(2).sum().backward()
    assert w.grad is not None

    s = qgraph.sddmm(a, x_fixed, g, num_heads=2)
    s.pow(2).sum().backward()
    assert a.grad is not None

    # Source size mismatch is rejected even when build_transpose=False
    with pytest.raises(RuntimeError):
        qgraph.spmm(w.detach(), torch.randn(5, 3, 4), g)


# ----------------------------------------------------------------------
# 4. Demand-driven ctx.needs_input_grad skipping (instrumented)
# ----------------------------------------------------------------------
def test_needs_input_grad_skips_unneeded_adjoints(monkeypatch):
    g = _make_random_topo(5, 4, 12, seed=13)
    counts = {"sddmm": 0, "spmm_t": 0, "spmm": 0}

    orig_sddmm = _ops.sddmm_forward_impl
    orig_spmm_t = _ops.spmm_transpose_forward_impl
    orig_spmm = _ops.spmm_forward_impl

    def wrap_sddmm(*args, **kwargs):
        counts["sddmm"] += 1
        return orig_sddmm(*args, **kwargs)

    def wrap_spmm_t(*args, **kwargs):
        counts["spmm_t"] += 1
        return orig_spmm_t(*args, **kwargs)

    def wrap_spmm(*args, **kwargs):
        counts["spmm"] += 1
        return orig_spmm(*args, **kwargs)

    monkeypatch.setattr(_ops, "sddmm_forward_impl", wrap_sddmm)
    monkeypatch.setattr(_ops, "spmm_transpose_forward_impl", wrap_spmm_t)
    monkeypatch.setattr(_ops, "spmm_forward_impl", wrap_spmm)

    # spmm with only x requiring grad -> skip sddmm
    w = torch.randn(12, 2)
    x = torch.randn(5, 2, 4, requires_grad=True)
    qgraph.spmm(w, x, g).sum().backward()
    assert counts["spmm"] == 1
    assert counts["spmm_t"] == 1
    assert counts["sddmm"] == 0

    # spmm with only w requiring grad -> skip spmm_transpose
    counts = {"sddmm": 0, "spmm_t": 0, "spmm": 0}
    w2 = torch.randn(12, 2, requires_grad=True)
    x2 = torch.randn(5, 2, 4)
    qgraph.spmm(w2, x2, g).sum().backward()
    assert counts["spmm"] == 1
    assert counts["sddmm"] == 1
    assert counts["spmm_t"] == 0

    # sddmm with only a requiring grad -> skip spmm_transpose
    counts = {"sddmm": 0, "spmm_t": 0, "spmm": 0}
    a = torch.randn(4, 2, 4, requires_grad=True)
    b = torch.randn(5, 2, 4)
    qgraph.sddmm(a, b, g, num_heads=2).sum().backward()
    assert counts["sddmm"] == 1
    assert counts["spmm"] == 1
    assert counts["spmm_t"] == 0


# ----------------------------------------------------------------------
# 5. torch.utils.checkpoint(use_reentrant=False) + 1st & 2nd order AD
# ----------------------------------------------------------------------
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if _HAS_CUDA_TRITON else []))
def test_checkpoint_non_reentrant_first_and_second_order(device):
    torch.manual_seed(21)
    g = _make_random_topo(8, 8, 24, device=device, seed=21)
    pos0 = torch.randn(8, 3, device=device)
    w_lin0 = torch.randn(3, 8, device=device)

    def block(pos, w_lin):
        feat = (pos @ w_lin).unsqueeze(1).expand(-1, 2, -1).contiguous()
        edge_vec = pos[g.edge_dst] - pos[g.edge_src]
        edge_dist = (edge_vec.pow(2).sum(dim=-1) + 1e-4).sqrt()
        alpha = torch.exp(-edge_dist).unsqueeze(-1).expand(-1, 4).contiguous()
        y = qgraph.spmm(alpha, feat, g)
        scores = qgraph.sddmm(y, feat, g, num_heads=4)
        node_e = qgraph.segment_sum(scores * alpha, g)
        return (node_e.pow(2)).sum()

    def run(use_ckpt: bool):
        pos = pos0.clone().requires_grad_(True)
        w_lin = w_lin0.clone().requires_grad_(True)
        energy = checkpoint(block, pos, w_lin, use_reentrant=False) if use_ckpt else block(pos, w_lin)
        (force,) = torch.autograd.grad(energy, pos, create_graph=True)
        loss = energy + (force.pow(2)).sum()
        loss.backward()
        return energy.detach(), force.detach(), pos.grad.detach(), w_lin.grad.detach()

    e_ref, f_ref, gp_ref, gw_ref = run(False)
    e_ck, f_ck, gp_ck, gw_ck = run(True)
    assert torch.allclose(e_ck, e_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(f_ck, f_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gp_ck, gp_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gw_ck, gw_ref, atol=1e-5, rtol=1e-5)
    assert gw_ck.abs().max().item() > 0.0


# ----------------------------------------------------------------------
# 6. torch.library.opcheck on CPU and CUDA (incl. non-contiguous inputs)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if _HAS_CUDA_TRITON else []))
def test_torch_library_opcheck(device):
    torch.manual_seed(33)
    g = _make_random_topo(6, 5, 14, device=device, seed=33)
    w = torch.randn(3, 14, device=device).T.requires_grad_(True)  # non-contiguous
    x = torch.randn(6, 6, 2, device=device).transpose(1, 2).requires_grad_(True)  # non-contiguous
    a = torch.randn(5, 2, 6, device=device, requires_grad=True)
    ef = torch.randn(14, 4, device=device, requires_grad=True)

    for op in (_ops.DEFAULT_OPS, _ops.FALLBACK_OPS):
        torch.library.opcheck(
            op.spmm,
            (w, x, g.edge_dst, g.edge_src, g.row_ptr, g.col_dst, g.col_edge, g.col_ptr),
        )
        torch.library.opcheck(
            op.spmm_transpose,
            (w, a, g.edge_dst, g.edge_src, g.row_ptr, g.col_dst, g.col_edge, g.col_ptr),
        )
        torch.library.opcheck(
            op.sddmm,
            (a, x, g.edge_dst, g.edge_src, g.row_ptr, g.col_dst, g.col_edge, g.col_ptr, 3),
        )
        torch.library.opcheck(
            op.segment_sum,
            (ef, g.edge_dst, g.row_ptr),
        )
        torch.library.opcheck(
            op.segment_gather,
            (a[:, 0, :4].contiguous(), g.edge_dst, g.row_ptr),
        )


def test_fallback_padded_block_no_nan_contamination_on_isolated_row():
    # Regression for P2 #6: isolated row must stay 0.0 when another row overflows to inf
    g = qgraph.Topology.from_edges(torch.tensor([0, 1]), torch.tensor([0, 2]), num_src=2, num_dst=3)
    w = torch.tensor([[1.0], [1e30]], dtype=torch.float32)
    x = torch.tensor([[1.0], [1e30]], dtype=torch.float32)
    out = qgraph_fallback.spmm(w, x, g)
    assert out[0, 0].item() == 1.0
    assert out[1, 0].item() == 0.0
    assert torch.isinf(out[2, 0])


# ----------------------------------------------------------------------
# 7. GPU Qualification Tests (Triton vs FP64, M=15/16/17/48, determinism,
#    backend consistency, non-current device, torch.compile, O(3) sanity)
# ----------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires CUDA and Triton")
@pytest.mark.parametrize(
    "m_dims,num_heads,k_dim",
    [
        ((1,), 8, 1),
        ((15,), 16, 1),
        ((16,), 16, 1),
        ((17,), 16, 1),
        ((48,), 64, 1),
        ((3, 16), 64, 1),
        ((4,), 160, 1),  # H > 128
        ((3,), 8, 4),  # K > 1
    ],
)
def test_gpu_triton_vs_fp64_reference_fwd_bwd_hvp(m_dims, num_heads, k_dim):
    from qqtools.plugins.qgraph.cuda import triton as qgraph_triton

    torch.manual_seed(101)
    g = _make_random_topo(24, 18, 120, device="cuda", seed=101)
    c_total = num_heads * k_dim

    w64 = torch.randn(g.num_edges, num_heads, device="cuda", dtype=torch.float64, requires_grad=True)
    x64 = torch.randn(g.num_src, *m_dims, c_total, device="cuda", dtype=torch.float64, requires_grad=True)
    a64 = torch.randn(g.num_dst, *m_dims, c_total, device="cuda", dtype=torch.float64, requires_grad=True)
    ef64 = torch.randn(g.num_edges, *m_dims, c_total, device="cuda", dtype=torch.float64, requires_grad=True)

    w32 = w64.detach().float().requires_grad_(True)
    x32 = x64.detach().float().requires_grad_(True)
    a32 = a64.detach().float().requires_grad_(True)
    ef32 = ef64.detach().float().requires_grad_(True)

    y_ref = _ref_spmm(w64, x64, g)
    s_ref = _ref_sddmm(a64, x64, g, num_heads=num_heads)
    seg_ref = _ref_segment_sum(ef64, g)

    y_tri = qgraph_triton.spmm(w32, x32, g)
    s_tri = qgraph_triton.sddmm(a32, x32, g, num_heads=num_heads)
    seg_tri = qgraph_triton.segment_sum(ef32, g)

    assert torch.allclose(y_tri.double(), y_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s_tri.double(), s_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(seg_tri.double(), seg_ref, atol=1e-4, rtol=1e-4)

    # 1st-order VJP + 2nd-order HVP
    v_y = torch.randn_like(y_ref)
    v_s = torch.randn_like(s_ref)
    v_seg = torch.randn_like(seg_ref)

    loss64 = (y_ref * v_y).sum() + (s_ref * v_s).sum() + (seg_ref * v_seg).sum()
    loss32 = (y_tri * v_y.float()).sum() + (s_tri * v_s.float()).sum() + (seg_tri * v_seg.float()).sum()

    g1_ref = torch.autograd.grad(loss64, (w64, x64, a64, ef64), create_graph=True)
    g1_tri = torch.autograd.grad(loss32, (w32, x32, a32, ef32), create_graph=True)
    for r, t in zip(g1_ref, g1_tri, strict=True):
        assert torch.allclose(t.double(), r, atol=1e-3, rtol=1e-3)

    d_dirs = [torch.randn_like(t) for t in g1_ref]
    hvp_ref = torch.autograd.grad(
        sum((g_i * d_i).sum() for g_i, d_i in zip(g1_ref, d_dirs, strict=True)),
        (w64, x64, a64),
    )
    hvp_tri = torch.autograd.grad(
        sum((g_i * d_i.float()).sum() for g_i, d_i in zip(g1_tri, d_dirs, strict=True)),
        (w32, x32, a32),
    )
    for r, t in zip(hvp_ref, hvp_tri, strict=True):
        assert torch.allclose(t.double(), r, atol=2e-3, rtol=2e-3)


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires CUDA and Triton")
def test_gpu_backend_consistency_and_strict_triton_errors(monkeypatch):
    from qqtools.plugins.qgraph.cuda import triton as qgraph_triton

    g = _make_random_topo(12, 10, 40, device="cuda", seed=55)

    # Strict triton rejects CPU and FP64
    with pytest.raises(ValueError, match="CUDA"):
        qgraph_triton.spmm(torch.randn(40, 2), torch.randn(12, 2), _make_random_topo(12, 10, 40))
    with pytest.raises(ValueError, match="float32"):
        qgraph_triton.spmm(
            torch.randn(40, 2, device="cuda", dtype=torch.float64),
            torch.randn(12, 2, device="cuda", dtype=torch.float64),
            g,
        )

    # Instrument calls to verify forced fallback NEVER touches Triton through fwd/bwd/2nd-bwd
    triton_calls = {"count": 0}
    fallback_calls = {"count": 0}

    for attr in (
        "spmm_triton_forward",
        "spmm_transpose_triton_forward",
        "sddmm_triton_forward",
        "segment_sum_triton_forward",
        "segment_gather_triton_forward",
    ):
        orig = getattr(_ops, attr)
        monkeypatch.setattr(
            _ops,
            attr,
            lambda *args, _o=orig, **kwargs: (
                triton_calls.__setitem__("count", triton_calls["count"] + 1) or _o(*args, **kwargs)
            ),
        )
    for attr in (
        "spmm_forward_impl",
        "spmm_transpose_forward_impl",
        "sddmm_forward_impl",
        "segment_sum_forward_impl",
        "segment_gather_forward_impl",
    ):
        orig = getattr(_ops, attr)
        monkeypatch.setattr(
            _ops,
            attr,
            lambda *args, _o=orig, **kwargs: (
                fallback_calls.__setitem__("count", fallback_calls["count"] + 1) or _o(*args, **kwargs)
            ),
        )

    w = torch.randn(40, 4, device="cuda", requires_grad=True)
    x = torch.randn(12, 2, 4, device="cuda", requires_grad=True)
    y = qgraph_fallback.spmm(w, x, g)
    g1_w, g1_x = torch.autograd.grad(y.pow(2).sum(), (w, x), create_graph=True)
    (g1_w.pow(2).sum() + g1_x.pow(2).sum()).backward()
    assert triton_calls["count"] == 0
    assert fallback_calls["count"] > 0

    # Strict Triton NEVER touches fallback through fwd/bwd/2nd-bwd
    triton_calls["count"] = 0
    fallback_calls["count"] = 0
    w2 = w.detach().clone().requires_grad_(True)
    x2 = x.detach().clone().requires_grad_(True)
    y2 = qgraph_triton.spmm(w2, x2, g)
    g1_w2, g1_x2 = torch.autograd.grad(y2.pow(2).sum(), (w2, x2), create_graph=True)
    (g1_w2.pow(2).sum() + g1_x2.pow(2).sum()).backward()
    assert fallback_calls["count"] == 0
    assert triton_calls["count"] > 0


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires CUDA and Triton")
@pytest.mark.parametrize(
    "mode,dtype",
    [("triton", torch.float32), ("fallback", torch.float32), ("fallback", torch.float64)],
)
def test_gpu_bitwise_determinism_fwd_bwd_double_bwd(mode, dtype):
    from qqtools.plugins.qgraph.cuda import triton as qgraph_triton

    mod = qgraph_triton if mode == "triton" else qgraph_fallback
    g = _make_random_topo(40, 32, 320, device="cuda", seed=77)
    w0 = torch.randn(320, 8, device="cuda", dtype=dtype)
    x0 = torch.randn(40, 4, 8, device="cuda", dtype=dtype)
    a0 = torch.randn(32, 4, 8, device="cuda", dtype=dtype)

    def run_once():
        w = w0.clone().requires_grad_(True)
        x = x0.clone().requires_grad_(True)
        a = a0.clone().requires_grad_(True)
        y = mod.spmm(w, x, g)
        s = mod.sddmm(a, x, g, num_heads=8)
        seg = mod.segment_sum(s, g)
        loss = y.pow(2).sum() + seg.pow(2).sum()
        g1 = torch.autograd.grad(loss, (w, x, a), create_graph=True)
        g2 = torch.autograd.grad(sum(t.pow(2).sum() for t in g1), (w, x, a))
        return y.detach(), s.detach(), seg.detach(), *[t.detach() for t in g1], *g2

    ref = run_once()
    for _ in range(3):
        cur = run_once()
        for r, c in zip(ref, cur, strict=True):
            assert torch.equal(r, c)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_HAS_CUDA_TRITON and torch.cuda.device_count() >= 2),
    reason="requires >=2 CUDA devices and Triton",
)
def test_gpu_non_current_device_launch():
    with torch.cuda.device(0):
        g1 = _make_random_topo(16, 12, 60, device="cuda:1", seed=88)
        w1 = torch.randn(60, 4, device="cuda:1", requires_grad=True)
        x1 = torch.randn(16, 2, 8, device="cuda:1", requires_grad=True)
        y1 = qgraph.spmm(w1, x1, g1)
        assert y1.device == torch.device("cuda:1")
        y1.pow(2).sum().backward()
        assert w1.grad is not None and x1.grad is not None


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires CUDA and Triton")
def test_gpu_torch_compile_dynamic_whole_topology():
    torch._dynamo.reset()

    def model_fn(x, x_real, w, a, g, g_real):
        y = qgraph.spmm(w, x, g)
        y_r = qgraph.spmm(w, x_real, g_real)
        s = qgraph.sddmm(a, x, g, num_heads=w.shape[1])
        seg = qgraph.segment_sum(s, g)
        return y + y_r + seg.unsqueeze(1)

    # Use backend="eager" in unit tests to verify Dynamo fullgraph/0-recompile without Inductor latency
    # (full Inductor qualification lives in perf/speed/qgraph/qualify_compile_ddp.py).
    compiled_fn = torch.compile(model_fn, dynamic=True, fullgraph=True, backend="eager")

    # First sequence: varying bipartite (N_dst, N_src, E >= 2) -> 0 recompiles after warmup
    seq = [
        (100, 140, 1000),
        (120, 165, 1500),
        (180, 230, 2400),
        (200, 260, 160),
    ]
    before_graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    for idx, (n_dst, n_src, n_e) in enumerate(seq):
        g = _make_random_topo(n_src, n_dst, n_e, device="cuda", seed=200 + idx)
        all2real = torch.arange(n_src, device="cuda") % n_dst
        g_real = g.with_source(all2real[g.edge_src], num_src=n_dst, input_order="canonical")
        x = torch.randn(n_src, 4, 8, device="cuda", requires_grad=True)
        x_real = torch.randn(n_dst, 4, 8, device="cuda", requires_grad=True)
        w = torch.randn(n_e, 8, device="cuda", requires_grad=True)
        a = torch.randn(n_dst, 4, 8, device="cuda", requires_grad=True)

        out = compiled_fn(x, x_real, w, a, g, g_real)
        out.pow(2).sum().backward()
        assert x.grad is not None and x_real.grad is not None and w.grad is not None

    after_graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    assert after_graphs - before_graphs == 1

    # Also verify degenerate E=1, E=0, and (0,0,0) execute cleanly
    for idx, (n_dst, n_src, n_e) in enumerate([(200, 260, 1), (200, 260, 0), (0, 0, 0)]):
        g = _make_random_topo(n_src, n_dst, n_e, device="cuda", seed=300 + idx)
        all2real = (
            torch.arange(n_src, device="cuda") % max(n_dst, 1)
            if n_src > 0
            else torch.empty((0,), dtype=torch.int64, device="cuda")
        )
        g_real = g.with_source(
            all2real[g.edge_src] if n_e > 0 else torch.empty((0,), dtype=torch.int64, device="cuda"),
            num_src=n_dst,
            input_order="canonical",
        )
        x = torch.randn(n_src, 4, 8, device="cuda", requires_grad=True)
        x_real = torch.randn(n_dst, 4, 8, device="cuda", requires_grad=True)
        w = torch.randn(n_e, 8, device="cuda", requires_grad=True)
        a = torch.randn(n_dst, 4, 8, device="cuda", requires_grad=True)
        out = compiled_fn(x, x_real, w, a, g, g_real)
        out.sum().backward()
        assert x.grad is not None and w.grad is not None


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires CUDA and Triton")
def test_gpu_o3_equivariance_sanity():
    from qqtools.o3 import rotations, wigner_D

    torch.manual_seed(404)
    g = _make_random_topo(16, 16, 80, device="cuda", seed=404)
    R = rotations.random_rotation(dtype=torch.float64, device="cuda")
    D_blocks = [wigner_D(ell, R) for ell in range(3)]
    D = torch.block_diag(*D_blocks).float()  # [9, 9]

    x = torch.randn(16, 9, 16, device="cuda")
    q = torch.randn(16, 9, 16, device="cuda")
    w = torch.randn(80, 16, device="cuda")

    Dx = torch.einsum("mn,nkc->mkc", D, x.transpose(0, 1)).transpose(0, 1).contiguous()
    Dq = torch.einsum("mn,nkc->mkc", D, q.transpose(0, 1)).transpose(0, 1).contiguous()

    y = qgraph.spmm(w, x, g)
    Dy = torch.einsum("mn,nkc->mkc", D, y.transpose(0, 1)).transpose(0, 1).contiguous()
    y_rot = qgraph.spmm(w, Dx, g)
    assert torch.allclose(y_rot, Dy, atol=1e-4, rtol=1e-4)

    s = qgraph.sddmm(q, x, g, num_heads=16)
    s_rot = qgraph.sddmm(Dq, Dx, g, num_heads=16)
    assert torch.allclose(s_rot, s, atol=1e-4, rtol=1e-4)

    # O(3) parity / reflection (-I: odd l flips sign, even l unchanged)
    parity = torch.diag(torch.tensor([1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0], device="cuda"))
    Px = torch.einsum("mn,nkc->mkc", parity, x.transpose(0, 1)).transpose(0, 1).contiguous()
    Py = torch.einsum("mn,nkc->mkc", parity, y.transpose(0, 1)).transpose(0, 1).contiguous()
    assert torch.allclose(qgraph.spmm(w, Px, g), Py, atol=1e-5, rtol=1e-5)

    # Node-relabeling equivariance
    perm = torch.randperm(16, device="cuda")
    inv_perm = torch.argsort(perm)
    g_p = qgraph.Topology.from_edges(inv_perm[g.edge_src], inv_perm[g.edge_dst], num_src=16, num_dst=16)
    y_p = qgraph.spmm(g_p.reorder_edges(w), x[perm], g_p)
    assert torch.allclose(y_p, y[perm], atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires CUDA and Triton")
def test_gpu_triton_large_grid_beyond_65535():
    # Regression for P2 #4: M=65536 and H=65536 must not hit CUDA 65,535 grid_y limit
    g = qgraph.Topology.from_edges(
        torch.tensor([0], device="cuda"),
        torch.tensor([0], device="cuda"),
        num_src=1,
        num_dst=1,
    )
    w = torch.ones((1, 1), device="cuda")
    x = torch.ones((1, 65536, 1), device="cuda")
    out_spmm = qgraph.spmm(w, x, g)
    assert out_spmm.shape == (1, 65536, 1) and out_spmm[0, -1, 0].item() == 1.0

    a = torch.ones((1, 131072), device="cuda")
    b = torch.ones((1, 131072), device="cuda")
    out_sddmm = qgraph.sddmm(a, b, g, num_heads=65536)
    assert out_sddmm.shape == (1, 65536) and out_sddmm[0, -1].item() == 2.0


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires CUDA and Triton")
def test_gpu_triton_1d_fallback_parity_and_grid_x_guard(monkeypatch):
    from qqtools.plugins.qgraph.cuda.triton import _edge_node, _sddmm, _segment, _softmax, _spmm

    torch.manual_seed(123)
    # Ensure early rows (0..3) are empty while later rows have edges so CTA wave-0 empty rows
    # cannot accidentally abort later waves inside Grid-Stride Loops.
    src = torch.randint(0, 19, (97,), device="cuda", dtype=torch.int64)
    dst = torch.randint(4, 17, (97,), device="cuda", dtype=torch.int64)
    g = qgraph.Topology.from_edges(src, dst, num_src=19, num_dst=17)

    # Inputs covering every 2D/3D -> 1D fallback dispatch branch (including unaligned channels)
    x_k1 = torch.randn(19, 16, 131, device="cuda")
    w_k1 = torch.randn(97, 131, device="cuda")
    a_k1 = torch.randn(17, 16, 131, device="cuda")

    x_k4 = torch.randn(19, 6, 132, device="cuda")
    w_k4 = torch.randn(97, 33, device="cuda")
    a_k4 = torch.randn(17, 6, 132, device="cuda")

    x_e48 = torch.randn(19, 20, 99, device="cuda")
    a_e48 = torch.randn(17, 20, 99, device="cuda")

    ef = torch.randn(97, 300, device="cuda")
    nf = torch.randn(17, 300, device="cuda")

    basis = torch.randn(97, 16, device="cuda")
    n_sh = torch.randn(17, 16, 70, device="cuda")
    grad_ed = torch.randn(97, 4, 70, device="cuda")
    groups = (1, 3, 5, 7)

    sm_logits = torch.randn(97, 131, device="cuda")
    sm_w = torch.rand(97, 131, device="cuda") + 0.1
    sm_sink = torch.randn(131, device="cuda")
    sm_gout = torch.randn(97, 131, device="cuda")

    # Reference outputs via hardware 2D/3D grid paths
    ref = {
        "spmm_k1": qgraph.spmm(w_k1, x_k1, g),
        "spmm_k1_t": _spmm.spmm_transpose_triton_forward(w_k1, a_k1, g.col_dst, g.col_edge, g.col_ptr),
        "spmm_k4": qgraph.spmm(w_k4, x_k4, g),
        "spmm_k4_t": _spmm.spmm_transpose_triton_forward(w_k4, a_k4, g.col_dst, g.col_edge, g.col_ptr),
        "sddmm_pin": qgraph.sddmm(a_k1, x_k1, g, num_heads=131),
        "sddmm_edge_k1": qgraph.sddmm(a_e48, x_e48, g, num_heads=99),
        "sddmm_gen": qgraph.sddmm(a_k4, x_k4, g, num_heads=33),
        "seg_sum": qgraph.segment_sum(ef, g),
        "seg_gather": _segment.segment_gather_triton_forward(nf, g.edge_dst),
        "ed_dst": qgraph.edge_node_dot(basis, n_sh, g, groups=groups, side="dst"),
        "ed_src": qgraph.edge_node_dot(basis, x_k1[:, :, :70].contiguous(), g, groups=groups, side="src"),
        "sm_std": qgraph.segment_softmax(sm_logits, g),
        "sm_w": qgraph.segment_softmax(sm_logits, g, edge_weight=sm_w, sink_logit=sm_sink),
    }
    sm_req = sm_logits.detach().clone().requires_grad_(True)
    ref["sm_std_bwd"] = torch.autograd.grad(qgraph.segment_softmax(sm_req, g), sm_req, sm_gout)[0]
    n_sh_req = n_sh.detach().clone().requires_grad_(True)
    basis_req = basis.detach().clone().requires_grad_(True)
    ref["ed_dst_grad_node"], ref["ed_dst_grad_basis"] = torch.autograd.grad(
        qgraph.edge_node_dot(basis_req, n_sh_req, g, groups=groups, side="dst"),
        (n_sh_req, basis_req),
        grad_ed,
    )
    x_src_req = x_k1[:, :, :70].detach().clone().contiguous().requires_grad_(True)
    ref["ed_src_grad_node"] = torch.autograd.grad(
        qgraph.edge_node_dot(basis, x_src_req, g, groups=groups, side="src"), x_src_req, grad_ed
    )[0]
    sing_basis = torch.randn(97, 4, device="cuda")
    sing_node = torch.randn(17, 4, 70, device="cuda", requires_grad=True)
    ref["ed_sing_grad_node"] = torch.autograd.grad(
        qgraph.edge_node_dot(sing_basis, sing_node, g, groups=(1, 1, 1, 1), side="dst"), sing_node, grad_ed
    )[0]

    # Force every 1D fallback AND multi-wave Grid-Stride Loop (_CUDA_MAX_GRID_1D = 7)
    for mod in (_spmm, _sddmm, _segment, _edge_node, _softmax):
        assert mod._grid_1d(1 << 35) == (65535,)
        monkeypatch.setattr(mod, "_CUDA_MAX_GRID_YZ", 1)
        monkeypatch.setattr(mod, "_CUDA_MAX_GRID_1D", 7)

    got = {
        "spmm_k1": qgraph.spmm(w_k1, x_k1, g),
        "spmm_k1_t": _spmm.spmm_transpose_triton_forward(w_k1, a_k1, g.col_dst, g.col_edge, g.col_ptr),
        "spmm_k4": qgraph.spmm(w_k4, x_k4, g),
        "spmm_k4_t": _spmm.spmm_transpose_triton_forward(w_k4, a_k4, g.col_dst, g.col_edge, g.col_ptr),
        "sddmm_pin": qgraph.sddmm(a_k1, x_k1, g, num_heads=131),
        "sddmm_edge_k1": qgraph.sddmm(a_e48, x_e48, g, num_heads=99),
        "sddmm_gen": qgraph.sddmm(a_k4, x_k4, g, num_heads=33),
        "seg_sum": qgraph.segment_sum(ef, g),
        "seg_gather": _segment.segment_gather_triton_forward(nf, g.edge_dst),
        "ed_dst": qgraph.edge_node_dot(basis, n_sh, g, groups=groups, side="dst"),
        "ed_src": qgraph.edge_node_dot(basis, x_k1[:, :, :70].contiguous(), g, groups=groups, side="src"),
        "sm_std": qgraph.segment_softmax(sm_logits, g),
        "sm_w": qgraph.segment_softmax(sm_logits, g, edge_weight=sm_w, sink_logit=sm_sink),
    }
    sm_fb = sm_logits.detach().clone().requires_grad_(True)
    got["sm_std_bwd"] = torch.autograd.grad(qgraph.segment_softmax(sm_fb, g), sm_fb, sm_gout)[0]
    n_sh_fb = n_sh.detach().clone().requires_grad_(True)
    basis_fb = basis.detach().clone().requires_grad_(True)
    got["ed_dst_grad_node"], got["ed_dst_grad_basis"] = torch.autograd.grad(
        qgraph.edge_node_dot(basis_fb, n_sh_fb, g, groups=groups, side="dst"),
        (n_sh_fb, basis_fb),
        grad_ed,
    )
    x_src_fb = x_k1[:, :, :70].detach().clone().contiguous().requires_grad_(True)
    got["ed_src_grad_node"] = torch.autograd.grad(
        qgraph.edge_node_dot(basis, x_src_fb, g, groups=groups, side="src"), x_src_fb, grad_ed
    )[0]
    sing_node_fb = sing_node.detach().clone().requires_grad_(True)
    got["ed_sing_grad_node"] = torch.autograd.grad(
        qgraph.edge_node_dot(sing_basis, sing_node_fb, g, groups=(1, 1, 1, 1), side="dst"), sing_node_fb, grad_ed
    )[0]

    for key in ref:
        torch.testing.assert_close(got[key], ref[key], rtol=1e-5, atol=1e-5, msg=f"1D Grid-Stride mismatch on {key}")
