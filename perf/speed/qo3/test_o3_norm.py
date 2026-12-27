"""Operator tests for ``qqtools.o3.nn.norm`` (``JointNorm``, ``SeparableNorm``, ``DegreeNorm``, ``DegreeMagnitude``)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from qqtools import o3 as qo3
from qqtools.o3 import nn as qnn
from qqtools.o3 import rotations
from qqtools.o3.nn import functional as qF


def _rotate_cl(irreps: qo3.Irreps, R: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    parts = []
    offset = 0
    for _, ir in irreps:
        D = ir.D(R)
        parts.append(torch.einsum("...ij,...jc->...ic", D, x[..., offset : offset + ir.dim, :]))
        offset += ir.dim
    return torch.cat(parts, dim=-2)


def _reference_norm(
    x: torch.Tensor,
    *,
    kind: str,
    lmax: int,
    degree_balance: bool,
    center: bool,
    scalar_floor: float,
    eps: float,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Explicit degree-by-degree reference implementation."""
    x_parts = []
    for l in range(lmax + 1):
        xl = x[..., l * l : (l + 1) * (l + 1), :]
        if l == 0 and center:
            xl = xl - xl.mean(dim=-1, keepdim=True)
        x_parts.append(xl)

    m = [xl.square().mean(dim=-2, keepdim=True).mean(dim=-1, keepdim=True) for xl in x_parts]

    outs = []
    if kind == "joint" or lmax == 0:
        if degree_balance:
            m_all = sum(m) / (lmax + 1)
        else:
            m_all = sum((2 * l + 1) * m[l] for l in range(lmax + 1)) / ((lmax + 1) ** 2)
        for l in range(lmax + 1):
            y = x_parts[l] / torch.sqrt(m_all + eps)
            if weight is not None:
                y = y * weight[l : l + 1]
            if l == 0 and bias is not None:
                y = y + bias
            outs.append(y)
    elif kind == "separable":
        y0 = x_parts[0] / torch.sqrt(m[0] + eps)
        if weight is not None:
            y0 = y0 * weight[0:1]
        if bias is not None:
            y0 = y0 + bias
        outs.append(y0)
        if degree_balance:
            m_high = sum(m[1:]) / lmax
        else:
            m_high = sum((2 * l + 1) * m[l] for l in range(1, lmax + 1)) / ((lmax + 1) ** 2 - 1)
        denom_high = m_high + scalar_floor * m[0] + eps
        for l in range(1, lmax + 1):
            y = x_parts[l] / torch.sqrt(denom_high)
            if weight is not None:
                y = y * weight[l : l + 1]
            outs.append(y)
    elif kind == "degree":
        for l in range(lmax + 1):
            denom = m[0] + eps if l == 0 else m[l] + scalar_floor * m[0] + eps
            y = x_parts[l] / torch.sqrt(denom)
            if weight is not None:
                y = y * weight[l : l + 1]
            if l == 0 and bias is not None:
                y = y + bias
            outs.append(y)
    else:
        raise ValueError(kind)

    return torch.cat(outs, dim=-2)


def _make_norm(
    kind: str, C: int, *, lmax: int, degree_balance: bool, center: bool, bias: bool, scalar_floor: float, **kw
):
    if kind == "joint":
        return qnn.JointNorm(C, lmax=lmax, center=center, degree_balance=degree_balance, bias=bias, **kw)
    if kind == "separable":
        return qnn.SeparableNorm(
            C, lmax=lmax, center=center, degree_balance=degree_balance, scalar_floor=scalar_floor, bias=bias, **kw
        )
    if kind == "degree":
        return qnn.DegreeNorm(C, lmax=lmax, center=center, scalar_floor=scalar_floor, bias=bias, **kw)
    raise ValueError(kind)


def test_degree_magnitude_invariance_and_semantics():
    torch.manual_seed(0)
    for lmax in (0, 1, 2, 3, 4):
        R_so3 = rotations.random_rotation(4, dtype=torch.float64)
        R_o3 = -R_so3
        ir = qo3.Irreps.from_lmax(lmax, parity="polar")
        x = torch.randn(4, (lmax + 1) ** 2, 6, dtype=torch.float64)

        for reduction in ("l2", "rms"):
            for signed_scalar in (False, True):
                mod = qnn.DegreeMagnitude(lmax, reduction=reduction, eps=1e-6, signed_scalar=signed_scalar)
                mod_dyn = qnn.DegreeMagnitude(reduction=reduction, eps=1e-6, signed_scalar=signed_scalar)
                y = mod(x)
                assert y.shape == (4, lmax + 1, 6)
                assert torch.equal(y, mod_dyn(x))
                assert torch.equal(
                    y, qF.degree_magnitude(x, reduction=reduction, eps=1e-6, signed_scalar=signed_scalar)
                )

                for R in (R_so3, R_o3):
                    y_rot = mod(_rotate_cl(ir, R, x))
                    assert torch.allclose(y_rot, y, rtol=0.0, atol=1e-12)

                # Independent formula verification for every degree l = 0..lmax
                for l in range(lmax + 1):
                    xl = x[:, l * l : (l + 1) * (l + 1), :]
                    if l == 0 and signed_scalar:
                        expected_l = xl[:, 0, :]
                    else:
                        sq = xl.square().sum(dim=-2)
                        if reduction == "rms":
                            sq = sq / (2 * l + 1)
                        expected_l = torch.sqrt(sq + 1e-6)
                    assert (y[:, l, :] - expected_l).abs().max().item() < 1e-13


@pytest.mark.parametrize("lmax", [0, 1, 2, 3, 4])
@pytest.mark.parametrize(
    ("kind", "degree_balance", "center", "bias", "scalar_floor"),
    [
        ("joint", True, True, True, 0.0),
        ("joint", False, True, False, 0.0),
        ("joint", True, False, True, 0.0),
        ("joint", True, False, False, 0.0),
        ("separable", True, True, True, 0.0),
        ("separable", False, True, False, 0.0),
        ("separable", True, False, True, 0.04),
        ("separable", False, False, False, 0.04),
        ("degree", True, True, True, 0.0),
        ("degree", True, True, False, 0.0),
        ("degree", True, False, False, 0.0),
        ("degree", True, False, True, 0.04),
    ],
)
def test_norms_o3_equivariance_and_reference_parity(
    lmax: int,
    kind: str,
    degree_balance: bool,
    center: bool,
    bias: bool,
    scalar_floor: float,
):
    torch.manual_seed(10 + lmax)
    C = 8
    effective_floor = 0.0 if lmax == 0 else scalar_floor
    R_so3 = rotations.random_rotation(3, dtype=torch.float64)
    R_o3 = -R_so3
    ir = qo3.Irreps.from_lmax(lmax, parity="polar")
    x = torch.randn(3, (lmax + 1) ** 2, C, dtype=torch.float64)

    mod = _make_norm(
        kind,
        C,
        lmax=lmax,
        degree_balance=degree_balance,
        center=center,
        bias=bias,
        scalar_floor=effective_floor,
        eps=1e-5,
        affine=True,
        dtype=torch.float64,
    )
    assert (mod.bias is not None) is bias
    with torch.no_grad():
        mod.weight.uniform_(0.5, 1.5)
        if mod.bias is not None:
            mod.bias.uniform_(-0.5, 0.5)

    y = mod(x)
    y_ref = _reference_norm(
        x,
        kind=kind,
        lmax=lmax,
        degree_balance=degree_balance,
        center=center,
        scalar_floor=effective_floor,
        eps=1e-5,
        weight=mod.weight,
        bias=mod.bias,
    )
    assert (y - y_ref).abs().max().item() < 1e-13

    for R in (R_so3, R_o3):
        y_rot = _rotate_cl(ir, R, y)
        y_from_rot = mod(_rotate_cl(ir, R, x))
        assert torch.allclose(y_rot, y_from_rot, rtol=0.0, atol=1e-12)


def test_canonical_variants_parity_and_layernorm_identity():
    torch.manual_seed(42)
    N, C, lmax = 5, 16, 3
    x = torch.randn(N, (lmax + 1) ** 2, C, dtype=torch.float64)

    # 1. JointNorm (E2Former EquivariantRMSNormArraySphericalHarmonicsV2_BL)
    joint = qnn.JointNorm(C, lmax=lmax, center=True, degree_balance=True, eps=1e-5, dtype=torch.float64)
    with torch.no_grad():
        joint.weight.normal_(mean=1.0, std=0.2)
        joint.bias.normal_(mean=0.0, std=0.2)
    y_joint = joint(x)
    ref_joint = _reference_norm(
        x,
        kind="joint",
        lmax=lmax,
        degree_balance=True,
        center=True,
        scalar_floor=0.0,
        eps=1e-5,
        weight=joint.weight,
        bias=joint.bias,
    )
    assert (y_joint - ref_joint).abs().max().item() < 1e-13

    # 2. SeparableNorm (E2Former EquivariantLayerNormArraySphericalHarmonics)
    sep = qnn.SeparableNorm(C, lmax=lmax, center=True, degree_balance=True, eps=1e-5, dtype=torch.float64)
    with torch.no_grad():
        sep.weight.normal_(mean=1.0, std=0.2)
        sep.bias.normal_(mean=0.0, std=0.2)
    y_sep = sep(x)
    expected_scalar = F.layer_norm(x[:, 0, :], (C,), sep.weight[0], sep.bias, eps=1e-5)
    assert (y_sep[:, 0, :] - expected_scalar).abs().max().item() < 1e-13

    # 3. DegreeNorm (damped degree RMS with center=False, bias=False and bias=True)
    damped = qnn.DegreeNorm(C, lmax=lmax, center=False, bias=False, scalar_floor=0.04, eps=1e-6, dtype=torch.float64)
    assert damped.bias is None
    with torch.no_grad():
        damped.weight.normal_(mean=1.0, std=0.2)
    y_damped = damped(x)
    ref_damped = _reference_norm(
        x,
        kind="degree",
        lmax=lmax,
        degree_balance=True,
        center=False,
        scalar_floor=0.04,
        eps=1e-6,
        weight=damped.weight,
        bias=None,
    )
    assert (y_damped - ref_damped).abs().max().item() < 1e-13

    damped_biased = qnn.DegreeNorm(
        C, lmax=lmax, center=False, bias=True, scalar_floor=0.04, eps=1e-6, dtype=torch.float64
    )
    assert damped_biased.bias is not None
    with torch.no_grad():
        damped_biased.weight.copy_(damped.weight)
        damped_biased.bias.normal_(mean=0.0, std=0.2)
    y_db = damped_biased(x)
    ref_db = _reference_norm(
        x,
        kind="degree",
        lmax=lmax,
        degree_balance=True,
        center=False,
        scalar_floor=0.04,
        eps=1e-6,
        weight=damped_biased.weight,
        bias=damped_biased.bias,
    )
    assert (y_db - ref_db).abs().max().item() < 1e-13

    # 4. Precision preserved after default fp32 init -> .double()
    promoted = qnn.JointNorm(C, lmax=lmax).double()
    with torch.no_grad():
        promoted.weight.copy_(joint.weight)
        promoted.bias.copy_(joint.bias)
    assert (promoted(x) - y_joint).abs().max().item() < 1e-13


@pytest.mark.parametrize("cls", [qnn.JointNorm, qnn.SeparableNorm, qnn.DegreeNorm])
def test_lmax0_defaults_match_layernorm(cls):
    torch.manual_seed(2026)
    x = torch.randn(5, 1, 8, dtype=torch.float64)

    # Default parameters (weight=1, bias=0, eps=1e-5)
    mod = cls(8, lmax=0).double()
    expected_default = F.layer_norm(x, (8,), eps=1e-5)
    assert (mod(x) - expected_default).abs().max().item() < 1e-13

    # Random affine weight and bias
    with torch.no_grad():
        mod.weight.normal_(mean=1.0, std=0.3)
        mod.bias.normal_(mean=0.0, std=0.3)
    expected_affine = F.layer_norm(x, (8,), mod.weight[0], mod.bias, eps=1e-5)
    assert (mod(x) - expected_affine).abs().max().item() < 1e-13


def test_zero_input_gradcheck_and_gradgradcheck():
    torch.manual_seed(7)
    C, lmax = 3, 2
    mag = (lmax + 1) ** 2

    x_zero = torch.zeros(2, mag, C, dtype=torch.float64, requires_grad=True)
    x_high_zero = torch.zeros(2, mag, C, dtype=torch.float64)
    x_high_zero[:, 0, :] = torch.randn(2, C, dtype=torch.float64)
    x_high_zero.requires_grad_(True)

    # DegreeMagnitude gradcheck & gradgradcheck
    for reduction in ("l2", "rms"):
        for signed_scalar in (False, True):
            fn = lambda t, r=reduction, s=signed_scalar: qF.degree_magnitude(t, reduction=r, eps=1e-4, signed_scalar=s)
            for inp in (x_zero, x_high_zero):
                assert torch.autograd.gradcheck(fn, (inp,), eps=1e-6, atol=1e-4)
                assert torch.autograd.gradgradcheck(fn, (inp,), eps=1e-6, atol=1e-4)
                out = fn(inp)
                (g1,) = torch.autograd.grad(out.pow(2).sum(), inp, create_graph=True)
                (g2,) = torch.autograd.grad(g1.sum(), inp)
                assert torch.isfinite(g1).all() and torch.isfinite(g2).all()

    # JointNorm, SeparableNorm, DegreeNorm gradcheck & gradgradcheck
    mods = [
        qnn.JointNorm(C, lmax=lmax, center=True, bias=True, eps=1e-3, dtype=torch.float64),
        qnn.SeparableNorm(C, lmax=lmax, center=True, bias=False, eps=1e-3, dtype=torch.float64),
        qnn.DegreeNorm(C, lmax=lmax, center=False, bias=True, scalar_floor=0.04, eps=1e-3, dtype=torch.float64),
    ]
    for mod in mods:
        for inp in (x_zero, x_high_zero):
            assert torch.autograd.gradcheck(mod, (inp,), eps=1e-6, atol=1e-4)
            assert torch.autograd.gradgradcheck(mod, (inp,), eps=1e-6, atol=1e-4)
            out = mod(inp)
            (g1,) = torch.autograd.grad(out.pow(2).sum(), inp, create_graph=True)
            (g2,) = torch.autograd.grad(g1.sum(), inp)
            assert torch.isfinite(g1).all() and torch.isfinite(g2).all()


def test_high_symmetry_crystal_site_perturbation_gain():
    """Verify O_h vanishing l=1,2,3 sites: JointNorm has O(1) gain vs SeparableNorm O(eps^-1/2) blowup."""
    torch.manual_seed(99)
    C, lmax, eps = 16, 3, 1e-6
    x = torch.zeros(4, (lmax + 1) ** 2, C, dtype=torch.float64)
    x[:, 0, :] = torch.randn(4, C, dtype=torch.float64)
    delta = 1e-6
    x[:, 1:, :] = delta * torch.randn(4, (lmax + 1) ** 2 - 1, C, dtype=torch.float64)

    joint = qnn.JointNorm(C, lmax=lmax, eps=eps, affine=False, dtype=torch.float64)
    sep = qnn.SeparableNorm(C, lmax=lmax, eps=eps, affine=False, dtype=torch.float64)
    damped = qnn.DegreeNorm(C, lmax=lmax, scalar_floor=0.04, eps=eps, affine=False, dtype=torch.float64)

    in_high_norm = x[:, 1:, :].norm()
    gain_joint = (joint(x)[:, 1:, :].norm() / in_high_norm).item()
    gain_sep = (sep(x)[:, 1:, :].norm() / in_high_norm).item()
    gain_damped = (damped(x)[:, 1:, :].norm() / in_high_norm).item()

    assert 0.5 < gain_joint < 5.0
    assert 0.5 < gain_damped < 20.0
    assert gain_sep > 0.5 / math.sqrt(eps)


def test_validation_and_edge_shapes():
    with pytest.raises(ValueError, match="num_channels"):
        qnn.JointNorm(0, lmax=2)
    with pytest.raises(ValueError, match="lmax"):
        qnn.JointNorm(8, lmax=-1)
    with pytest.raises(ValueError, match="scalar_floor must be 0.0 when lmax=0"):
        qnn.SeparableNorm(8, lmax=0, scalar_floor=0.04)
    with pytest.raises(ValueError, match="scalar_floor must be 0.0 when lmax=0"):
        qnn.DegreeNorm(8, lmax=0, scalar_floor=0.04)
    with pytest.raises(ValueError, match="bias"):
        qnn.JointNorm(8, lmax=2, bias=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="eps"):
        qnn.JointNorm(8, lmax=2, eps=0.0)
    with pytest.raises(ValueError, match="eps"):
        qnn.DegreeMagnitude(eps=0.0)
    with pytest.raises(ValueError, match="reduction"):
        qnn.DegreeMagnitude(reduction="l1")  # type: ignore[arg-type]

    # Aligned with nn.LayerNorm: affine=False leaves weight=None, bias=None even when bias=True
    for cls in (qnn.JointNorm, qnn.SeparableNorm, qnn.DegreeNorm):
        for b in (True, False):
            no_aff = cls(8, lmax=2, affine=False, bias=b)
            assert no_aff.weight is None and no_aff.bias is None

    # extra_repr reflects each class's exact parameters
    assert "degree_balance=True" in qnn.JointNorm(8, lmax=2).extra_repr()
    assert "scalar_floor=0.04" in qnn.SeparableNorm(8, lmax=2, scalar_floor=0.04).extra_repr()
    r_deg = qnn.DegreeNorm(8, lmax=2, center=False, bias=False).extra_repr()
    assert "center=False" in r_deg and "bias=False" in r_deg and "degree_balance" not in r_deg

    # Arbitrary leading dims and empty batch
    mod = qnn.DegreeNorm(8, lmax=2, affine=False)
    dmag = qnn.DegreeMagnitude(2)
    for shape in [(9, 8), (0, 9, 8), (2, 3, 9, 8)]:
        t = torch.randn(shape)
        assert mod(t).shape == shape
        assert dmag(t).shape == (*shape[:-2], 3, 8)

    with pytest.raises(ValueError, match="Expected input shape"):
        mod(torch.randn(4, 16, 8))
    with pytest.raises(ValueError, match="magnetic dimension"):
        dmag(torch.randn(4, 16, 8))

    # Explicit lmax > 31 works without hitting _infer_lmax limit
    dmag_hi = qnn.DegreeMagnitude(32)
    out_hi = dmag_hi(torch.ones(1089, 2))
    assert out_hi.shape == (33, 2)

    # Sub-minimum eps rejected at init time (zero runtime overhead in forward)
    with pytest.raises(ValueError, match="eps"):
        qnn.DegreeMagnitude(1, eps=1e-30)
    with pytest.raises(ValueError, match="eps"):
        qnn.JointNorm(2, lmax=1, eps=1e-30)

    # Meta-device shape-only execution works across all norm classes and DegreeMagnitude
    for cls in (qnn.JointNorm, qnn.SeparableNorm, qnn.DegreeNorm):
        meta_mod = cls(4, lmax=2, device="meta")
        meta_out = meta_mod(torch.empty(3, 9, 4, device="meta"))
        assert meta_out.device.type == "meta" and meta_out.shape == (3, 9, 4)
    meta_dm = qnn.DegreeMagnitude(2)
    meta_dm_out = meta_dm(torch.empty(3, 9, 4, device="meta"))
    assert meta_dm_out.device.type == "meta" and meta_dm_out.shape == (3, 3, 4)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_amp_and_dtype_finiteness(dtype: torch.dtype):
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    C, lmax = 16, 3
    x = torch.randn(6, (lmax + 1) ** 2, C, device=device, dtype=dtype, requires_grad=True)

    for cls in (qnn.JointNorm, qnn.SeparableNorm, qnn.DegreeNorm):
        mod = cls(C, lmax=lmax, device=device, dtype=dtype)
        y = mod(x)
        assert y.dtype == dtype
        assert torch.isfinite(y).all()
        loss = y.float().square().sum()
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        x.grad = None

    dm = qnn.DegreeMagnitude(lmax)
    yd = dm(x)
    assert yd.dtype == dtype
    assert torch.isfinite(yd).all()
    yd.float().square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
def test_autocast_large_input_fp32_accumulation(amp_dtype: torch.dtype):
    """Verify FP32 accumulation stays finite under active autocast even when x^2 > FP16 max (65504)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and amp_dtype == torch.float16:
        try:
            with torch.amp.autocast("cpu", dtype=torch.float16):
                pass
        except RuntimeError:
            pytest.skip("CPU float16 autocast unsupported on this build")

    x_base = torch.full((2, 4, 2), 300.0, device=device, dtype=amp_dtype)
    x_base[:, 0, 0] = 1.0
    x_base[:, 0, 1] = -1.0

    for cls in (qnn.JointNorm, qnn.SeparableNorm, qnn.DegreeNorm):
        x = x_base.clone().requires_grad_(True)
        mod = cls(2, lmax=1, affine=False, device=device)
        with torch.amp.autocast(device.type, dtype=amp_dtype):
            y = mod(x)
        assert y.dtype == amp_dtype
        assert torch.isfinite(y).all()
        y.float().square().sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

    x = x_base.clone().requires_grad_(True)
    dm = qnn.DegreeMagnitude(1)
    with torch.amp.autocast(device.type, dtype=amp_dtype):
        yd = dm(x)
    assert yd.dtype == amp_dtype
    assert torch.isfinite(yd).all()
    yd.float().square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_torch_compile_dynamic_zero_graph_breaks_and_recompiles():
    if not hasattr(torch, "compile"):
        pytest.skip("torch.compile unavailable")

    torch._dynamo.reset()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    C, lmax = 16, 3

    for cls in (qnn.JointNorm, qnn.SeparableNorm, qnn.DegreeNorm):
        torch._dynamo.reset()
        mod = cls(C, lmax=lmax, device=device)
        explain_x = torch.randn(5, (lmax + 1) ** 2, C, device=device)
        explanation = torch._dynamo.explain(mod)(explain_x)
        assert explanation.graph_break_count == 0

        torch._dynamo.reset()
        counters = torch._dynamo.utils.counters
        before_graphs = counters["stats"]["unique_graphs"]
        compiled = torch.compile(mod, dynamic=True)
        for n in (4, 11, 23):
            inp = torch.randn(n, (lmax + 1) ** 2, C, device=device, requires_grad=True)
            out = compiled(inp)
            out.square().sum().backward()
            assert torch.allclose(out.detach(), mod(inp.detach()), atol=1e-5, rtol=1e-5)
        assert counters["stats"]["unique_graphs"] - before_graphs == 1

    torch._dynamo.reset()
    dmag = qnn.DegreeMagnitude(lmax)
    explanation = torch._dynamo.explain(dmag)(torch.randn(5, (lmax + 1) ** 2, C, device=device))
    assert explanation.graph_break_count == 0

    torch._dynamo.reset()
    counters = torch._dynamo.utils.counters
    before_graphs = counters["stats"]["unique_graphs"]
    dmag_compiled = torch.compile(dmag, dynamic=True)
    for n in (4, 11, 23):
        inp = torch.randn(n, (lmax + 1) ** 2, C, device=device, requires_grad=True)
        out = dmag_compiled(inp)
        out.square().sum().backward()
        assert torch.allclose(out.detach(), dmag(inp.detach()), atol=1e-5, rtol=1e-5)
    assert counters["stats"]["unique_graphs"] - before_graphs == 1
