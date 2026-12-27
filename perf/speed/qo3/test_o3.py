"""Operator tests for ``qqtools.o3`` core math primitives and neural operators."""

from __future__ import annotations

import math

import pytest
import torch

from qqtools import o3 as qo3
from qqtools.o3 import layout, rotations, s2grid
from qqtools.o3 import nn as qnn
from qqtools.o3.nn import functional as qF


def _rotate_cl(irreps: qo3.Irreps, R: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    parts = []
    offset = 0
    for _, ir in irreps:
        D = ir.D(R)
        parts.append(torch.einsum("...ij,...jc->...ic", D, x[..., offset : offset + ir.dim, :]))
        offset += ir.dim
    return torch.cat(parts, dim=-2)


def test_irreps_from_lmax_parities():
    assert str(qo3.Irreps.from_lmax(3, parity="polar")) == "1x0e+1x1o+1x2e+1x3o"
    assert str(qo3.Irreps.from_lmax(3, parity="even")) == "1x0e+1x1e+1x2e+1x3e"
    assert str(qo3.Irreps.from_lmax(3, parity="axial")) == "1x0o+1x1e+1x2o+1x3e"
    assert str(qo3.Irreps.from_lmax(2, channels=4, parity="polar")) == "4x0e+4x1o+4x2e"
    assert str(qo3.Irreps.from_degrees([0, 2, 3], channels=4, parity="polar")) == "4x0e+4x2e+4x3o"
    assert str(qo3.Irreps.from_degrees([1, 2], parity="even")) == "1x1e+1x2e"
    assert str(qo3.Irreps.from_degrees([0, 1, 2], parity="axial")) == "1x0o+1x1e+1x2o"
    with pytest.raises(ValueError, match="Unknown parity"):
        qo3.Irreps.from_lmax(2, parity="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="nonnegative integer degrees"):
        qo3.Irreps.from_degrees([-1, 0])


def test_irreps_sort_odd_before_even_within_each_degree():
    assert qo3.Irrep("1o") < qo3.Irrep("1e")
    assert qo3.Irrep("1e") > qo3.Irrep("1o")
    result = qo3.Irreps("2e+1o+2o+1e").sort()
    assert result.irreps == qo3.Irreps("1o+1e+2o+2e")
    assert result.indices == (1, 3, 2, 0)
    assert result.inverse == (3, 0, 2, 1)


def test_irrep_product_and_o3_representation():
    torch.manual_seed(0)
    assert qo3.Irrep("1o") * qo3.Irrep("1o") == (qo3.Irrep("0e"), qo3.Irrep("1e"), qo3.Irrep("2e"))
    assert qo3.Irrep("1o") * qo3.Irrep("1e") == (qo3.Irrep("0o"), qo3.Irrep("1o"), qo3.Irrep("2o"))

    R = rotations.random_rotation(4, dtype=torch.float64)
    a, b, g = rotations.matrix_to_yxy(R)
    ir = qo3.Irreps("2x0e+1x1o+1x2e")
    assert torch.allclose(ir.D(R), ir.D_yxy(a, b, g), atol=1e-12)

    inv = torch.ones(4, dtype=torch.long)
    assert torch.allclose(ir.D(-R), ir.D_yxy(a, b, g, inversion=inv), atol=1e-12)


def test_wigner_d_homomorphism_and_3j_6j():
    torch.manual_seed(1)
    R1 = rotations.random_rotation(6, dtype=torch.float64)
    R2 = rotations.random_rotation(6, dtype=torch.float64)
    a1, b1, g1 = rotations.matrix_to_yxy(R1)

    assert torch.allclose(qo3.wigner_D(1, R1), R1, atol=1e-13)
    for l in range(5):
        D1 = qo3.wigner_D(l, R1)
        D2 = qo3.wigner_D(l, R2)
        D12 = qo3.wigner_D(l, R1 @ R2)
        assert torch.allclose(D1, qo3.wigner_D_yxy(l, a1, b1, g1), atol=1e-12)
        assert torch.allclose(D12, D1 @ D2, atol=1e-12)

    C = qo3.wigner_3j(1, 1, 2, dtype=torch.float64)
    assert math.isclose(float(torch.linalg.norm(C)), 1.0, rel_tol=1e-13, abs_tol=1e-13)
    D1, D2 = qo3.wigner_D(1, R1[:2]), qo3.wigner_D(2, R1[:2])
    C_rot = torch.einsum("ijk,bpi,bqj,brk->bpqr", C, D1, D1, D2)
    assert torch.allclose(C_rot, C.unsqueeze(0), atol=1e-12)

    assert math.isclose(qo3.wigner_6j(1, 1, 1, 1, 1, 1), 1.0 / 6.0, abs_tol=1e-15)
    assert math.isclose(qo3.wigner_6j(1, 2, 3, 3, 2, 1), math.sqrt(14.0) / 35.0, abs_tol=1e-15)
    assert qo3.wigner_6j(1, 1, 5, 1, 1, 1) == 0.0


def test_rotations_and_align_to_y():
    torch.manual_seed(2)
    v = torch.tensor(
        [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 2.0, 3.0], [0.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    R = rotations.align_to_y(v)
    eye = torch.eye(3, dtype=torch.float64)
    assert torch.allclose(R @ R.transpose(-1, -2), eye.expand_as(R), atol=1e-13)
    assert torch.allclose(torch.det(R), torch.ones(4, dtype=torch.float64), atol=1e-13)
    assert torch.allclose(R[-1], eye, atol=1e-15)

    u = torch.nn.functional.normalize(v[:3], dim=-1)
    aligned = torch.einsum("bij,bj->bi", R[:3], u)
    expected = torch.tensor([[0.0, 1.0, 0.0]] * 3, dtype=torch.float64)
    assert torch.allclose(aligned, expected, atol=1e-13)


def test_solid_harmonics_api_and_equivariance():
    torch.manual_seed(3)
    x = torch.randn(5, 3, dtype=torch.float64)
    Y_full = qo3.solid_harmonics(x, 3, scaling="unit_rms")
    Y_deg = qo3.solid_harmonics(x, degrees=[0, 1, 2, 3], scaling="unit_rms")
    assert torch.allclose(Y_full, Y_deg, atol=1e-14)
    assert torch.allclose(qo3.solid_harmonics(x, degrees=[2], scaling="unit_rms"), Y_full[:, 4:9], atol=1e-14)

    with pytest.raises(ValueError, match="exactly one"):
        qo3.solid_harmonics(x)
    with pytest.raises(ValueError, match="exactly one"):
        qo3.solid_harmonics(x, 2, degrees=[0, 1, 2])

    # Homogeneous radial scaling: Y_l(c * x) = c^l * Y_l(x)
    c = 1.7
    Y_scaled = qo3.solid_harmonics(c * x, 3, scaling="unit_rms")
    for l, sl in enumerate(layout.degree_slices(3)):
        assert torch.allclose(Y_scaled[:, sl], (c**l) * Y_full[:, sl], atol=1e-12)

    # O(3) equivariance with improper rotation
    R = -rotations.random_rotation(5, dtype=torch.float64)
    Y_Rx = qo3.solid_harmonics(torch.einsum("bij,bj->bi", R, x), 3, scaling="unit_rms")
    D_Y = _rotate_cl(qo3.Irreps.from_lmax(3, parity="polar"), R, Y_full.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(Y_Rx, D_Y, atol=1e-12)


def test_s2grid_bandwidth_validation_and_rescale_modes():
    torch.manual_seed(4)
    # Regression test: undersampled n_alpha must raise ValueError rather than silently corrupting roundtrip
    with pytest.raises(ValueError, match="n_alpha"):
        s2grid.transform_matrices(2, (6, 3))

    # With mmax=1, n_alpha=3 is exact on the retained 7-component subspace
    synth, analy = s2grid.transform_matrices(2, (6, 3), mmax=1, dtype=torch.float64)
    assert synth.shape == (6, 3, 7)
    gram = analy.flatten(0, 1).T @ synth.flatten(0, 1)
    assert torch.allclose(gram, torch.eye(7, dtype=torch.float64), atol=1e-13)

    # S2Grid default resolution and three explicit rescale semantics
    g_none = qnn.S2Grid(2, mmax=1, dtype=torch.float64)
    assert g_none.resolution == (6, 3)
    assert g_none.rescale == "none"

    g_rec = qnn.S2Grid(2, mmax=1, rescale="reciprocal", dtype=torch.float64)
    g_sym = qnn.S2Grid(2, mmax=1, rescale="symmetric", dtype=torch.float64)

    x = torch.randn(3, 7, 4, dtype=torch.float64)
    assert torch.allclose(g_none.from_grid(g_none.to_grid(x)), x, atol=1e-13)
    assert torch.allclose(g_rec.from_grid(g_rec.to_grid(x)), x, atol=1e-13)

    # Symmetric rescale gives gain 1 for l<=1 (first 4 entries) and (2*2+1)/(2*1+1) = 5/3 for l=2 (last 3 entries)
    expected_gain = torch.tensor([1.0, 1.0, 1.0, 1.0, 5.0 / 3.0, 5.0 / 3.0, 5.0 / 3.0], dtype=torch.float64)
    rt_sym = g_sym.from_grid(g_sym.to_grid(x))
    assert torch.allclose(rt_sym, x * expected_gain[:, None], atol=1e-13)


def test_cgtp_weighting_modes_and_equivariance():
    torch.manual_seed(5)
    R = -rotations.random_rotation(3, dtype=torch.float64)
    ir4 = qo3.Irreps.from_lmax(2, channels=4, parity="polar")
    ir1 = qo3.Irreps.from_lmax(2, channels=1, parity="polar")

    for mode, weighting in [
        ("uvu", "learned"),
        ("uvu", "external"),
        ("uvu", "none"),
        ("uuu", "none"),
        ("uvw", "learned"),
    ]:
        in2 = ir4 if mode == "uuu" else ir1
        tp = qnn.CGTP(ir4, in2, ir4, mode=mode, weighting=weighting, dtype=torch.float64)
        x1 = torch.randn(3, tp.mdim_in1, tp.c_in1, dtype=torch.float64)
        x2 = torch.randn(3, tp.mdim_in2, tp.c_in2, dtype=torch.float64)
        w = torch.randn(3, tp.weight_numel, dtype=torch.float64) if weighting == "external" else None
        y = tp(x1, x2, weight=w)
        y_rot = _rotate_cl(ir4, R, y)
        y_from_rot = tp(_rotate_cl(ir4, R, x1), _rotate_cl(in2, R, x2), weight=w)
        assert torch.allclose(y_rot, y_from_rot, atol=1e-12)


def test_nn_linear_dropout_functional_and_edge_wigner():
    torch.manual_seed(6)
    R = -rotations.random_rotation(3, dtype=torch.float64)
    ir = qo3.Irreps.from_lmax(2, parity="polar")

    lin = qnn.Linear(4, 6, lmax=2, bias=True, dtype=torch.float64)
    drop = qnn.Dropout(p=0.25).eval()
    x = torch.randn(3, 9, 4, dtype=torch.float64)
    w = torch.randn(3, 3, 6, dtype=torch.float64)
    y_rot = _rotate_cl(ir, R, drop(qF.scale_by_degree(lin(x), w)))
    y_from_rot = drop(qF.scale_by_degree(lin(_rotate_cl(ir, R, x)), w))
    assert torch.allclose(y_rot, y_from_rot, atol=1e-12)

    parts = qF.split_by_degree(x)
    assert [p.shape[-2] for p in parts] == [1, 3, 5]

    pole_vecs = torch.tensor(
        [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.4, 0.89, 0.2], [0.4, 0.91, 0.2]],
        dtype=torch.float64,
        requires_grad=True,
    )
    to_local, to_global = qF.edge_wigner_D(pole_vecs, lmax=3, mmax=2)
    assert torch.allclose(
        to_local @ to_global, torch.eye(to_local.shape[-2], dtype=torch.float64).expand(4, -1, -1), atol=1e-13
    )
    (g1,) = torch.autograd.grad(to_local.pow(2).sum() + to_global.pow(2).sum(), pole_vecs, create_graph=True)
    (g2,) = torch.autograd.grad(g1.sum(), pole_vecs)
    assert torch.isfinite(g1).all() and torch.isfinite(g2).all()


def test_wigner_d_analytic_low_degrees_and_s2grid_cuda_parity():
    torch.manual_seed(11)
    R = rotations.random_rotation(5, dtype=torch.float64)
    assert torch.equal(qo3.wigner_D(0, R), torch.ones(5, 1, 1, dtype=torch.float64))
    D1 = qo3.wigner_D(1, R)
    assert torch.equal(D1, R)
    assert D1.data_ptr() != R.data_ptr()

    R_grad = R.clone().requires_grad_(True)
    for deg, expected_g1 in ((0, torch.zeros_like(R_grad)), (1, torch.ones_like(R_grad))):
        (g1,) = torch.autograd.grad(qo3.wigner_D(deg, R_grad).sum(), R_grad, create_graph=True)
        (g2,) = torch.autograd.grad(g1.sum(), R_grad)
        assert torch.equal(g1, expected_g1)
        assert torch.equal(g2, torch.zeros_like(R_grad))

    v = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    for lmax in (0, 1):
        to_local, to_global = qF.edge_wigner_D(v, lmax)
        (gv1,) = torch.autograd.grad(to_local.pow(2).sum() + to_global.pow(2).sum(), v, create_graph=True)
        (gv2,) = torch.autograd.grad(gv1.sum(), v)
        assert torch.isfinite(gv1).all() and torch.isfinite(gv2).all()

    ir = qo3.Irreps("2x0e+1x1o+1x2e+1x3o")
    D_ir = ir.D(-R)
    assert torch.allclose(
        D_ir @ D_ir.transpose(-1, -2), torch.eye(ir.dim, dtype=torch.float64).expand(5, -1, -1), atol=1e-12
    )

    if torch.cuda.is_available():
        R_fp32 = rotations.random_rotation(4, dtype=torch.float32, device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.float16):
            d_02 = qo3.Irreps("0e+2e").D(R_fp32)
            d_20 = qo3.Irreps("2e+0e").D(R_fp32)
        assert d_02.dtype == d_20.dtype == R_fp32.dtype
        grid_cpu = qnn.S2Grid(lmax=3, mmax=2, dtype=torch.float64, device="cpu")
        grid_gpu = qnn.S2Grid(lmax=3, mmax=2, dtype=torch.float64, device="cuda")
        m_dim = grid_cpu.synthesis.shape[-1]
        for shape in [(m_dim, 8), (0, m_dim, 8), (6, m_dim, 8), (2, 3, m_dim, 8)]:
            x_cpu = torch.randn(shape, dtype=torch.float64, requires_grad=True)
            x_gpu = x_cpu.detach().cuda().requires_grad_(True)
            g_cpu = grid_cpu.to_grid(x_cpu)
            g_gpu = grid_gpu.to_grid(x_gpu)
            assert torch.allclose(g_gpu.cpu(), g_cpu, atol=1e-12)
            r_cpu = grid_cpu.from_grid(g_cpu)
            r_gpu = grid_gpu.from_grid(g_gpu)
            assert torch.allclose(r_gpu.cpu(), r_cpu, atol=1e-12)
            r_cpu.square().sum().backward()
            r_gpu.square().sum().backward()
            assert torch.allclose(x_gpu.grad.cpu(), x_cpu.grad, atol=1e-12)

        # Non-contiguous grid tensor and transposed (n_alpha, n_beta) guard
        n_beta, n_alpha = grid_gpu.resolution
        assert n_beta != n_alpha
        bad_vals = torch.randn(4, n_alpha, n_beta, 8, dtype=torch.float64, device="cuda")
        with pytest.raises(ValueError, match="trailing shape"):
            grid_gpu.from_grid(bad_vals)
        nc_vals = torch.randn(4, 8, n_beta, n_alpha, dtype=torch.float64, device="cuda").permute(0, 2, 3, 1)
        assert not nc_vals.is_contiguous()
        assert torch.allclose(
            grid_gpu.from_grid(nc_vals).cpu(),
            grid_cpu.from_grid(nc_vals.cpu()),
            atol=1e-12,
        )


def test_cgtp_uvw_fused_cuda_parity_and_edge_cases():
    torch.manual_seed(17)
    ir_l2 = qo3.Irreps.from_lmax(2, channels=8)
    ir_l2_1 = qo3.Irreps.from_lmax(2, channels=1)
    ir_l3 = qo3.Irreps.from_lmax(3, channels=8)
    ir_l3_1 = qo3.Irreps.from_lmax(3, channels=1)

    # Static planning checks (also verifies state_dict has no extra persistent buffers)
    tp_multi = qnn.CGTP(ir_l2, ir_l2_1, ir_l2, mode="uvw", weighting="learned", dtype=torch.float64)
    assert tp_multi._use_fused_uvw_c2_one is True
    assert tp_multi._uvw_allow_fp64 is True
    assert list(tp_multi.state_dict().keys()) == ["weight"]

    tp_scalar = qnn.CGTP(ir_l3, ir_l3_1, "8x0e", mode="uvw", weighting="learned", dtype=torch.float64)
    assert tp_scalar._use_fused_uvw_c2_one is True
    assert tp_scalar._uvw_allow_fp64 is False  # FP64 sparse scalar guard

    if not torch.cuda.is_available():
        return

    # Test CPU-constructed -> .cuda() transfer across diverse topologies:
    # 1. single-block in2, 2. multi-block in2, 3. custom paths with omitted i_out & duplicate path
    custom_paths = [(0, 0, 0), (1, 1, 0), (1, 1, 0), (2, 0, 2), (1, 1, 2)]  # i_out=1 omitted
    configs = [
        (ir_l3, "1x1o", qo3.Irreps.from_lmax(3, channels=12), None),
        (ir_l2, ir_l2_1, ir_l2, None),
        (ir_l2, ir_l2_1, ir_l2, custom_paths),
        (ir_l3, ir_l3_1, "8x0e", None),
    ]
    for ir1, ir2, iro, paths in configs:
        tp_cpu = qnn.CGTP(ir1, ir2, iro, mode="uvw", weighting="learned", paths=paths, dtype=torch.float64)
        tp_gpu = qnn.CGTP(ir1, ir2, iro, mode="uvw", weighting="learned", paths=paths, dtype=torch.float64)
        tp_gpu.load_state_dict(tp_cpu.state_dict())
        tp_gpu = tp_gpu.cuda()

        shape_pairs = [
            ((tp_cpu.mdim_in1, tp_cpu.c_in1), (tp_cpu.mdim_in2, 1)),  # 2D unbatched
            ((0, tp_cpu.mdim_in1, tp_cpu.c_in1), (0, tp_cpu.mdim_in2, 1)),  # empty batch
            ((6, tp_cpu.mdim_in1, tp_cpu.c_in1), (6, tp_cpu.mdim_in2, 1)),  # 3D standard
            ((1, 4, tp_cpu.mdim_in1, tp_cpu.c_in1), (3, 1, tp_cpu.mdim_in2, 1)),  # 4D broadcast
        ]
        for s1, s2 in shape_pairs:
            x1_c = torch.randn(s1, dtype=torch.float64, requires_grad=True)
            x2_c = torch.randn(s2, dtype=torch.float64, requires_grad=True)
            x1_g = x1_c.detach().cuda().requires_grad_(True)
            x2_g = x2_c.detach().cuda().requires_grad_(True)

            tp_cpu.weight.grad = None
            tp_gpu.weight.grad = None
            y_c = tp_cpu(x1_c, x2_c)
            y_g = tp_gpu(x1_g, x2_g)
            assert y_g.shape == y_c.shape
            assert torch.allclose(y_g.cpu(), y_c, atol=1e-11, rtol=1e-11)

            g_out = torch.randn_like(y_c)
            y_c.backward(g_out)
            y_g.backward(g_out.cuda())
            assert torch.allclose(x1_g.grad.cpu(), x1_c.grad, atol=1e-11, rtol=1e-11)
            assert torch.allclose(x2_g.grad.cpu(), x2_c.grad, atol=1e-11, rtol=1e-11)
            assert torch.allclose(tp_gpu.weight.grad.cpu(), tp_cpu.weight.grad, atol=1e-11, rtol=1e-11)

        # Non-contiguous transposed input check
        x1_nc_c = torch.randn(5, tp_cpu.c_in1, tp_cpu.mdim_in1, dtype=torch.float64).transpose(-1, -2)
        x2_nc_c = torch.randn(5, 1, tp_cpu.mdim_in2, dtype=torch.float64).transpose(-1, -2)
        assert not x1_nc_c.is_contiguous()
        y_nc_c = tp_cpu(x1_nc_c, x2_nc_c)
        y_nc_g = tp_gpu(x1_nc_c.cuda(), x2_nc_c.cuda())
        assert torch.allclose(y_nc_g.cpu(), y_nc_c, atol=1e-11, rtol=1e-11)


def test_cgtp_path_scales_and_shared_external_uvw():
    torch.manual_seed(23)
    ir1 = qo3.Irreps.from_lmax(2, channels=6)
    ir2 = qo3.Irreps.from_lmax(2, channels=1)
    iro = qo3.Irreps.from_lmax(2, channels=8)
    paths = tuple(qo3.coupling_paths(ir1, ir2, iro))
    # Signed, zero, and fractional scales (e.g., Wigner-6j recoupling coefficients)
    scales = [(-1.0 if i % 2 else 1.0) * (0.25 * (i + 1)) for i in range(len(paths))]
    scales[1] = 0.0

    # Validation errors
    with pytest.raises(ValueError, match="path_scales"):
        qnn.CGTP(ir1, ir2, iro, mode="uvw", weighting="learned", path_scales=[1.0])
    for bad_seq in (
        {i: 1.0 for i in range(len(paths))},
        {float(i) for i in range(len(paths))},
        (1.0 for _ in range(len(paths))),
        "1" * len(paths),
    ):
        with pytest.raises(TypeError, match="ordered sequence"):
            qnn.CGTP(ir1, ir2, iro, mode="uvw", weighting="learned", path_scales=bad_seq)
    for bad_elem in (
        True,
        "1.5",
        1 + 2j,
        torch.tensor(True),
        torch.tensor(2.0, requires_grad=True),
    ):
        with pytest.raises(TypeError, match="real number"):
            qnn.CGTP(ir1, ir2, iro, mode="uvw", weighting="learned", path_scales=[bad_elem] + [1.0] * (len(paths) - 1))
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            qnn.CGTP(ir1, ir2, iro, mode="uvw", weighting="learned", path_scales=[bad_val] + [1.0] * (len(paths) - 1))
    with pytest.raises(ValueError, match="finite"):
        qnn.CGTP(
            ir1,
            ir2,
            iro,
            mode="uvw",
            weighting="learned",
            path_scales=[1e40] + [1.0] * (len(paths) - 1),
            dtype=torch.float32,
        )
    with pytest.raises(ValueError, match="overflowed FP64"):
        qnn.CGTP(
            ir1,
            ir2,
            iro,
            mode="uvw",
            weighting="learned",
            path_normalization=False,
            path_scales=[1.5e308] * len(paths),
            dtype=torch.float64,
        )

    # 1. Manual FP64 verification for unweighted fused uvu (path_normalization=False)
    ir_eq = qo3.Irreps.from_lmax(2, channels=6)
    paths_eq = tuple(qo3.coupling_paths(ir_eq, ir2, ir_eq))
    scales_eq = [(-1.0 if i % 2 else 1.0) * (0.3 * (i + 1)) for i in range(len(paths_eq))]
    tp_uvu_none = qnn.CGTP(
        ir_eq,
        ir2,
        ir_eq,
        mode="uvu",
        weighting="none",
        path_normalization=False,
        path_scales=scales_eq,
        dtype=torch.float64,
    )
    assert tp_uvu_none._use_fused_c2_one is True
    x1 = torch.randn(5, tp_uvu_none.mdim_in1, 6, dtype=torch.float64)
    x2 = torch.randn(5, tp_uvu_none.mdim_in2, 1, dtype=torch.float64)
    y_manual = torch.zeros(5, tp_uvu_none.mdim_out, 6, dtype=torch.float64)
    for (i1, i2, i_out), sc in zip(paths_eq, scales_eq):
        sl1, sl2, sl3 = tp_uvu_none._slices_in1[i1], tp_uvu_none._slices_in2[i2], tp_uvu_none._slices_out[i_out]
        l1, l2, l3 = ir_eq[i1].ir.l, ir2[i2].ir.l, ir_eq[i_out].ir.l
        cg = qo3.wigner_3j(l1, l2, l3, dtype=torch.float64) * (math.sqrt(2 * l3 + 1) * sc)
        y_manual[:, sl3, :] += torch.einsum("bic,bj,ijk->bkc", x1[:, sl1, :], x2[:, sl2, 0], cg)
    assert torch.allclose(tp_uvu_none(x1, x2), y_manual, atol=1e-11, rtol=1e-11)

    # Meta device construction must succeed for unfused, fused uvu, and fused uvw (incl. path_scales)
    tp_meta_uvw = qnn.CGTP(
        ir1, ir2, iro, mode="uvw", weighting="learned", path_scales=scales, device="meta", dtype=torch.float32
    )
    assert tp_meta_uvw.weight.is_meta and all(buf.is_meta for buf in tp_meta_uvw.buffers())
    tp_meta_uvu = qnn.CGTP(
        ir_eq, ir2, ir_eq, mode="uvu", weighting="none", path_scales=scales_eq, device="meta", dtype=torch.float32
    )
    assert tp_meta_uvu._use_fused_c2_one and all(buf.is_meta for buf in tp_meta_uvu.buffers())
    with pytest.raises(ValueError, match="finite"):
        qnn.CGTP(
            ir1,
            ir2,
            iro,
            mode="uvw",
            weighting="learned",
            path_scales=[1e40] + [1.0] * (len(paths) - 1),
            device="meta",
            dtype=torch.float32,
        )

    # 2. Signed path_scales on learned uvw + shared external uvw (1D weight) + batched external uvw (2D weight)
    tp_learned = qnn.CGTP(
        ir1,
        ir2,
        iro,
        mode="uvw",
        weighting="learned",
        path_normalization=False,
        path_scales=scales,
        dtype=torch.float64,
    )
    tp_ext = qnn.CGTP(
        ir1,
        ir2,
        iro,
        mode="uvw",
        weighting="external",
        path_normalization=False,
        path_scales=scales,
        dtype=torch.float64,
    )
    w_shared = tp_learned.weight.detach().reshape(-1).clone().requires_grad_(True)
    w_batched = w_shared.detach().unsqueeze(0).expand(5, -1).clone().requires_grad_(True)

    y_learned = tp_learned(x1, x2)
    y_ext_shared = tp_ext(x1, x2, weight=w_shared)
    y_ext_batched = tp_ext(x1, x2, weight=w_batched)
    assert torch.allclose(y_ext_shared, y_learned, atol=1e-11, rtol=1e-11)
    assert torch.allclose(y_ext_batched, y_learned, atol=1e-11, rtol=1e-11)

    # Verify scaling equivalence: scaling weights by scales matches path_scales on unscaled CGTP
    tp_unscaled = qnn.CGTP(
        ir1, ir2, iro, mode="uvw", weighting="learned", path_normalization=False, dtype=torch.float64
    )
    with torch.no_grad():
        s_vec = torch.tensor(scales, dtype=torch.float64).view(-1, 1, 1, 1)
        tp_unscaled.weight.copy_(tp_learned.weight * s_vec)
    assert torch.allclose(tp_learned(x1, x2), tp_unscaled(x1, x2), atol=1e-11, rtol=1e-11)

    # 3. CUDA parity for signed path_scales on both learned and shared-external uvw
    if torch.cuda.is_available():
        tp_learned_g = qnn.CGTP(
            ir1,
            ir2,
            iro,
            mode="uvw",
            weighting="learned",
            path_normalization=False,
            path_scales=scales,
            dtype=torch.float64,
        )
        tp_learned_g.load_state_dict(tp_learned.state_dict())
        tp_learned_g = tp_learned_g.cuda()
        tp_ext_g = qnn.CGTP(
            ir1,
            ir2,
            iro,
            mode="uvw",
            weighting="external",
            path_normalization=False,
            path_scales=scales,
            dtype=torch.float64,
        ).cuda()

        x1_g = x1.detach().cuda().requires_grad_(True)
        x2_g = x2.detach().cuda().requires_grad_(True)
        w_g = w_shared.detach().cuda().requires_grad_(True)
        y_lg = tp_learned_g(x1_g, x2_g)
        y_eg = tp_ext_g(x1_g, x2_g, weight=w_g)
        assert torch.allclose(y_lg.cpu(), y_learned, atol=1e-11, rtol=1e-11)
        assert torch.allclose(y_eg.cpu(), y_learned, atol=1e-11, rtol=1e-11)

        g_out = torch.randn_like(y_learned)
        x1_c = x1.detach().clone().requires_grad_(True)
        x2_c = x2.detach().clone().requires_grad_(True)
        w_c = w_shared.detach().clone().requires_grad_(True)
        tp_ext(x1_c, x2_c, weight=w_c).backward(g_out)
        y_eg.backward(g_out.cuda())
        assert torch.allclose(x1_g.grad.cpu(), x1_c.grad, atol=1e-11, rtol=1e-11)
        assert torch.allclose(x2_g.grad.cpu(), x2_c.grad, atol=1e-11, rtol=1e-11)
        assert torch.allclose(w_g.grad.cpu(), w_c.grad, atol=1e-11, rtol=1e-11)

        # Default CUDA device context must construct fused uvw without CPU/CUDA mismatch
        with torch.device("cuda"):
            tp_default_cuda = qnn.CGTP(
                ir1,
                ir2,
                iro,
                mode="uvw",
                weighting="learned",
                path_normalization=True,
                path_scales=scales,
                dtype=torch.float32,
            )
        assert tp_default_cuda._use_fused_uvw_c2_one is True
        assert tp_default_cuda.weight.is_cuda
        assert all(buf.is_cuda for buf in tp_default_cuda.buffers())
        y_default_cuda = tp_default_cuda(
            x1.to(device="cuda", dtype=torch.float32), x2.to(device="cuda", dtype=torch.float32)
        )
        assert y_default_cuda.is_cuda and torch.isfinite(y_default_cuda).all()

        # FP32 CUDA fused vs CPU unfused forward & backward parity with path_normalization=True
        tp_fp32_c = qnn.CGTP(
            ir1,
            ir2,
            iro,
            mode="uvw",
            weighting="learned",
            path_normalization=True,
            path_scales=scales,
            dtype=torch.float32,
        )
        tp_fp32_g = qnn.CGTP(
            ir1,
            ir2,
            iro,
            mode="uvw",
            weighting="learned",
            path_normalization=True,
            path_scales=scales,
            dtype=torch.float32,
        )
        tp_fp32_g.load_state_dict(tp_fp32_c.state_dict())
        tp_fp32_g = tp_fp32_g.cuda()
        x1_32 = x1.to(torch.float32).detach().clone().requires_grad_(True)
        x2_32 = x2.to(torch.float32).detach().clone().requires_grad_(True)
        x1_32g = x1_32.detach().cuda().requires_grad_(True)
        x2_32g = x2_32.detach().cuda().requires_grad_(True)
        y_32c = tp_fp32_c(x1_32, x2_32)
        y_32g = tp_fp32_g(x1_32g, x2_32g)
        assert torch.allclose(y_32g.cpu(), y_32c, atol=1e-4, rtol=1e-4)
        g_32 = torch.randn_like(y_32c)
        y_32c.backward(g_32)
        y_32g.backward(g_32.cuda())
        assert torch.allclose(x1_32g.grad.cpu(), x1_32.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(x2_32g.grad.cpu(), x2_32.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(tp_fp32_g.weight.grad.cpu(), tp_fp32_c.weight.grad, atol=1e-4, rtol=1e-4)
        assert torch.equal(tp_fp32_c.weight.grad[1], torch.zeros_like(tp_fp32_c.weight.grad[1]))
        assert torch.equal(tp_fp32_g.weight.grad[1].cpu(), torch.zeros_like(tp_fp32_c.weight.grad[1]))


def test_cgtp_path_scales_modes_reordered_paths_norm_and_equivariance():
    torch.manual_seed(29)
    ir_a = qo3.Irreps("3x0e + 3x1o + 3x2e")
    ir_b = qo3.Irreps("3x0e + 3x1o")
    ir_c = qo3.Irreps("3x0e + 3x1o + 3x2e")

    # 1. path_normalization=True with zero & signed scales: zero path gets exact zero grad, extra_repr records scales
    paths_abc = tuple(qo3.coupling_paths(ir_a, ir_b, ir_c))
    scales_abc = [(-0.75 if i % 2 else 1.25) for i in range(len(paths_abc))]
    scales_abc[0] = 0.0

    for mode in ("uuu", "uvu", "uvw"):
        tp_scaled = qnn.CGTP(
            ir_a,
            ir_b,
            ir_c,
            mode=mode,
            weighting="learned",
            path_normalization=True,
            path_scales=scales_abc,
            dtype=torch.float64,
        )
        tp_ref = qnn.CGTP(
            ir_a,
            ir_b,
            ir_c,
            mode=mode,
            weighting="learned",
            path_normalization=True,
            dtype=torch.float64,
        )
        assert "path_scales=" in repr(tp_scaled)
        assert "path_scales=" not in repr(tp_ref)
        with torch.no_grad():
            s_view = torch.tensor(scales_abc, dtype=torch.float64).view(-1, *([1] * (tp_ref.weight.ndim - 1)))
            tp_ref.weight.copy_(tp_scaled.weight * s_view)
        x1 = torch.randn(4, tp_scaled.mdim_in1, 3, dtype=torch.float64)
        x2 = torch.randn(4, tp_scaled.mdim_in2, 3, dtype=torch.float64)
        y_scaled = tp_scaled(x1, x2)
        y_ref = tp_ref(x1, x2)
        assert torch.allclose(y_scaled, y_ref, atol=1e-11, rtol=1e-11)
        y_scaled.sum().backward()
        assert torch.equal(tp_scaled.weight.grad[0], torch.zeros_like(tp_scaled.weight.grad[0]))

    # 2. Custom reordered + duplicate paths with distinct scales (non-contiguous bucket indices) & O(3) equivariance
    ir1 = qo3.Irreps.from_lmax(2, channels=4)
    ir2 = qo3.Irreps.from_lmax(1, channels=1)
    iro = qo3.Irreps.from_lmax(2, channels=5)
    base_paths = list(qo3.coupling_paths(ir1, ir2, iro))
    custom_paths = list(reversed(base_paths)) + [base_paths[0]]
    custom_scales = [(-1.0 if i % 2 else 1.0) * (0.4 + 0.1 * i) for i in range(len(custom_paths))]
    tp_custom = qnn.CGTP(
        ir1,
        ir2,
        iro,
        mode="uvw",
        weighting="learned",
        paths=custom_paths,
        path_normalization=True,
        path_scales=custom_scales,
        dtype=torch.float64,
    )
    tp_custom_ref = qnn.CGTP(
        ir1,
        ir2,
        iro,
        mode="uvw",
        weighting="learned",
        paths=custom_paths,
        path_normalization=True,
        dtype=torch.float64,
    )
    with torch.no_grad():
        s_vec = torch.tensor(custom_scales, dtype=torch.float64).view(-1, 1, 1, 1)
        tp_custom_ref.weight.copy_(tp_custom.weight * s_vec)
    x1 = torch.randn(3, tp_custom.mdim_in1, 4, dtype=torch.float64)
    x2 = torch.randn(3, tp_custom.mdim_in2, 1, dtype=torch.float64)
    assert torch.allclose(tp_custom(x1, x2), tp_custom_ref(x1, x2), atol=1e-11, rtol=1e-11)

    # O(3) equivariance (improper rotation with det = -1)
    R = -rotations.random_rotation(3, dtype=torch.float64)
    D1 = qo3.Irreps.from_lmax(2, channels=1).D(R)
    D2 = qo3.Irreps.from_lmax(1, channels=1).D(R)
    Do = qo3.Irreps.from_lmax(2, channels=1).D(R)
    y_rot_in = tp_custom(D1 @ x1, D2 @ x2)
    y_rot_out = Do @ tp_custom(x1, x2)
    assert torch.allclose(y_rot_in, y_rot_out, atol=1e-11, rtol=1e-11)
