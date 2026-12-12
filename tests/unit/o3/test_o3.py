"""Unit tests for ``qqtools.o3`` core math primitives and neural operators."""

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
