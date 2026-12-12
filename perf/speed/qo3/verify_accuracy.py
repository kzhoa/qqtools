"""Standalone numerical accuracy & equivariance verification suite for ``qqtools.o3``.

Run manually when modifying ``qqtools.o3`` math kernels or upgrading PyTorch/CUDA:
    CUDA_VISIBLE_DEVICES=3 python perf/speed/qo3/verify_accuracy.py
    python perf/speed/qo3/verify_accuracy.py --device cpu

Checks:
  1. Dependency-free mathematical invariants (always run, strict FP32 no-TF32 & FP64).
  2. Optional arbitrary-precision reference check against ``sympy`` for ``wigner_6j`` (auto-enabled if installed).

Reference Verification Snapshot (NVIDIA H800, CUDA, strict FP32 TF32=off / FP64, sympy=yes):
| Check                                              | Max Abs Error | Tolerance | Status |
| :------------------------------------------------- | ------------: | --------: | :----: |
| wigner_D_yxy orthogonality (l=0..11, FP64)         |     1.643e-14 |   5.0e-13 |  PASS  |
| wigner_D_yxy group homomorphism (l=0..6, FP64)     |     7.772e-15 |   5.0e-12 |  PASS  |
| wigner_D_yxy D^1 == R (FP64)                       |     1.776e-15 |   1.0e-13 |  PASS  |
| wigner_D vs yxy (l=0..6, FP64)                     |     7.938e-15 |   1.0e-13 |  PASS  |
| edge_wigner_D 1st+2nd grad finite at +-y poles     |     0.000e+00 |   0.0e+00 |  PASS  |
| rotations quat/axis-angle roundtrip (I & pi)       |     1.225e-16 |   1.0e-13 |  PASS  |
| rotations matrix_to_quaternion backward at I       |     0.000e+00 |   0.0e+00 |  PASS  |
| solid_harmonics O(3) equivariance (l=0..11, FP64)  |     6.963e-13 |   1.0e-11 |  PASS  |
| wigner_3j rotational invariance (FP64)             |     1.554e-15 |   1.0e-12 |  PASS  |
| wigner_6j closed-form analytic values              |     0.000e+00 |   1.0e-15 |  PASS  |
| nn.S2Grid exact roundtrip (full & mmax, FP64)      |     4.607e-15 |   1.0e-13 |  PASS  |
| nn.CGTP vs direct einsum fwd (uuu/uvu/uvw, FP64)   |     8.882e-16 |   1.0e-12 |  PASS  |
| nn.CGTP vs direct einsum bwd (uuu/uvu/uvw, FP64)   |     8.882e-16 |   1.0e-12 |  PASS  |
| nn.CGTP O(3) equivariance (strict FP32, TF32=off)  |     5.960e-07 |   5.0e-05 |  PASS  |
| nn.Linear + scale_by_degree O(3) equiv (FP64)      |     8.882e-16 |   1.0e-12 |  PASS  |
| [sympy] wigner_6j (l=1..20, FP64)                  |     0.000e+00 |   1.0e-15 |  PASS  |
Summary: 16/16 passed.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

# Allow running directly from qqtools repo root without installing editable package
_SRC = Path(__file__).resolve().parents[3] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qqtools import o3 as qo3
from qqtools.o3 import nn as qnn
from qqtools.o3 import rotations
from qqtools.o3.nn import functional as qF

try:
    from sympy.physics.wigner import wigner_6j as sympy_wigner_6j
except ImportError:
    sympy_wigner_6j = None


def _rotate_irreps_cl(irreps: qo3.Irreps, R: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    parts = []
    offset = 0
    for _, ir in irreps:
        D = ir.D(R)
        parts.append(torch.einsum("...ij,...jc->...ic", D, x[..., offset : offset + ir.dim, :]))
        offset += ir.dim
    return torch.cat(parts, dim=-2)


def run_all(device: torch.device) -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)

    results: list[tuple[str, float, float, bool]] = []

    def record(name: str, err: float, tol: float) -> None:
        ok = math.isfinite(err) and err <= tol
        results.append((name, err, tol, ok))

    # ------------------------------------------------------------------
    # 1. Dependency-free mathematical invariants (FP64 & strict FP32)
    # ------------------------------------------------------------------
    R1 = rotations.random_rotation(16, device=device, dtype=torch.float64)
    R2 = rotations.random_rotation(16, device=device, dtype=torch.float64)
    a1, b1, g1 = rotations.matrix_to_yxy(R1)
    a2, b2, g2 = rotations.matrix_to_yxy(R2)
    a12, b12, g12 = rotations.matrix_to_yxy(R1 @ R2)

    # 1a. wigner_D_yxy: orthogonality, group homomorphism, D^1 == R
    max_ortho64 = 0.0
    max_homo64 = 0.0
    for l in range(12):
        D = qo3.wigner_D_yxy(l, a1, b1, g1)
        eye = torch.eye(2 * l + 1, device=device, dtype=torch.float64)
        max_ortho64 = max(max_ortho64, (D @ D.transpose(-1, -2) - eye).abs().max().item())
        if l <= 6:
            lhs = qo3.wigner_D_yxy(l, a12, b12, g12)
            rhs = D @ qo3.wigner_D_yxy(l, a2, b2, g2)
            max_homo64 = max(max_homo64, (lhs - rhs).abs().max().item())
    record("wigner_D_yxy orthogonality (l=0..11, FP64)", max_ortho64, 5e-13)
    record("wigner_D_yxy group homomorphism (l=0..6, FP64)", max_homo64, 5e-12)
    record("wigner_D_yxy D^1 == R (FP64)", (qo3.wigner_D_yxy(1, a1, b1, g1) - R1).abs().max().item(), 1e-13)

    # 1b. wigner_D matches wigner_D_yxy & pole-safe backward
    max_mat_err = max(
        (qo3.wigner_D(l, R1) - qo3.wigner_D_yxy(l, a1, b1, g1)).abs().max().item()
        for l in range(7)
    )
    record("wigner_D vs yxy (l=0..6, FP64)", max_mat_err, 1e-13)

    pole_vecs = torch.tensor(
        [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1e-5, 1.0, 0.0], [1.0, 2.0, 3.0]],
        device=device,
        dtype=torch.float64,
        requires_grad=True,
    )
    tl, tg = qF.edge_wigner_D(pole_vecs, lmax=3)
    (g1_p,) = torch.autograd.grad(tl.pow(2).sum() + tg.pow(2).sum(), pole_vecs, create_graph=True)
    (g2_p,) = torch.autograd.grad(g1_p.sum(), pole_vecs)
    pole_finite = 0.0 if (torch.isfinite(g1_p).all() and torch.isfinite(g2_p).all()) else float("inf")
    record("edge_wigner_D 1st+2nd grad finite at ±y poles", pole_finite, 0.0)

    # 1c. rotations roundtrip & singularity-free quaternion backward at I and pi
    special_R = torch.stack(
        [
            torch.eye(3, device=device, dtype=torch.float64),
            torch.diag(torch.tensor([1.0, -1.0, -1.0], device=device, dtype=torch.float64)),
            torch.diag(torch.tensor([-1.0, 1.0, -1.0], device=device, dtype=torch.float64)),
            torch.diag(torch.tensor([-1.0, -1.0, 1.0], device=device, dtype=torch.float64)),
        ],
        dim=0,
    )
    q_s = rotations.matrix_to_quaternion(special_R)
    rot_q_err = (rotations.quaternion_to_matrix(q_s) - special_R).abs().max().item()
    ax_s, ang_s = rotations.matrix_to_axis_angle(special_R)
    rot_aa_err = (rotations.axis_angle_to_matrix(ax_s, ang_s) - special_R).abs().max().item()
    R_eye = torch.eye(3, device=device, dtype=torch.float64, requires_grad=True)
    rotations.matrix_to_quaternion(R_eye).sum().backward()
    q_grad_ok = 0.0 if torch.isfinite(R_eye.grad).all() else float("inf")
    record("rotations quat/axis-angle roundtrip (I & pi)", max(rot_q_err, rot_aa_err), 1e-13)
    record("rotations matrix_to_quaternion backward at I", q_grad_ok, 0.0)

    # 1d. solid_harmonics O(3) equivariance (l=0..11)
    x_sh = torch.randn(8, 3, device=device, dtype=torch.float64) * 0.6
    R_o3 = -R1[:8]
    Y_x = qo3.solid_harmonics(x_sh, 11, scaling="unit_rms")
    Y_Rx = qo3.solid_harmonics(torch.einsum("bij,bj->bi", R_o3, x_sh), 11, scaling="unit_rms")
    D_Y = _rotate_irreps_cl(qo3.Irreps.from_lmax(11, parity="polar"), R_o3, Y_x.unsqueeze(-1)).squeeze(-1)
    record("solid_harmonics O(3) equivariance (l=0..11, FP64)", (Y_Rx - D_Y).abs().max().item(), 1e-11)

    # 1e. wigner_3j rotational invariance & wigner_6j closed-form analytic identities
    w3_err = 0.0
    for l1, l2, l3 in [(1, 1, 0), (1, 1, 1), (1, 2, 2), (2, 2, 4), (3, 3, 4)]:
        C = qo3.wigner_3j(l1, l2, l3, device=device, dtype=torch.float64)
        D1, D2, D3 = (qo3.wigner_D_yxy(l, a1[:4], b1[:4], g1[:4]) for l in (l1, l2, l3))
        C_rot = torch.einsum("ijk,bpi,bqj,brk->bpqr", C, D1, D2, D3)
        w3_err = max(w3_err, (C_rot - C.unsqueeze(0)).abs().max().item())
    record("wigner_3j rotational invariance (FP64)", w3_err, 1e-12)

    w6_analytic_err = max(
        abs(qo3.wigner_6j(1, 1, 1, 1, 1, 1) - (1.0 / 6.0)),
        abs(qo3.wigner_6j(2, 2, 2, 2, 2, 2) - (-3.0 / 70.0)),
        abs(qo3.wigner_6j(1, 2, 3, 3, 2, 1) - (math.sqrt(14.0) / 35.0)),
        abs(qo3.wigner_6j(1, 2, 3, 1, 2, 3) - (1.0 / 105.0)),
    )
    record("wigner_6j closed-form analytic values", w6_analytic_err, 1e-15)

    # 1f. S2Grid exact roundtrip (full & truncated mmax)
    s2_err = 0.0
    for sc in ("orthonormal", "degree_balanced", "component_balanced"):
        g_full = qnn.S2Grid(4, scaling=sc, device=device, dtype=torch.float64)
        c_full = torch.randn(3, 25, 6, device=device, dtype=torch.float64)
        s2_err = max(s2_err, (g_full.from_grid(g_full.to_grid(c_full)) - c_full).abs().max().item())
        g_tr = qnn.S2Grid(4, mmax=2, scaling=sc, device=device, dtype=torch.float64)
        c_tr = torch.randn(3, g_tr.synthesis.shape[-1], 6, device=device, dtype=torch.float64)
        s2_err = max(s2_err, (g_tr.from_grid(g_tr.to_grid(c_tr)) - c_tr).abs().max().item())
    record("nn.S2Grid exact roundtrip (full & mmax, FP64)", s2_err, 1e-13)

    # 1g. nn.CGTP independent FP64 einsum value + grad check (uuu, uvu, uvw) & O(3) equivariance
    tp_ref_err = 0.0
    tp_grad_err = 0.0
    tp_eq_err32 = 0.0
    for mode, s1, s2, so in [
        ("uuu", "4x0e+4x1o+4x2e", "4x0e+4x1o+4x2e", "4x0e+4x1o+4x2e"),
        ("uvu", "4x0e+4x1o+4x2e", "3x0e+3x1o+3x2e", "4x0e+4x1o+4x2e"),
        ("uvw", "4x0e+4x1o+4x2e", "3x0e+3x1o+3x2e", "5x0e+5x1o+5x2e"),
    ]:
        tp = qnn.CGTP(s1, s2, so, mode=mode, weighting="external", device=device, dtype=torch.float64)
        x1 = torch.randn(4, tp.mdim_in1, tp.c_in1, device=device, dtype=torch.float64, requires_grad=True)
        x2 = torch.randn(4, tp.mdim_in2, tp.c_in2, device=device, dtype=torch.float64, requires_grad=True)
        w = torch.randn(4, tp.weight_numel, device=device, dtype=torch.float64, requires_grad=True)
        y_act = tp(x1, x2, weight=w)

        ws = w.unflatten(-1, tp.weight_shape)
        b1 = [x1[..., sl, :] for sl in tp._slices_in1]
        b2 = [x2[..., sl, :] for sl in tp._slices_in2]
        outs = [torch.zeros(4, ir.dim, tp.c_out, device=device, dtype=torch.float64) for _, ir in tp.irreps_out]
        for idx, p in enumerate(tp._paths):
            cg = qo3.wigner_3j(tp.irreps_in1[p.i1].ir.l, tp.irreps_in2[p.i2].ir.l, tp.irreps_out[p.i_out].ir.l, device=device, dtype=torch.float64)
            eq_str = {"uuu": "...iu,...ju,ijk,...u->...ku", "uvu": "...iu,...jv,ijk,...uv->...ku", "uvw": "...iu,...jv,ijk,...uvw->...kw"}[mode]
            outs[p.i_out] = outs[p.i_out] + torch.einsum(eq_str, b1[p.i1], b2[p.i2], cg, ws[:, idx]) * p.scale
        y_ref = torch.cat(outs, dim=-2)
        tp_ref_err = max(tp_ref_err, (y_act - y_ref).abs().max().item())
        go = torch.randn_like(y_act)
        for ga, gr in zip(torch.autograd.grad(y_act, (x1, x2, w), go), torch.autograd.grad(y_ref, (x1, x2, w), go)):
            tp_grad_err = max(tp_grad_err, (ga - gr).abs().max().item())

        # Strict FP32 O(3) equivariance
        tp32 = qnn.CGTP(s1, s2, so, mode=mode, weighting="external", device=device, dtype=torch.float32)
        x1f = x1.detach().float()
        x2f = x2.detach().float()
        wf = w.detach().float()
        Rf = R_o3[:4].float()
        y_rot = _rotate_irreps_cl(tp32.irreps_out, Rf, tp32(x1f, x2f, weight=wf))
        y_from_rot = tp32(_rotate_irreps_cl(tp32.irreps_in1, Rf, x1f), _rotate_irreps_cl(tp32.irreps_in2, Rf, x2f), weight=wf)
        tp_eq_err32 = max(tp_eq_err32, (y_rot - y_from_rot).abs().max().item())

    record("nn.CGTP vs direct einsum fwd (uuu/uvu/uvw, FP64)", tp_ref_err, 1e-12)
    record("nn.CGTP vs direct einsum bwd (uuu/uvu/uvw, FP64)", tp_grad_err, 1e-12)
    record("nn.CGTP O(3) equivariance (strict FP32, TF32=off)", tp_eq_err32, 5e-5)

    # 1h. nn.Linear + scale_by_degree O(3) equivariance (FP64)
    lin = qnn.Linear(8, 10, lmax=3, bias=True, device=device, dtype=torch.float64)
    x_l = torch.randn(4, 16, 8, device=device, dtype=torch.float64)
    w_s = torch.randn(4, 4, 10, device=device, dtype=torch.float64)
    ir3 = qo3.Irreps.from_lmax(3, parity="polar")
    y_lr = _rotate_irreps_cl(ir3, R_o3[:4], qF.scale_by_degree(lin(x_l), w_s))
    y_rl = qF.scale_by_degree(lin(_rotate_irreps_cl(ir3, R_o3[:4], x_l)), w_s)
    record("nn.Linear + scale_by_degree O(3) equiv (FP64)", (y_lr - y_rl).abs().max().item(), 1e-12)

    # ------------------------------------------------------------------
    # 2. Optional external reference comparison (sympy exact wigner_6j)
    # ------------------------------------------------------------------
    if sympy_wigner_6j is not None:
        w6_err = 0.0
        for l in (1, 2, 4, 8, 12, 16, 20):
            ref = float(sympy_wigner_6j(l, l, l, l, l, l).evalf(30))
            w6_err = max(w6_err, abs(qo3.wigner_6j(l, l, l, l, l, l) - ref))
        record("[sympy] wigner_6j (l=1..20, FP64)", w6_err, 1e-15)

    # ------------------------------------------------------------------
    # Print clean Markdown report
    # ------------------------------------------------------------------
    print(f"\n### qqtools.o3 Accuracy Verification (device={device}, sympy={'yes' if sympy_wigner_6j else 'no'})\n")
    print("| Check | Max Abs Error | Tolerance | Status |")
    print("| :--- | ---: | ---: | :---: |")
    failed = 0
    for name, err, tol, ok in results:
        status = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"| {name} | `{err:.3e}` | `{tol:.1e}` | **{status}** |")
    print(f"\nSummary: {len(results) - failed}/{len(results)} passed.")
    return 1 if failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify qqtools.o3 numerical accuracy & equivariance.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    raise SystemExit(run_all(torch.device(args.device)))


if __name__ == "__main__":
    main()
