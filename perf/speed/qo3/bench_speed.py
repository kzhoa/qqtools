"""Standalone eager vs ``torch.compile`` speed benchmark suite for ``qqtools.o3``.

Run manually on target hardware:
    CUDA_VISIBLE_DEVICES=3 python perf/speed/qo3/bench_speed.py
    CUDA_VISIBLE_DEVICES=3 python perf/speed/qo3/bench_speed.py --dtype fp64

Reference Speed Snapshot (NVIDIA H800, strict FP32 TF32=off):
| Benchmark                                | Eager (ms) | torch.compile (ms) | Speedup |
| :--------------------------------------- | ---------: | -----------------: | ------: |
| wigner_D_yxy l=0..6 fwd (E=20k)          |       2.62 |               1.34 |   1.96x |
| wigner_D_yxy l=0..6 fwd+bwd (E=20k)      |      13.38 |               9.24 |   1.45x |
| solid_harmonics lmax=4 fwd (E=50k)       |       0.98 |               0.08 |  11.64x |
| solid_harmonics lmax=4 fwd+bwd (E=50k)   |       6.96 |               0.61 |  11.48x |
| CGTP uvu C=128,C2=1 lmax=2 fwd (E=20k)   |       2.01 |               1.48 |   1.36x |
| CGTP uvu C=128,C2=1 lmax=2 fwd+bwd (20k) |       8.95 |               3.91 |   2.29x |
| CGTP uvu C1=64,C2=64 lmax=2 fwd (E=4k)   |       1.01 |               0.49 |   2.06x |
| nn.Linear C=128 lmax=3 fwd (N=10k)       |       0.33 |               0.30 |   1.08x |
| nn.S2Grid lmax=4,mmax=2 roundtrip (N=5k) |       0.12 |               0.12 |   1.00x |
| qF.edge_wigner_D lmax=4,mmax=2 (E=20k)   |       3.20 |               1.68 |   1.91x |
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parents[3] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qqtools import o3 as qo3
from qqtools.o3 import nn as qnn
from qqtools.o3.nn import functional as qF


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _bench(fn, device: torch.device, warmup: int = 5, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0 / iters


def run_benchmarks(device: torch.device, dtype: torch.dtype, iters: int) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)

    rows: list[tuple[str, float, float]] = []

    def add_row(label: str, eager_fn, compiled_fn) -> None:
        eager_ms = _bench(eager_fn, device, iters=iters)
        comp_ms = _bench(compiled_fn, device, iters=iters)
        rows.append((label, eager_ms, comp_ms))

    # 1. wigner_D_yxy (E=20000, l=0..6)
    E_w = 20000
    a = torch.rand(E_w, device=device, dtype=dtype, requires_grad=True)
    b = torch.rand(E_w, device=device, dtype=dtype, requires_grad=True)
    g = torch.rand(E_w, device=device, dtype=dtype, requires_grad=True)

    def wig_fn(alpha, beta, gamma):
        return [qo3.wigner_D_yxy(l, alpha, beta, gamma) for l in range(7)]

    wig_comp = torch.compile(wig_fn)

    def wig_fb(fn):
        a.grad = b.grad = g.grad = None
        sum(D.sum() for D in fn(a, b, g)).backward()

    add_row("wigner_D_yxy l=0..6 fwd (E=20k)", lambda: wig_fn(a, b, g), lambda: wig_comp(a, b, g))
    add_row("wigner_D_yxy l=0..6 fwd+bwd (E=20k)", lambda: wig_fb(wig_fn), lambda: wig_fb(wig_comp))

    # 2. solid_harmonics (E=50000, lmax=4)
    E_sh = 50000
    x_sh = torch.randn(E_sh, 3, device=device, dtype=dtype, requires_grad=True)
    sh_fn = lambda v: qo3.solid_harmonics(v, 4, scaling="unit_rms")
    sh_comp = torch.compile(sh_fn)

    def sh_fb(fn):
        x_sh.grad = None
        fn(x_sh).sum().backward()

    add_row("solid_harmonics lmax=4 fwd (E=50k)", lambda: sh_fn(x_sh), lambda: sh_comp(x_sh))
    add_row("solid_harmonics lmax=4 fwd+bwd (E=50k)", lambda: sh_fb(sh_fn), lambda: sh_fb(sh_comp))

    # 3. CGTP uvu edge message (E=20000, C=128, C2=1, lmax=2)
    E_tp, C = 20000, 128
    ir_c = qo3.Irreps.from_lmax(2, channels=C)
    ir_1 = qo3.Irreps.from_lmax(2, channels=1)
    tp = qnn.CGTP(ir_c, ir_1, ir_c, mode="uvu", weighting="external", device=device, dtype=dtype)
    x1 = torch.randn(E_tp, tp.mdim_in1, C, device=device, dtype=dtype, requires_grad=True)
    x2 = torch.randn(E_tp, tp.mdim_in2, 1, device=device, dtype=dtype, requires_grad=True)
    w = torch.randn(E_tp, tp.weight_numel, device=device, dtype=dtype, requires_grad=True)
    tp_comp = torch.compile(tp)

    def tp_fb(fn):
        x1.grad = x2.grad = w.grad = None
        fn(x1, x2, weight=w).sum().backward()

    add_row("CGTP uvu C=128,C2=1 lmax=2 fwd (E=20k)", lambda: tp(x1, x2, weight=w), lambda: tp_comp(x1, x2, weight=w))
    add_row("CGTP uvu C=128,C2=1 lmax=2 fwd+bwd (E=20k)", lambda: tp_fb(tp), lambda: tp_fb(tp_comp))

    # 4. CGTP uvu multi-channel (E=4000, C1=64, C2=64, lmax=2)
    E_m, Cm = 4000, 64
    ir_m = qo3.Irreps.from_lmax(2, channels=Cm)
    tpm = qnn.CGTP(ir_m, ir_m, ir_m, mode="uvu", weighting="learned", device=device, dtype=dtype)
    am = torch.randn(E_m, 9, Cm, device=device, dtype=dtype)
    bm = torch.randn(E_m, 9, Cm, device=device, dtype=dtype)
    tpm_comp = torch.compile(tpm)
    add_row("CGTP uvu C1=64,C2=64 lmax=2 fwd (E=4k)", lambda: tpm(am, bm), lambda: tpm_comp(am, bm))

    # 5. Linear, S2Grid, edge_wigner_D
    lin = qnn.Linear(128, 128, lmax=3, device=device, dtype=dtype)
    x_l = torch.randn(10000, 16, 128, device=device, dtype=dtype)
    lin_comp = torch.compile(lin)
    add_row("nn.Linear C=128 lmax=3 fwd (N=10k)", lambda: lin(x_l), lambda: lin_comp(x_l))

    grid = qnn.S2Grid(lmax=4, mmax=2, device=device, dtype=dtype)
    x_g = torch.randn(5000, grid.synthesis.shape[-1], 64, device=device, dtype=dtype)
    grid_rt = lambda t: grid.from_grid(grid.to_grid(t))
    grid_comp = torch.compile(grid_rt)
    add_row("nn.S2Grid lmax=4,mmax=2 roundtrip (N=5k)", lambda: grid_rt(x_g), lambda: grid_comp(x_g))

    ev = torch.randn(20000, 3, device=device, dtype=dtype)
    ew_fn = lambda v: qF.edge_wigner_D(v, 4, mmax=2)
    ew_comp = torch.compile(ew_fn)
    add_row("qF.edge_wigner_D lmax=4,mmax=2 (E=20k)", lambda: ew_fn(ev), lambda: ew_comp(ev))

    # 6. JointNorm / SeparableNorm / DegreeNorm & DegreeMagnitude
    x_n = torch.randn(10000, 16, 128, device=device, dtype=dtype)
    for cls in (qnn.JointNorm, qnn.SeparableNorm, qnn.DegreeNorm):
        norm_mod = cls(128, lmax=3, device=device, dtype=dtype)
        norm_comp = torch.compile(norm_mod)
        add_row(f"nn.{cls.__name__} C=128 lmax=3 (N=10k)", lambda m=norm_mod: m(x_n), lambda m=norm_comp: m(x_n))

    dmag = qnn.DegreeMagnitude(3)
    dmag_comp = torch.compile(dmag)
    add_row("nn.DegreeMagnitude C=128 lmax=3 fwd (N=10k)", lambda: dmag(x_n), lambda: dmag_comp(x_n))

    # Print Markdown table
    dt_name = "FP32 (TF32=off)" if dtype == torch.float32 else "FP64"
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"\n### qqtools.o3 Speed Benchmark ({dev_name}, {dt_name})\n")
    print("| Benchmark | Eager (ms) | `torch.compile` (ms) | Speedup |")
    print("| :--- | ---: | ---: | ---: |")
    for label, e_ms, c_ms in rows:
        print(f"| {label} | `{e_ms:.2f}` | `{c_ms:.2f}` | **{e_ms / c_ms:.2f}x** |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark qqtools.o3 eager vs torch.compile speed.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["fp32", "fp64"], default="fp32")
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()
    dtype = torch.float32 if args.dtype == "fp32" else torch.float64
    run_benchmarks(torch.device(args.device), dtype=dtype, iters=args.iters)


if __name__ == "__main__":
    main()
