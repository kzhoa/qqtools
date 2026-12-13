"""A/B benchmark: naive ``torch.einsum`` S^2 transform vs ``qqtools.o3.nn.S2Grid``.

Validates both FP64 forward+backward numerical parity and Eager / ``torch.compile``
speedups of the library implementation (``is_cuda`` ``torch.matmul`` dispatch on GPU,
``einsum`` preserved on CPU) against direct ``torch.einsum`` contractions.

Run manually on target hardware:
    CUDA_VISIBLE_DEVICES=0 python perf/speed/qo3/ab_s2grid.py
    CUDA_VISIBLE_DEVICES=0 python perf/speed/qo3/ab_s2grid.py --dtype fp64
    CUDA_VISIBLE_DEVICES="" python perf/speed/qo3/ab_s2grid.py --device cpu --no-compile

Reference snapshot (NVIDIA H800, strict FP32 TF32=off; ratio = einsum / opt, >1.0x faster):

| Case                    | Eager einsum (ms) | Eager opt (ms) | Eager x | Comp einsum (ms) | Comp opt (ms) | Comp x |
| :---------------------- | ----------------: | -------------: | ------: | ---------------: | ------------: | -----: |
| fwd N=512  l=3 m=3 C=256|             0.086 |          0.053 |   1.62x |            0.111 |         0.060 |  1.84x |
| f+b N=512  l=3 m=3 C=256|             0.633 |          0.407 |   1.56x |            1.035 |         0.524 |  1.98x |
| fwd N=1355 l=3 m=3 C=256|             0.197 |          0.116 |   1.70x |            0.178 |         0.116 |  1.53x |
| f+b N=1355 l=3 m=3 C=256|             0.893 |          0.707 |   1.26x |            0.982 |         0.697 |  1.41x |
| fwd N=5000 l=2 m=2 C=128|             0.204 |          0.108 |   1.89x |            0.183 |         0.108 |  1.69x |
| f+b N=5000 l=2 m=2 C=128|             0.665 |          0.387 |   1.72x |            0.878 |         0.647 |  1.36x |
| fwd N=5000 l=3 m=3 C=128|             0.364 |          0.193 |   1.89x |            0.331 |         0.193 |  1.72x |
| f+b N=5000 l=3 m=3 C=128|             0.745 |          0.439 |   1.70x |            0.898 |         0.570 |  1.57x |
| fwd N=5000 l=4 m=2 C=64 |             0.198 |          0.122 |   1.63x |            0.180 |         0.118 |  1.52x |
| f+b N=5000 l=4 m=2 C=64 |             0.625 |          0.413 |   1.51x |            1.265 |         0.624 |  2.03x |

H800 FP64: 1.05x-1.23x faster across all tested cases; CPU stays on `einsum` (~1.0x) to avoid
small-matrix BmmBackward regressions observed in CPU Eager fwd+bwd.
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

from qqtools.o3 import nn as qnn


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _bench_ms(fn, device: torch.device, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0 / iters


def naive_roundtrip(coeffs: torch.Tensor, synthesis: torch.Tensor, analysis: torch.Tensor) -> torch.Tensor:
    """Textbook ``torch.einsum`` S^2 synthesis + quadrature analysis roundtrip."""
    grid_vals = torch.einsum("bai,...ic->...bac", synthesis, coeffs)
    return torch.einsum("bai,...bac->...ic", analysis, grid_vals)


def verify_parity(device: torch.device) -> None:
    torch.manual_seed(0)
    grid = qnn.S2Grid(lmax=4, mmax=2, dtype=torch.float64, device=device)
    m_dim = grid.synthesis.shape[-1]
    for shape in [(m_dim, 16), (32, m_dim, 16), (4, 8, m_dim, 16)]:
        x_ref = torch.randn(shape, dtype=torch.float64, device=device, requires_grad=True)
        x_opt = x_ref.detach().clone().requires_grad_(True)
        y_ref = naive_roundtrip(x_ref, grid.synthesis, grid.analysis)
        y_opt = grid.from_grid(grid.to_grid(x_opt))
        assert torch.allclose(y_opt, y_ref, atol=1e-12, rtol=1e-12), f"fwd diff={(y_opt-y_ref).abs().max()}"
        y_ref.square().sum().backward()
        y_opt.square().sum().backward()
        assert torch.allclose(x_opt.grad, x_ref.grad, atol=1e-12, rtol=1e-12), (
            f"bwd diff={(x_opt.grad-x_ref.grad).abs().max()}"
        )
    print("FP64 fwd+bwd parity (2D/3D/4D): PASS", flush=True)


def run_ab(device: torch.device, dtype: torch.dtype, run_compile: bool, warmup: int, iters: int) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dt_name = "FP32 (TF32=off)" if dtype == torch.float32 else "FP64"
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"\n### A/B: naive einsum S2Grid vs qqtools.o3.nn.S2Grid ({dev_name}, {dt_name})\n", flush=True)
    verify_parity(device)

    cases = (
        [
            (512, 3, 3, 256),
            (1355, 3, 3, 256),
            (5000, 2, 2, 128),
            (5000, 3, 3, 128),
            (5000, 4, 2, 64),
        ]
        if device.type == "cuda"
        else [
            (256, 3, 3, 128),
            (1024, 3, 3, 128),
            (1024, 4, 2, 64),
        ]
    )

    print("\n| Case | Eager einsum (ms) | Eager opt (ms) | Eager speedup | Comp einsum (ms) | Comp opt (ms) | Comp speedup |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")

    for N, lmax, mmax, C in cases:
        torch._dynamo.reset()
        torch.manual_seed(0)
        grid = qnn.S2Grid(lmax=lmax, mmax=mmax, device=device, dtype=dtype)
        x = torch.randn(N, grid.synthesis.shape[-1], C, device=device, dtype=dtype, requires_grad=True)

        f_ref = lambda t, s=grid.synthesis, a=grid.analysis: naive_roundtrip(t, s, a)
        f_opt = lambda t, g=grid: g.from_grid(g.to_grid(t))
        c_ref = torch.compile(f_ref) if run_compile else None
        c_opt = torch.compile(f_opt) if run_compile else None

        def fwd(fn):
            with torch.no_grad():
                fn(x)

        def fb(fn):
            x.grad = None
            fn(x).sum().backward()

        for phase, runner in [("fwd", fwd), ("f+b", fb)]:
            er = _bench_ms(lambda f=f_ref, r=runner: r(f), device, warmup, iters)
            eo = _bench_ms(lambda f=f_opt, r=runner: r(f), device, warmup, iters)
            if run_compile:
                cr = _bench_ms(lambda f=c_ref, r=runner: r(f), device, warmup, iters)
                co = _bench_ms(lambda f=c_opt, r=runner: r(f), device, warmup, iters)
                c_cols = f"`{cr:.3f}` | `{co:.3f}` | **{cr / co:.2f}x**"
            else:
                c_cols = "— | — | —"
            print(
                f"| {phase} N={N} l={lmax} m={mmax} C={C} | `{er:.3f}` | `{eo:.3f}` | **{er / eo:.2f}x** | {c_cols} |",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B benchmark: naive einsum vs qqtools.o3.nn.S2Grid.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["fp32", "fp64"], default="fp32")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()
    dtype = torch.float32 if args.dtype == "fp32" else torch.float64
    run_ab(torch.device(args.device), dtype, run_compile=not args.no_compile, warmup=args.warmup, iters=args.iters)


if __name__ == "__main__":
    main()
