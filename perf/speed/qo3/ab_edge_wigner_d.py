"""A/B benchmark: naive per-degree dual-chart Wigner-D vs ``qqtools.o3`` ``edge_wigner_D``.

Validates both FP64 forward+backward numerical parity and Eager / ``torch.compile``
speedups of the library implementation (shared dual-chart Euler decomposition +
analytic l=0,1 shortcuts) against the textbook unoptimized reference that evaluates
dual-chart ``wigner_D_yxy`` independently for every degree ``l = 0..lmax``.

Run manually on target hardware:
    CUDA_VISIBLE_DEVICES=0 python perf/speed/qo3/ab_edge_wigner_d.py
    CUDA_VISIBLE_DEVICES=0 python perf/speed/qo3/ab_edge_wigner_d.py --dtype fp64
    CUDA_VISIBLE_DEVICES="" python perf/speed/qo3/ab_edge_wigner_d.py --device cpu --no-compile

Reference snapshot (NVIDIA H800, strict FP32 TF32=off; ratio = naive / opt, >1.0x faster):

| Case               | Eager naive (ms) | Eager opt (ms) | Eager x | Comp naive (ms) | Comp opt (ms) | Comp x |
| :----------------- | ---------------: | -------------: | ------: | --------------: | ------------: | -----: |
| fwd E=2000 l=2 m=2 |            4.865 |          1.823 |   2.67x |           1.460 |         0.620 |  2.36x |
| f+b E=2000 l=2 m=2 |           40.962 |         19.183 |   2.14x |          12.324 |         4.948 |  2.49x |
| fwd E=20k  l=3 m=2 |            6.676 |          2.524 |   2.65x |           2.842 |         1.111 |  2.56x |
| f+b E=20k  l=3 m=2 |           38.616 |         22.833 |   1.69x |          12.216 |         5.128 |  2.38x |
| fwd E=20k  l=4 m=2 |            8.224 |          3.314 |   2.48x |           3.753 |         1.677 |  2.24x |
| f+b E=20k  l=4 m=2 |           46.383 |         24.968 |   1.86x |          20.777 |         8.762 |  2.37x |
| fwd E=20k  l=6 m=2 |           11.880 |          4.826 |   2.46x |           5.854 |         2.844 |  2.06x |
| f+b E=20k  l=6 m=2 |           63.397 |         39.939 |   1.59x |          22.078 |        12.571 |  1.76x |

CPU FP32 (OMP_NUM_THREADS=4, Eager): 1.67x-2.67x faster across E=512..2000, l=2..4.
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

from qqtools.o3.core.layout import order_major_index
from qqtools.o3.core.rotations import align_to_y, matrix_to_yxy
from qqtools.o3.core.wigner import _wigner_Rx_neg90, wigner_D_yxy
from qqtools.o3.nn import functional as qF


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


def naive_wigner_D(l: int, R: torch.Tensor) -> torch.Tensor:
    """Textbook unoptimized per-degree dual-chart Wigner-D (no shared Euler, no l=0,1 shortcuts)."""
    near_pole = R[..., 1, 1].abs() > 0.5
    rx_pos90 = R.new_tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    safe_equator = rx_pos90.expand_as(R)

    R_eq = torch.where(near_pole[..., None, None], safe_equator, R)
    D_eq = wigner_D_yxy(l, *matrix_to_yxy(R_eq))

    R_pol = torch.where(near_pole[..., None, None], R @ rx_pos90, safe_equator)
    D_pol = wigner_D_yxy(l, *matrix_to_yxy(R_pol)) @ _wigner_Rx_neg90(l, R.device, R.dtype)
    return torch.where(near_pole[..., None, None], D_pol, D_eq)


def naive_edge_wigner_D(
    edge_vec: torch.Tensor,
    lmax: int,
    *,
    mmax: int | None = None,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Textbook unoptimized ``edge_wigner_D`` evaluating ``naive_wigner_D`` independently per degree."""
    mmax_val = lmax if mmax is None else mmax
    R = align_to_y(edge_vec, eps=eps)
    full_dim = (lmax + 1) ** 2
    W = edge_vec.new_zeros((*edge_vec.shape[:-1], full_dim, full_dim))
    for l in range(lmax + 1):
        sl = slice(l * l, (l + 1) ** 2)
        W[..., sl, sl] = naive_wigner_D(l, R)
    idx = list(order_major_index(lmax, mmax_val))
    to_local = W[..., idx, :].contiguous()
    to_global = to_local.transpose(-1, -2).contiguous()
    return to_local, to_global


def verify_parity(device: torch.device) -> None:
    torch.manual_seed(0)
    v = torch.randn(32, 3, device=device, dtype=torch.float64)
    # Include exact poles to verify dual-chart parity at beta in {0, pi}
    v[0] = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=torch.float64)
    v[1] = torch.tensor([0.0, -1.0, 0.0], device=device, dtype=torch.float64)

    for lmax, mmax in [(1, 1), (4, 2), (6, 3)]:
        v_ref = v.clone().requires_grad_(True)
        v_opt = v.clone().requires_grad_(True)
        l_ref, g_ref = naive_edge_wigner_D(v_ref, lmax, mmax=mmax)
        l_opt, g_opt = qF.edge_wigner_D(v_opt, lmax, mmax=mmax)
        assert torch.allclose(l_opt, l_ref, atol=1e-12, rtol=1e-12), f"fwd diff={(l_opt-l_ref).abs().max()}"
        assert torch.allclose(g_opt, g_ref, atol=1e-12, rtol=1e-12), f"fwd diff={(g_opt-g_ref).abs().max()}"
        (l_ref.square().sum() + g_ref.square().sum()).backward()
        (l_opt.square().sum() + g_opt.square().sum()).backward()
        assert torch.allclose(v_opt.grad, v_ref.grad, atol=1e-12, rtol=1e-12), (
            f"bwd diff={(v_opt.grad-v_ref.grad).abs().max()}"
        )
    print("FP64 fwd+bwd parity (incl. exact poles): PASS", flush=True)


def run_ab(device: torch.device, dtype: torch.dtype, run_compile: bool, warmup: int, iters: int) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dt_name = "FP32 (TF32=off)" if dtype == torch.float32 else "FP64"
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"\n### A/B: naive edge_wigner_D vs qqtools.o3 ({dev_name}, {dt_name})\n", flush=True)
    verify_parity(device)

    cases = (
        [(2000, 2, 2), (20000, 3, 2), (20000, 4, 2), (20000, 6, 2)]
        if device.type == "cuda"
        else [(512, 2, 2), (2000, 3, 2), (2000, 4, 2)]
    )

    print("\n| Case | Eager naive (ms) | Eager opt (ms) | Eager speedup | Comp naive (ms) | Comp opt (ms) | Comp speedup |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")

    for E, lmax, mmax in cases:
        torch._dynamo.reset()
        torch.manual_seed(0)
        ev = torch.randn(E, 3, device=device, dtype=dtype, requires_grad=True)

        f_ref = lambda v, lm=lmax, mm=mmax: naive_edge_wigner_D(v, lm, mmax=mm)
        f_opt = lambda v, lm=lmax, mm=mmax: qF.edge_wigner_D(v, lm, mmax=mm)
        c_ref = torch.compile(f_ref) if run_compile else None
        c_opt = torch.compile(f_opt) if run_compile else None

        def fwd(fn):
            with torch.no_grad():
                fn(ev)

        def fb(fn):
            ev.grad = None
            tl, tg = fn(ev)
            (tl.sum() + tg.sum()).backward()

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
                f"| {phase} E={E} l={lmax} m={mmax} | `{er:.3f}` | `{eo:.3f}` | **{er / eo:.2f}x** | {c_cols} |",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B benchmark: naive vs qqtools.o3 edge_wigner_D.")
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
