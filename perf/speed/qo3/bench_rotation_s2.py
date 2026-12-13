"""Focused eager vs ``torch.compile`` benchmark suite for ``qqtools.o3`` rotations & S^2 grids.

Covers:
  - ``wigner_D`` (batched SO(3) rotation matrices, dual-chart + analytic l=0,1)
  - ``wigner_D_yxy`` (Y-X-Y Euler angles)
  - ``qF.edge_wigner_D`` (edge-local rotation pairs across lmax/mmax/E)
  - ``nn.S2Grid`` (to_grid / from_grid roundtrip across lmax/mmax/N/C)

Run manually on target hardware:
    CUDA_VISIBLE_DEVICES=0 python perf/speed/qo3/bench_rotation_s2.py
    CUDA_VISIBLE_DEVICES=0 python perf/speed/qo3/bench_rotation_s2.py --dtype fp64
    CUDA_VISIBLE_DEVICES="" python perf/speed/qo3/bench_rotation_s2.py --device cpu --no-compile
    CUDA_VISIBLE_DEVICES=0 python perf/speed/qo3/bench_rotation_s2.py --only edge s2grid
"""

from __future__ import annotations

import argparse
import gc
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


def _bench_ms(fn, device: torch.device, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0 / iters


def _measure_vram_mb(step_fn, device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    step_fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    return (peak - base) / (1024.0 * 1024.0)


def _print_table(title: str, rows: list[tuple[str, float, float | None, float | None]], is_cuda: bool) -> None:
    print(f"\n#### {title}\n", flush=True)
    if is_cuda:
        print("| Case | Eager (ms) | `torch.compile` (ms) | Speedup | Peak VRAM (MB) |")
        print("| :--- | ---: | ---: | ---: | ---: |")
    else:
        print("| Case | Eager (ms) | `torch.compile` (ms) | Speedup |")
        print("| :--- | ---: | ---: | ---: |")
    for label, e_ms, c_ms, vram in rows:
        if c_ms is None:
            c_str, sp_str = "—", "—"
        else:
            c_str, sp_str = f"`{c_ms:.3f}`", f"**{e_ms / c_ms:.2f}x**"
        if is_cuda:
            v_str = f"`{vram:.1f}`" if vram is not None else "—"
            print(f"| {label} | `{e_ms:.3f}` | {c_str} | {sp_str} | {v_str} |")
        else:
            print(f"| {label} | `{e_ms:.3f}` | {c_str} | {sp_str} |")


def _run_pair(
    label: str,
    eager_fn,
    comp_fn,
    device: torch.device,
    warmup: int,
    iters: int,
    *,
    measure_vram: bool = False,
) -> tuple[str, float, float | None, float | None]:
    vram = _measure_vram_mb(eager_fn, device) if (measure_vram and device.type == "cuda") else None
    e_ms = _bench_ms(eager_fn, device, warmup, iters)
    c_ms = _bench_ms(comp_fn, device, warmup, iters) if comp_fn is not None else None
    return (label, e_ms, c_ms, vram)


def bench_wigner(device: torch.device, dtype: torch.dtype, run_compile: bool, warmup: int, iters: int) -> None:
    rows = []
    e_sizes = [2000, 20000] if device.type == "cuda" else [512, 2000]
    for E in e_sizes:
        for lmax in (2, 4, 6):
            torch._dynamo.reset()
            torch.manual_seed(0)
            a = torch.rand(E, device=device, dtype=dtype, requires_grad=True)
            b = torch.rand(E, device=device, dtype=dtype, requires_grad=True)
            g = torch.rand(E, device=device, dtype=dtype, requires_grad=True)

            def yxy_fn(al, be, ga, lm=lmax):
                return [qo3.wigner_D_yxy(l, al, be, ga) for l in range(lm + 1)]

            yxy_c = torch.compile(yxy_fn) if run_compile else None

            def yxy_fb(fn):
                a.grad = b.grad = g.grad = None
                sum(D.sum() for D in fn(a, b, g)).backward()

            rows.append(
                _run_pair(
                    f"wigner_D_yxy l=0..{lmax} E={E} fwd",
                    lambda fn=yxy_fn: _no_grad_call(fn, a, b, g),
                    (lambda fn=yxy_c: _no_grad_call(fn, a, b, g)) if yxy_c is not None else None,
                    device,
                    warmup,
                    iters,
                )
            )
            rows.append(
                _run_pair(
                    f"wigner_D_yxy l=0..{lmax} E={E} f+b",
                    lambda fn=yxy_fn: yxy_fb(fn),
                    (lambda fn=yxy_c: yxy_fb(fn)) if yxy_c is not None else None,
                    device,
                    warmup,
                    iters,
                    measure_vram=True,
                )
            )

            R = qo3.rotations.random_rotation(E, device=device, dtype=dtype).requires_grad_(True)

            def wd_fn(mat, lm=lmax):
                return [qo3.wigner_D(l, mat) for l in range(lm + 1)]

            wd_c = torch.compile(wd_fn) if run_compile else None

            def wd_fb(fn):
                R.grad = None
                sum(D.sum() for D in fn(R)).backward()

            rows.append(
                _run_pair(
                    f"wigner_D(R) l=0..{lmax} E={E} fwd",
                    lambda fn=wd_fn: _no_grad_call(fn, R),
                    (lambda fn=wd_c: _no_grad_call(fn, R)) if wd_c is not None else None,
                    device,
                    warmup,
                    iters,
                )
            )
            rows.append(
                _run_pair(
                    f"wigner_D(R) l=0..{lmax} E={E} f+b",
                    lambda fn=wd_fn: wd_fb(fn),
                    (lambda fn=wd_c: wd_fb(fn)) if wd_c is not None else None,
                    device,
                    warmup,
                    iters,
                    measure_vram=True,
                )
            )
    _print_table("Wigner-D (Y-X-Y & SO(3) matrix)", rows, device.type == "cuda")


def bench_edge_wigner(device: torch.device, dtype: torch.dtype, run_compile: bool, warmup: int, iters: int) -> None:
    rows = []
    cases = (
        [(2000, 2, 2), (20000, 3, 2), (20000, 4, 2), (20000, 6, 2)]
        if device.type == "cuda"
        else [(512, 2, 2), (2000, 3, 2), (2000, 4, 2)]
    )
    for E, lmax, mmax in cases:
        torch._dynamo.reset()
        torch.manual_seed(0)
        ev = torch.randn(E, 3, device=device, dtype=dtype, requires_grad=True)
        fn_e = lambda v, lm=lmax, mm=mmax: qF.edge_wigner_D(v, lm, mmax=mm)
        fn_c = torch.compile(fn_e) if run_compile else None

        def fb(fn):
            ev.grad = None
            tl, tg = fn(ev)
            (tl.sum() + tg.sum()).backward()

        rows.append(
            _run_pair(
                f"edge_wigner_D E={E} l={lmax} m={mmax} fwd",
                lambda f=fn_e: _no_grad_call(f, ev),
                (lambda f=fn_c: _no_grad_call(f, ev)) if fn_c is not None else None,
                device,
                warmup,
                iters,
            )
        )
        rows.append(
            _run_pair(
                f"edge_wigner_D E={E} l={lmax} m={mmax} f+b",
                lambda f=fn_e: fb(f),
                (lambda f=fn_c: fb(f)) if fn_c is not None else None,
                device,
                warmup,
                iters,
                measure_vram=True,
            )
        )
    _print_table("qF.edge_wigner_D", rows, device.type == "cuda")


def bench_s2grid(device: torch.device, dtype: torch.dtype, run_compile: bool, warmup: int, iters: int) -> None:
    rows = []
    cases = (
        [
            (512, 3, 3, 256),
            (1355, 3, 3, 256),
            (5000, 2, 2, 128),
            (5000, 3, 3, 128),
            (5000, 4, 2, 64),
            (10000, 4, 2, 128),
        ]
        if device.type == "cuda"
        else [
            (256, 3, 3, 128),
            (1024, 3, 3, 128),
            (1024, 4, 2, 64),
        ]
    )
    for N, lmax, mmax, C in cases:
        torch._dynamo.reset()
        torch.manual_seed(0)
        grid = qnn.S2Grid(lmax=lmax, mmax=mmax, device=device, dtype=dtype)
        x = torch.randn(N, grid.synthesis.shape[-1], C, device=device, dtype=dtype, requires_grad=True)
        rt_e = lambda t, g=grid: g.from_grid(g.to_grid(t))
        rt_c = torch.compile(rt_e) if run_compile else None

        def fb(fn):
            x.grad = None
            fn(x).sum().backward()

        rows.append(
            _run_pair(
                f"S2Grid N={N} l={lmax} m={mmax} C={C} fwd",
                lambda f=rt_e: _no_grad_call(f, x),
                (lambda f=rt_c: _no_grad_call(f, x)) if rt_c is not None else None,
                device,
                warmup,
                iters,
            )
        )
        rows.append(
            _run_pair(
                f"S2Grid N={N} l={lmax} m={mmax} C={C} f+b",
                lambda f=rt_e: fb(f),
                (lambda f=rt_c: fb(f)) if rt_c is not None else None,
                device,
                warmup,
                iters,
                measure_vram=True,
            )
        )
    _print_table("nn.S2Grid roundtrip", rows, device.type == "cuda")


def _no_grad_call(fn, *args):
    with torch.no_grad():
        return fn(*args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark qqtools.o3 rotation & S2Grid primitives.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["fp32", "fp64"], default="fp32")
    parser.add_argument("--only", nargs="+", default=["all"], choices=["all", "wigner", "edge", "s2grid"])
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=25)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device(args.device)
    dtype = torch.float32 if args.dtype == "fp32" else torch.float64
    dt_name = "FP32 (TF32=off)" if dtype == torch.float32 else "FP64"
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"\n### qqtools.o3 Rotation & S2Grid Benchmark ({dev_name}, {dt_name})", flush=True)

    selected = set(args.only)
    run_all = "all" in selected
    run_compile = not args.no_compile
    if run_all or "wigner" in selected:
        bench_wigner(device, dtype, run_compile, args.warmup, args.iters)
    if run_all or "edge" in selected:
        bench_edge_wigner(device, dtype, run_compile, args.warmup, args.iters)
    if run_all or "s2grid" in selected:
        bench_s2grid(device, dtype, run_compile, args.warmup, args.iters)


if __name__ == "__main__":
    main()
