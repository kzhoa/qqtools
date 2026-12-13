"""Focused eager vs ``torch.compile`` benchmark suite for ``qqtools.o3.nn.CGTP``.

Covers ``mode in {'uvu', 'uuu', 'uvw'}`` across ``weighting in {'learned', 'external', 'none'}``,
single- and multi-block ``irreps_in2``, ``lmax=2..4``, varying channel widths and batch sizes,
plus forward/backward latency and CUDA Peak VRAM.

Run manually on target hardware:
    CUDA_VISIBLE_DEVICES=0 python perf/speed/qo3/bench_cgtp.py
    CUDA_VISIBLE_DEVICES=0 python perf/speed/qo3/bench_cgtp.py --dtype fp64
    CUDA_VISIBLE_DEVICES=0 python perf/speed/qo3/bench_cgtp.py --only uvw
    CUDA_VISIBLE_DEVICES="" python perf/speed/qo3/bench_cgtp.py --device cpu --no-compile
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


def _ir(lmax: int, c: int) -> str:
    return "+".join(f"{c}x{l}{'e' if l % 2 == 0 else 'o'}" for l in range(lmax + 1))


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


def _run_case(
    label: str,
    ir1: str,
    ir2: str,
    iro: str,
    *,
    mode: str,
    weighting: str,
    N: int,
    device: torch.device,
    dtype: torch.dtype,
    run_compile: bool,
    warmup: int,
    iters: int,
) -> list[tuple[str, float, float | None, float | None]]:
    torch._dynamo.reset()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    torch.manual_seed(0)
    tp = qnn.CGTP(ir1, ir2, iro, mode=mode, weighting=weighting, device=device, dtype=dtype)
    x1 = torch.randn(N, tp.mdim_in1, tp.c_in1, device=device, dtype=dtype, requires_grad=True)
    x2 = torch.randn(N, tp.mdim_in2, tp.c_in2, device=device, dtype=dtype, requires_grad=True)
    w = (
        torch.randn(N, tp.weight_numel, device=device, dtype=dtype, requires_grad=True)
        if weighting == "external"
        else None
    )
    tp_c = torch.compile(tp) if run_compile else None

    def fwd_step(fn):
        with torch.no_grad():
            if w is not None:
                fn(x1, x2, weight=w)
            else:
                fn(x1, x2)

    def fb_step(fn):
        x1.grad = x2.grad = None
        if w is not None:
            w.grad = None
        if tp.weight is not None:
            tp.weight.grad = None
        out = fn(x1, x2, weight=w) if w is not None else fn(x1, x2)
        out.sum().backward()

    e_fwd = _bench_ms(lambda: fwd_step(tp), device, warmup, iters)
    c_fwd = _bench_ms(lambda: fwd_step(tp_c), device, warmup, iters) if tp_c is not None else None

    vram_fb = _measure_vram_mb(lambda: fb_step(tp), device) if device.type == "cuda" else None
    e_fb = _bench_ms(lambda: fb_step(tp), device, warmup, iters)
    c_fb = _bench_ms(lambda: fb_step(tp_c), device, warmup, iters) if tp_c is not None else None

    return [
        (f"{label} (N={N}) fwd", e_fwd, c_fwd, None),
        (f"{label} (N={N}) f+b", e_fb, c_fb, vram_fb),
    ]


def bench_uvu(device: torch.device, dtype: torch.dtype, run_compile: bool, warmup: int, iters: int) -> None:
    rows = []
    if device.type == "cuda":
        specs = [
            ("uvu ext l2 C=128 C2=1", _ir(2, 128), _ir(2, 1), _ir(2, 128), "external", 20000),
            ("uvu ext l3 C=64 C2=1", _ir(3, 64), _ir(3, 1), _ir(3, 64), "external", 10000),
            ("uvu none l3 C=128 C2=1", _ir(3, 128), _ir(3, 1), _ir(3, 128), "none", 10000),
            ("uvu learned l2 C1=64 C2=64", _ir(2, 64), _ir(2, 64), _ir(2, 64), "learned", 4000),
        ]
    else:
        specs = [
            ("uvu ext l2 C=64 C2=1", _ir(2, 64), _ir(2, 1), _ir(2, 64), "external", 512),
            ("uvu none l3 C=64 C2=1", _ir(3, 64), _ir(3, 1), _ir(3, 64), "none", 512),
            ("uvu learned l2 C1=32 C2=32", _ir(2, 32), _ir(2, 32), _ir(2, 32), "learned", 256),
        ]
    for label, ir1, ir2, iro, wmode, N in specs:
        rows.extend(
            _run_case(
                label, ir1, ir2, iro, mode="uvu", weighting=wmode, N=N,
                device=device, dtype=dtype, run_compile=run_compile, warmup=warmup, iters=iters,
            )
        )
    _print_table("CGTP mode='uvu'", rows, device.type == "cuda")


def bench_uuu(device: torch.device, dtype: torch.dtype, run_compile: bool, warmup: int, iters: int) -> None:
    rows = []
    if device.type == "cuda":
        specs = [
            ("uuu learned l2 C=128", _ir(2, 128), _ir(2, 128), _ir(2, 128), "learned", 10000),
            ("uuu none l3 C=64", _ir(3, 64), _ir(3, 64), _ir(3, 64), "none", 5000),
            ("uuu ext l2 C=64", _ir(2, 64), _ir(2, 64), _ir(2, 64), "external", 10000),
        ]
    else:
        specs = [
            ("uuu learned l2 C=64", _ir(2, 64), _ir(2, 64), _ir(2, 64), "learned", 512),
            ("uuu none l3 C=32", _ir(3, 32), _ir(3, 32), _ir(3, 32), "none", 512),
        ]
    for label, ir1, ir2, iro, wmode, N in specs:
        rows.extend(
            _run_case(
                label, ir1, ir2, iro, mode="uuu", weighting=wmode, N=N,
                device=device, dtype=dtype, run_compile=run_compile, warmup=warmup, iters=iters,
            )
        )
    _print_table("CGTP mode='uuu'", rows, device.type == "cuda")


def bench_uvw(device: torch.device, dtype: torch.dtype, run_compile: bool, warmup: int, iters: int) -> None:
    rows = []
    if device.type == "cuda":
        n_heavy = 2000 if dtype == torch.float64 else 8000
        specs = [
            ("uvw learned e2 o=1 128->512", _ir(3, 128), "1x1o", _ir(3, 512), "learned", n_heavy),
            ("uvw learned e2 o=2 64->512", _ir(3, 64), "1x2e", _ir(3, 512), "learned", n_heavy),
            ("uvw learned l2 multi 128->128", _ir(2, 128), _ir(2, 1), _ir(2, 128), "learned", 5000),
            ("uvw learned l3 multi 64->64", _ir(3, 64), _ir(3, 1), _ir(3, 64), "learned", 2000),
            ("uvw learned l4 multi 32->32", _ir(4, 32), _ir(4, 1), _ir(4, 32), "learned", 2000),
            ("uvw learned l4 single 64->128", _ir(4, 64), "1x1o", _ir(4, 128), "learned", 5000),
            ("uvw learned shrink l2 256->32", _ir(2, 256), _ir(2, 1), _ir(2, 32), "learned", 5000),
            ("uvw learned scalar l3 128->128", _ir(3, 128), _ir(3, 1), "128x0e", "learned", 5000),
            ("uvw ext l2 C=32->32", _ir(2, 32), _ir(2, 1), _ir(2, 32), "external", 2000),
        ]
    else:
        specs = [
            ("uvw learned e2 o=1 128->512", _ir(3, 128), "1x1o", _ir(3, 512), "learned", 256),
            ("uvw learned l2 multi 128->128", _ir(2, 128), _ir(2, 1), _ir(2, 128), "learned", 512),
            ("uvw learned l3 multi 64->64", _ir(3, 64), _ir(3, 1), _ir(3, 64), "learned", 256),
            ("uvw learned shrink l2 256->32", _ir(2, 256), _ir(2, 1), _ir(2, 32), "learned", 512),
        ]
    for label, ir1, ir2, iro, wmode, N in specs:
        rows.extend(
            _run_case(
                label, ir1, ir2, iro, mode="uvw", weighting=wmode, N=N,
                device=device, dtype=dtype, run_compile=run_compile, warmup=warmup, iters=iters,
            )
        )
    _print_table("CGTP mode='uvw'", rows, device.type == "cuda")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark qqtools.o3.nn.CGTP across modes and topologies.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["fp32", "fp64"], default="fp32")
    parser.add_argument("--only", nargs="+", default=["all"], choices=["all", "uvu", "uuu", "uvw"])
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device(args.device)
    dtype = torch.float32 if args.dtype == "fp32" else torch.float64
    dt_name = "FP32 (TF32=off)" if dtype == torch.float32 else "FP64"
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"\n### qqtools.o3.nn.CGTP Benchmark ({dev_name}, {dt_name})", flush=True)

    selected = set(args.only)
    run_all = "all" in selected
    run_compile = not args.no_compile
    if run_all or "uvu" in selected:
        bench_uvu(device, dtype, run_compile, args.warmup, args.iters)
    if run_all or "uuu" in selected:
        bench_uuu(device, dtype, run_compile, args.warmup, args.iters)
    if run_all or "uvw" in selected:
        bench_uvw(device, dtype, run_compile, args.warmup, args.iters)


if __name__ == "__main__":
    main()
