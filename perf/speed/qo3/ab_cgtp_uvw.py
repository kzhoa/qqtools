"""A/B benchmark: textbook path-by-path CG loop vs ``qqtools.o3.nn.CGTP`` (mode='uvw', c_in2=1).

Validates both FP64 forward+backward numerical parity and Eager / ``torch.compile``
speedups + CUDA Peak VRAM of ``qqtools.o3.nn.CGTP`` (zero-copy per-output-bucket
2D GEMM fast path on CUDA) against the unoptimized physical-intuition reference that
contracts each ``(i1, i2, i_out)`` Clebsch-Gordan path individually and accumulates.

Run manually on target hardware:
    CUDA_VISIBLE_DEVICES=0 python perf/speed/qo3/ab_cgtp_uvw.py
    CUDA_VISIBLE_DEVICES=0 python perf/speed/qo3/ab_cgtp_uvw.py --dtype fp64
    CUDA_VISIBLE_DEVICES="" python perf/speed/qo3/ab_cgtp_uvw.py --device cpu --no-compile

Reference snapshot (NVIDIA H800, strict FP32 TF32=off & FP64; ratio = naive / opt, >1.0x faster):

| Case (FP32 / FP64 N)       | FP32 E:f+b | FP32 C:f+b | FP32 VRAM | FP64 E:f+b | FP64 C:f+b | FP64 VRAM |
| :------------------------- | ---------: | ---------: | --------: | ---------: | ---------: | --------: |
| e2_o1 128->512 (8k / 2k)   |      1.08x |      1.10x |     0.80x |      1.09x |      1.09x |     0.80x |
| e2_o2 64->512 (8k / 2k)    |      1.93x |      1.54x |     0.73x |      1.12x |      1.11x |     0.74x |
| l2_multi 128->128 (10k/8k) |      1.99x |      1.55x |     1.12x |      1.42x |      1.40x |     1.11x |
| l3_multi 64->64 (8k / 2k)  |      7.79x |      2.55x |     1.26x |      1.87x |      1.70x |     1.29x |
| l4_multi 32->32 (8k / 2k)  |     12.03x |      6.14x |     1.53x |      3.42x |      2.05x |     1.51x |
| l4_single 64->128 (10k/8k) |      1.32x |      0.94x |     0.87x |      1.15x |      1.17x |     0.87x |
| shrink_l2 256->32 (10k/8k) |      4.00x |      2.37x |     1.27x |      1.80x |      1.78x |     1.27x |
| scalar_l3 128->128(10k/8k) |      4.69x |      1.42x |     0.52x |      1.00x |      1.00x |     1.00x |
| smallC_l2 16->16 (10k/8k)  |      4.33x |      2.63x |     1.25x |      3.35x |      3.26x |     1.24x |
| sparse_l3 64->64 (10k/8k)  |      1.45x |      1.27x |     1.05x |      1.31x |      1.35x |     1.06x |

Notes:
- Forward speedups on H800 are 1.27x-4.09x (FP32 Eager), 1.18x-3.40x (FP32 compile),
  and 1.00x-3.70x (FP64 Eager/compile).
- `scalar_l3` in FP64 intentionally falls back to the pathwise loop (`_uvw_allow_fp64=False`)
  to avoid compute-bound dense zero-block FLOPs.
- CPU stays on the pathwise loop to avoid L2-cache spill regressions under BmmBackward.
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

_SRC = Path(__file__).resolve().parents[3] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qqtools.o3 import nn as qnn
from qqtools.o3.core.wigner import wigner_3j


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


def _measure_vram_mb(mod: nn.Module, x1: torch.Tensor, x2: torch.Tensor, device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    x1.grad = x2.grad = mod.weight.grad = None
    y = mod(x1, x2)
    y.sum().backward()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    del y
    x1.grad = x2.grad = mod.weight.grad = None
    return (peak - base) / (1024.0 * 1024.0)


class NaivePathwiseCGTP(nn.Module):
    """Textbook unoptimized path-by-path Clebsch-Gordan contraction for mode='uvw', c_in2=1."""

    def __init__(self, ref: qnn.CGTP):
        super().__init__()
        self.irreps_in1 = ref.irreps_in1
        self.irreps_in2 = ref.irreps_in2
        self.irreps_out = ref.irreps_out
        self.paths = ref.paths
        self._slices_in1 = ref._slices_in1
        self._slices_in2 = ref._slices_in2
        self.c_in1, self.c_out = ref.c_in1, ref.c_out
        self.mdim_in1, self.mdim_in2, self.mdim_out = ref.mdim_in1, ref.mdim_in2, ref.mdim_out
        self.weight = nn.Parameter(ref.weight.detach().clone())

        count_per_out: dict[int, int] = {}
        for _, _, k in ref.paths:
            count_per_out[k] = count_per_out.get(k, 0) + 1
        dtype, device = ref.weight.dtype, ref.weight.device

        self._meta: list[tuple[int, int, int, int, int, str]] = []
        for idx, (i1, i2, i_out) in enumerate(ref.paths):
            l1 = self.irreps_in1[i1].ir.l
            l2 = self.irreps_in2[i2].ir.l
            l3 = self.irreps_out[i_out].ir.l
            d1, d2, d3 = 2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1
            alpha = math.sqrt(d3)
            if ref.path_normalization:
                alpha /= math.sqrt(count_per_out[i_out] * self.c_in1)
            cg = (wigner_3j(l1, l2, l3, dtype=torch.float64, device="cpu") * alpha).permute(1, 2, 0).contiguous()
            buf_name = f"_cg_{idx}"
            self.register_buffer(buf_name, cg.view(d2, d3 * d1).to(dtype=dtype, device=device), persistent=False)
            self._meta.append((i1, i2, i_out, d1, d3, buf_name))

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        lead = torch.broadcast_shapes(x1.shape[:-2], x2.shape[:-2])
        x1_b = x1.expand(*lead, self.mdim_in1, self.c_in1)
        x2_b = x2.expand(*lead, self.mdim_in2, 1)
        in1_blocks = [x1_b[..., sl, :] for sl in self._slices_in1]
        in2_blocks = [x2_b[..., sl, :] for sl in self._slices_in2]
        path_weights = self.weight.unbind(dim=0)
        accum: list[torch.Tensor | None] = [None] * len(self.irreps_out)

        for idx, (i1, i2, i_out, d1, d3, buf_name) in enumerate(self._meta):
            a = in1_blocks[i1]
            b = in2_blocks[i2]
            cg_pack = getattr(self, buf_name)
            m = torch.matmul(b[..., 0], cg_pack).unflatten(-1, (d3, d1))
            geom = torch.matmul(m, a)
            val = torch.matmul(geom, path_weights[idx][..., :, 0, :])
            prev = accum[i_out]
            accum[i_out] = val if prev is None else prev + val

        out_blocks = [
            x1.new_zeros((*lead, ir_out.dim, self.c_out)) if val is None else val
            for val, (_, ir_out) in zip(accum, self.irreps_out)
        ]
        return torch.cat(out_blocks, dim=-2)


def _ir(lmax: int, c: int) -> str:
    return "+".join(f"{c}x{l}{'e' if l % 2 == 0 else 'o'}" for l in range(lmax + 1))


def build_specs(device: torch.device, dtype: torch.dtype):
    if device.type == "cpu":
        n_std, n_heavy = 256, 128
    elif dtype == torch.float64:
        n_std, n_heavy = 8000, 2000
    else:
        n_std, n_heavy = 10000, 8000

    sparse_p = [(0, 0, 0), (1, 0, 1), (2, 0, 2), (3, 0, 3), (2, 2, 2), (3, 3, 2)]
    return [
        ("e2_o1 128->512", _ir(3, 128), "1x1o", _ir(3, 512), None, n_heavy),
        ("e2_o2 64->512", _ir(3, 64), "1x2e", _ir(3, 512), None, n_heavy),
        ("l2_multi 128->128", _ir(2, 128), _ir(2, 1), _ir(2, 128), None, n_std),
        ("l3_multi 64->64", _ir(3, 64), _ir(3, 1), _ir(3, 64), None, n_heavy),
        ("l4_multi 32->32", _ir(4, 32), _ir(4, 1), _ir(4, 32), None, n_heavy),
        ("l4_single 64->128", _ir(4, 64), "1x1o", _ir(4, 128), None, n_std),
        ("shrink_l2 256->32", _ir(2, 256), _ir(2, 1), _ir(2, 32), None, n_std),
        ("scalar_l3 128->128", _ir(3, 128), _ir(3, 1), "128x0e", None, n_std),
        ("smallC_l2 16->16", _ir(2, 16), _ir(2, 1), _ir(2, 16), None, n_std),
        ("sparse_l3 64->64", _ir(3, 64), _ir(3, 1), _ir(3, 64), sparse_p, n_std),
    ]


def verify_parity(device: torch.device, specs) -> None:
    torch.manual_seed(0)
    for name, ir1, ir2, iro, paths, _ in specs:
        opt = qnn.CGTP(ir1, ir2, iro, mode="uvw", weighting="learned", paths=paths, device=device, dtype=torch.float64)
        naive = NaivePathwiseCGTP(opt)
        x1_n = torch.randn(7, opt.mdim_in1, opt.c_in1, device=device, dtype=torch.float64, requires_grad=True)
        x2_n = torch.randn(7, opt.mdim_in2, 1, device=device, dtype=torch.float64, requires_grad=True)
        x1_o = x1_n.detach().clone().requires_grad_(True)
        x2_o = x2_n.detach().clone().requires_grad_(True)
        y_n = naive(x1_n, x2_n)
        y_o = opt(x1_o, x2_o)
        g_out = torch.randn_like(y_n)
        y_n.backward(g_out)
        y_o.backward(g_out)
        assert torch.allclose(y_o, y_n, atol=1e-11, rtol=1e-11), f"{name} fwd"
        assert torch.allclose(x1_o.grad, x1_n.grad, atol=1e-11, rtol=1e-11), f"{name} gx1"
        assert torch.allclose(x2_o.grad, x2_n.grad, atol=1e-11, rtol=1e-11), f"{name} gx2"
        assert torch.allclose(opt.weight.grad, naive.weight.grad, atol=1e-11, rtol=1e-11), f"{name} gw"
    print(f"FP64 fwd+bwd parity across all {len(specs)} topologies: PASS", flush=True)


def run_ab(device: torch.device, dtype: torch.dtype, run_compile: bool, warmup: int, iters: int) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dt_name = "FP32 (TF32=off)" if dtype == torch.float32 else "FP64"
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"\n### A/B: naive pathwise CGTP vs qqtools.o3.nn.CGTP ({dev_name}, {dt_name})\n", flush=True)

    specs = build_specs(device, dtype)
    verify_parity(device, specs)

    is_cuda = device.type == "cuda"
    if is_cuda:
        print(
            "\n| Case | Mode | Naive (ms) | Opt (ms) | Eager x | Comp Naive | Comp Opt | Comp x | VRAM naive/opt (MB) |"
        )
        print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    else:
        print("\n| Case | Mode | Naive (ms) | Opt (ms) | Eager x | Comp Naive | Comp Opt | Comp x |")
        print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")

    for name, ir1, ir2, iro, paths, N in specs:
        torch._dynamo.reset()
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

        torch.manual_seed(42)
        opt = qnn.CGTP(ir1, ir2, iro, mode="uvw", weighting="learned", paths=paths, device=device, dtype=dtype)
        naive = NaivePathwiseCGTP(opt)
        x1 = torch.randn(N, opt.mdim_in1, opt.c_in1, device=device, dtype=dtype, requires_grad=True)
        x2 = torch.randn(N, opt.mdim_in2, 1, device=device, dtype=dtype, requires_grad=True)

        c_naive = torch.compile(naive) if run_compile else None
        c_opt = torch.compile(opt) if run_compile else None

        v_n = _measure_vram_mb(naive, x1, x2, device) if is_cuda else 0.0
        v_o = _measure_vram_mb(opt, x1, x2, device) if is_cuda else 0.0

        def fwd(fn):
            with torch.no_grad():
                fn(x1, x2)

        def fb(fn, mod):
            x1.grad = x2.grad = mod.weight.grad = None
            fn(x1, x2).sum().backward()

        for phase in ("fwd", "f+b"):
            if phase == "fwd":
                en = _bench_ms(lambda: fwd(naive), device, warmup, iters)
                eo = _bench_ms(lambda: fwd(opt), device, warmup, iters)
                if run_compile:
                    cn = _bench_ms(lambda: fwd(c_naive), device, warmup, iters)
                    co = _bench_ms(lambda: fwd(c_opt), device, warmup, iters)
            else:
                en = _bench_ms(lambda: fb(naive, naive), device, warmup, iters)
                eo = _bench_ms(lambda: fb(opt, opt), device, warmup, iters)
                if run_compile:
                    cn = _bench_ms(lambda: fb(c_naive, naive), device, warmup, iters)
                    co = _bench_ms(lambda: fb(c_opt, opt), device, warmup, iters)

            c_cols = f"`{cn:.3f}` | `{co:.3f}` | **{cn / co:.2f}x**" if run_compile else "— | — | —"
            if is_cuda:
                v_col = f"`{v_n:.0f} / {v_o:.0f}` (`{v_o / max(1e-6, v_n):.2f}x`)" if phase == "f+b" else "—"
                print(
                    f"| {name} (N={N}) | {phase} | `{en:.3f}` | `{eo:.3f}` | **{en / eo:.2f}x** | {c_cols} | {v_col} |",
                    flush=True,
                )
            else:
                print(
                    f"| {name} (N={N}) | {phase} | `{en:.3f}` | `{eo:.3f}` | **{en / eo:.2f}x** | {c_cols} |",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B benchmark: naive pathwise CG loop vs qqtools.o3.nn.CGTP.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["fp32", "fp64"], default="fp32")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--iters", type=int, default=15)
    args = parser.parse_args()
    dtype = torch.float32 if args.dtype == "fp32" else torch.float64
    run_ab(torch.device(args.device), dtype, run_compile=not args.no_compile, warmup=args.warmup, iters=args.iters)


if __name__ == "__main__":
    main()
