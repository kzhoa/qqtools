"""Benchmark HybridMuon vs AdamW across wide-matrix and many-small-matrix regimes.

Measures:
  1. Wide rectangular dense regime (~72 matrices, 256x256 .. 3072x256)
  2. Launch-bound many-small-matrix regime (~130 matrices, 44..128)
  3. Separate steady-state finite-check overhead (pre-write params/state/grads +
     post-write state/directions/params, matching production checks) vs optimizer
     step latency (excluding random gradient generation from the timed window)
  4. Peak memory (CUDA when available)

Usage:
    PYTHONPATH=src python3 perf/speed/optim/bench_hybrid_muon.py --device auto --steps 20 --warmup 5
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

import torch
import torch.nn as nn

from qqtools.torch.optim import HybridMuon
from qqtools.torch.optim.hybrid_muon import (
    _MAX_NS_BUCKET_BYTES,
    _cuda_supports_native_bf16,
    _non_finite_flag_by_device,
    _work_dtype_for,
)


def _build_wide_workload(device: torch.device) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Representative ~72 wide 2D matrices (256..3072) plus auxiliary 1D/narrow params."""
    shapes = [(256, 256)] * 36 + [(1024, 256)] * 18 + [(256, 1024)] * 12 + [(3072, 256)] * 3 + [(256, 3072)] * 3
    muon_params = [nn.Parameter(torch.randn(*s, device=device)) for s in shapes]
    adamw_params = [nn.Parameter(torch.randn(256, device=device)) for _ in range(36)] + [
        nn.Parameter(torch.randn(1, 256, device=device)),
        nn.Parameter(torch.randn(3, 256, device=device)),
    ]
    return muon_params, adamw_params


def _build_many_small_workload(device: torch.device) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Representative ~130 small 2D matrices (44..128) plus auxiliary params."""
    shapes = [(44, 44)] * 40 + [(88, 44)] * 30 + [(44, 64)] * 30 + [(64, 64)] * 15 + [(128, 64)] * 15
    muon_params = [nn.Parameter(torch.randn(*s, device=device)) for s in shapes]
    adamw_params = [nn.Parameter(torch.randn(64, device=device)) for _ in range(40)] + [
        nn.Parameter(torch.randn(3, 44, device=device)),
    ]
    return muon_params, adamw_params


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_steady_state_finite_check_ms(
    muon_params: list[nn.Parameter],
    adamw_params: list[nn.Parameter],
    device: torch.device,
    *,
    steps: int,
    warmup: int,
) -> float:
    """Measure pre-write + post-write steady-state finite checks matching HybridMuon.step()."""
    m_copy = [nn.Parameter(p.detach().clone()) for p in muon_params]
    a_copy = [nn.Parameter(p.detach().clone()) for p in adamw_params]
    all_params = m_copy + a_copy
    opt = HybridMuon(
        [{"params": m_copy, "use_muon": True}, {"params": a_copy, "use_muon": False}],
        lr=1e-3,
        weight_decay=0.01,
    )
    for p in all_params:
        p.grad = torch.randn_like(p)
    opt.step()  # Materialize steady-state momentum_buffer / exp_avg / exp_avg_sq.
    # Mirror production chunked direction reduction: group Muon matrices by oriented shape and
    # cap stacked direction chunks at _MAX_NS_BUCKET_BYTES, reducing each chunk via abs().amax().
    oriented_buckets: dict[tuple[int, int], list[nn.Parameter]] = defaultdict(list)
    for p in m_copy:
        rows, cols = p.shape
        oriented_buckets[(cols, rows) if rows > cols else (rows, cols)].append(p)
    mock_direction_chunks: list[torch.Tensor] = []
    for oriented_shape, bucket in oriented_buckets.items():
        work_dtype = _work_dtype_for(bucket[0])
        bytes_per_mat = oriented_shape[0] * oriented_shape[1] * work_dtype.itemsize
        chunk_size = max(1, _MAX_NS_BUCKET_BYTES // max(1, bytes_per_mat))
        for start in range(0, len(bucket), chunk_size):
            chunk = bucket[start : start + chunk_size]
            if len(chunk) == 1:
                mock_direction_chunks.append(torch.randn_like(chunk[0], dtype=work_dtype))
            else:
                mock_direction_chunks.append(torch.randn(len(chunk), *oriented_shape, device=device, dtype=work_dtype))

    def _run_once() -> None:
        with torch.no_grad():
            # Pre-write check: params + existing state tensors + grads via production fused _foreach_norm(inf).
            pre_state: list[torch.Tensor] = []
            pre_grads: list[torch.Tensor] = []
            for p in all_params:
                pre_state.append(p)
                for val in opt.state[p].values():
                    if isinstance(val, torch.Tensor):
                        pre_state.append(val)
                pre_grads.append(p.grad)
            s_flags = _non_finite_flag_by_device(pre_state)
            g_flags = _non_finite_flag_by_device(pre_grads)
            for dev in s_flags.keys() | g_flags.keys():
                torch.stack((s_flags[dev], g_flags[dev])).tolist()

            # Post-write check: updated state + per-chunk scalar direction norms + rounded params.
            post_tensors: list[torch.Tensor] = []
            for p in m_copy:
                post_tensors.append(opt.state[p]["momentum_buffer"])
                post_tensors.append(p)
            for p in a_copy:
                post_tensors.append(opt.state[p]["exp_avg"])
                post_tensors.append(opt.state[p]["exp_avg_sq"])
                post_tensors.append(p)
            for dir_chunk in mock_direction_chunks:
                post_tensors.append(dir_chunk.abs().amax())
            for flag in _non_finite_flag_by_device(post_tensors).values():
                bool(flag.item())

    for _ in range(warmup):
        _run_once()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        _run_once()
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0 / steps


def _benchmark_optimizer(
    label: str,
    build_opt,
    muon_params: list[nn.Parameter],
    adamw_params: list[nn.Parameter],
    device: torch.device,
    *,
    steps: int,
    warmup: int,
) -> tuple[float, float]:
    m_copy = [nn.Parameter(p.detach().clone()) for p in muon_params]
    a_copy = [nn.Parameter(p.detach().clone()) for p in adamw_params]
    all_params = m_copy + a_copy
    fixed_grads = [torch.randn_like(p) for p in all_params]
    for p, g in zip(all_params, fixed_grads, strict=True):
        p.grad = g

    opt = build_opt(m_copy, a_copy)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup):
        opt.step()

    _sync(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.step()
    _sync(device)
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / steps
    peak_mb = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    print(f"  {label:30s}: {ms_per_step:8.3f} ms/step  (peak_cuda_mb={peak_mb:7.1f})")
    return ms_per_step, peak_mb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu"
    )
    print(f"Device: {device} (native_bf16={_cuda_supports_native_bf16(device)})")

    torch.manual_seed(0)
    for regime_name, builder in (
        ("wide_72_matrices", _build_wide_workload),
        ("many_small_130_matrices", _build_many_small_workload),
    ):
        muon_p, adamw_p = builder(device)
        total_elems = sum(p.numel() for p in muon_p + adamw_p)
        muon_elems = sum(p.numel() for p in muon_p)
        print(
            f"\n[{regime_name}] muon={len(muon_p)} tensors ({100.0 * muon_elems / total_elems:.2f}% elems), "
            f"adamw={len(adamw_p)} tensors, total_elems={total_elems:,}"
        )
        check_ms = _measure_steady_state_finite_check_ms(muon_p, adamw_p, device, steps=args.steps, warmup=args.warmup)
        print(f"  {'steady_state_finite_checks':30s}: {check_ms:8.3f} ms/step")

        _benchmark_optimizer(
            "AdamW (foreach=False)",
            lambda m, a: torch.optim.AdamW(m + a, lr=1e-3, weight_decay=0.01, foreach=False),
            muon_p,
            adamw_p,
            device,
            steps=args.steps,
            warmup=args.warmup,
        )
        _benchmark_optimizer(
            "HybridMuon (ns_dtype=auto)",
            lambda m, a: HybridMuon(
                [{"params": m, "use_muon": True}, {"params": a, "use_muon": False}],
                lr=1e-3,
                weight_decay=0.01,
                ns_dtype="auto",
            ),
            muon_p,
            adamw_p,
            device,
            steps=args.steps,
            warmup=args.warmup,
        )
        if _cuda_supports_native_bf16(device):
            _benchmark_optimizer(
                "HybridMuon (ns_dtype=bf16)",
                lambda m, a: HybridMuon(
                    [{"params": m, "use_muon": True}, {"params": a, "use_muon": False}],
                    lr=1e-3,
                    weight_decay=0.01,
                    ns_dtype="bfloat16",
                ),
                muon_p,
                adamw_p,
                device,
                steps=args.steps,
                warmup=args.warmup,
            )


if __name__ == "__main__":
    main()
