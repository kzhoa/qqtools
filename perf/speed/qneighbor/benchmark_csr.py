"""Benchmark harness for direct radius CSR (`neighbor_csr*`) vs COO/Matrix baselines and qgraph."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import platform
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import DATA_DIR, EvalCase, load_eval_cases  # noqa: E402

REPRESENTATIVE_HARD_CASES = (
    "hard_obc_skewed_1x4k_63x16",
    "hard_obc_single_10k",
    "hard_pbc_bulk_32k",
    "hard_pbc_bulk_4k_k128",
    "hard_pbc_bulk_4k_fp64",
    "hard_pbc_tiny_3d_cell_32x4",
)

REPRESENTATIVE_STRAT_CASES = (
    "obc_all_512",
    "pbc_all_512",
    "pbc_mixed_slab_64",
    "pbc_unwrapped_extreme_64",
)


@dataclass
class TimingStats:
    median_ms: float
    iqr_ms: float
    min_ms: float
    peak_mem_bytes: int


def _median_iqr(samples_ms: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    return float(q50), float(q75 - q25), float(arr.min())


def _time_cuda(fn: Callable[[], Any], warmup: int, iters: int) -> tuple[TimingStats, Any]:
    out = None
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()

    samples: list[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        out = fn()
        ev1.record()
        torch.cuda.synchronize()
        samples.append(ev0.elapsed_time(ev1))

    peak_bytes = max(0, int(torch.cuda.max_memory_allocated()) - int(base_alloc))
    med, iqr, min_v = _median_iqr(samples)
    return TimingStats(med, iqr, min_v, peak_bytes), out


def _time_cpu(fn: Callable[[], Any], warmup: int, iters: int) -> tuple[TimingStats, Any]:
    out = None
    for _ in range(warmup):
        out = fn()
    samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        t1 = time.perf_counter()
        samples.append((t1 - t0) * 1000.0)
    med, iqr, min_v = _median_iqr(samples)
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return TimingStats(med, iqr, min_v, int(rss_kb) * 1024), out


def _measure_cpu_rss_subprocess(
    backend: str,
    case_name: str,
    kind: str,
    cutoff: float,
    cap: int | None,
    dtype_name: str,
    method: str,
    data_dir: Path,
) -> int:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_cpu-rss-worker",
        json.dumps(
            {
                "backend": backend,
                "case_name": case_name,
                "kind": kind,
                "cutoff": cutoff,
                "cap": cap,
                "dtype": dtype_name,
                "method": method,
                "data_dir": str(data_dir),
            }
        ),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120)
    return int(res.stdout.strip().splitlines()[-1])


def _coo_to_csr(
    edge_index: torch.Tensor,
    n: int,
    *,
    offsets: torch.Tensor | None = None,
    assume_sorted: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    src, dst = edge_index[0], edge_index[1]
    if not assume_sorted and dst.numel():
        perm = torch.argsort(dst, stable=True)
        src = src[perm]
        dst = dst[perm]
        if offsets is not None:
            offsets = offsets[perm]
    counts = torch.bincount(dst, minlength=n)
    row_ptr = torch.empty(n + 1, dtype=torch.long, device=edge_index.device)
    row_ptr[0] = 0
    torch.cumsum(counts, dim=0, out=row_ptr[1:])
    return row_ptr, src, offsets


def _matrix_to_csr(
    nbr_idx: torch.Tensor,
    counts: torch.Tensor,
    *,
    nbr_shifts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    n, k = nbr_idx.shape
    row_ptr = torch.empty(n + 1, dtype=torch.long, device=nbr_idx.device)
    row_ptr[0] = 0
    torch.cumsum(counts, dim=0, dtype=torch.long, out=row_ptr[1:])
    mask = torch.arange(k, device=nbr_idx.device)[None] < counts[:, None]
    edge_src = nbr_idx[mask].long()
    offsets = nbr_shifts[mask].long() if nbr_shifts is not None else None
    return row_ptr, edge_src, offsets


def _output_bytes(tensors: tuple[torch.Tensor, ...]) -> int:
    return sum(t.numel() * t.element_size() for t in tensors if t is not None)


def _cast_case(case: EvalCase, dtype: torch.dtype, device: str) -> EvalCase:
    pos = case.pos.to(device=device, dtype=dtype).contiguous()
    batch = case.batch.to(device=device, dtype=torch.long).contiguous()
    cell = case.cell.to(device=device, dtype=dtype).contiguous() if case.cell is not None else None
    pbc = case.pbc.to(device=device) if isinstance(case.pbc, torch.Tensor) else case.pbc
    return EvalCase(case.suite, case.name, case.kind, pos, batch, cell, pbc, case.k_override)


def _load_backend(name: str):
    if name == "cpu":
        return importlib.import_module("qqtools.plugins.qneighbor.cpu")
    if name == "warp":
        return importlib.import_module("qqtools.plugins.qneighbor.cuda.warp")
    if name == "triton":
        return importlib.import_module("qqtools.plugins.qneighbor.cuda.triton")
    raise ValueError(f"Unknown backend: {name}")


def _parse_cap(raw: str) -> int | None:
    if raw.strip().lower() == "none":
        return None
    val = int(raw)
    if val <= 0:
        raise argparse.ArgumentTypeError(f"cap must be a positive int or 'none', got {raw!r}")
    return val


def _build_uncapped_suite_cases(data_dir: Path) -> list[EvalCase]:
    """Build representative sparse/dense/batch/bulk cases for uncapped vs capped comparison."""
    loaded = {c.name: c for c in load_eval_cases(data_dir, device="cpu", include_hard=True)}
    suite: list[EvalCase] = []
    for name in ("hard_obc_single_10k", "obc_all_512", "hard_pbc_bulk_32k", "hard_pbc_bulk_4k_k128"):
        if name in loaded:
            suite.append(loaded[name])
    rng = np.random.default_rng(20261228)
    dense_pos = torch.from_numpy(rng.standard_normal((256, 3)).astype(np.float32) * 0.5)
    suite.append(EvalCase("uncapped", "dense_obc_256", "obc", dense_pos, torch.zeros(256, dtype=torch.long)))
    return suite


def _build_callables(mod, case: EvalCase, cutoff: float, cap: int | None) -> dict[str, Callable[[], Any]]:
    n = len(case.pos)
    if case.kind == "obc":
        calls: dict[str, Callable[[], Any]] = {
            "direct_csr": lambda: mod.neighbor_csr_obc(case.pos, cutoff, case.batch, cap),
            "raw_list": lambda: mod.neighbor_list_obc(case.pos, cutoff, case.batch, cap),
            "coo_to_csr_sort": lambda: _coo_to_csr(
                mod.neighbor_list_obc(case.pos, cutoff, case.batch, cap), n, assume_sorted=False
            ),
            "coo_to_csr_nosort": lambda: _coo_to_csr(
                mod.neighbor_list_obc(case.pos, cutoff, case.batch, cap), n, assume_sorted=True
            ),
        }
        if cap is not None:
            calls["matrix_to_csr"] = lambda: _matrix_to_csr(*mod.neighbor_matrix_obc(case.pos, cutoff, case.batch, cap))
        return calls
    calls = {
        "direct_csr": lambda: mod.neighbor_csr_pbc(case.pos, cutoff, case.batch, cap, cell=case.cell, pbc=case.pbc),
        "raw_list": lambda: mod.neighbor_list_pbc(case.pos, cutoff, case.batch, cap, cell=case.cell, pbc=case.pbc),
        "coo_to_csr_sort": lambda: (lambda eo: _coo_to_csr(eo[0], n, offsets=eo[1], assume_sorted=False))(
            mod.neighbor_list_pbc(case.pos, cutoff, case.batch, cap, cell=case.cell, pbc=case.pbc)
        ),
        "coo_to_csr_nosort": lambda: (lambda eo: _coo_to_csr(eo[0], n, offsets=eo[1], assume_sorted=True))(
            mod.neighbor_list_pbc(case.pos, cutoff, case.batch, cap, cell=case.cell, pbc=case.pbc)
        ),
    }
    if cap is not None:
        calls["matrix_to_csr"] = lambda: (lambda m: _matrix_to_csr(m[0], m[2], nbr_shifts=m[1]))(
            mod.neighbor_matrix_pbc(case.pos, cutoff, case.batch, cap, cell=case.cell, pbc=case.pbc)
        )
    return calls


def _check_matrix_int32_eligible(csr_out: tuple[torch.Tensor, ...], kind: str) -> bool:
    if kind == "obc":
        return True
    offsets = csr_out[2]
    if offsets.numel() == 0:
        return True
    i32 = torch.iinfo(torch.int32)
    return int(offsets.min()) >= i32.min and int(offsets.max()) <= i32.max


def _run_qgraph_breakdown(
    case: EvalCase,
    row_ptr: torch.Tensor,
    edge_src: torch.Tensor,
    coo_edges: torch.Tensor,
    device: str,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    from qqtools.plugins.qgraph import Topology, segment_sum
    from qqtools.plugins.qgraph._ops import _expand_csr_row_ids

    n = len(case.pos)
    e = edge_src.shape[0]
    src, dst = coo_edges[0], coo_edges[1]
    edge_feat = torch.randn((e, 32), device=device, dtype=torch.float32)
    timer = _time_cuda if device == "cuda" else _time_cpu

    res: dict[str, Any] = {}
    calls = {
        "from_csr": lambda: Topology.from_csr(row_ptr, edge_src, num_src=n, validate=False),
        "from_coo_unsorted": lambda: Topology.from_coo(
            src, dst, num_src=n, num_dst=n, assume_sorted_by_dst=False, validate=False
        ),
        "from_coo_sorted": lambda: Topology.from_coo(
            src, dst, num_src=n, num_dst=n, assume_sorted_by_dst=True, validate=False
        ),
        "expand_csr_row_ids": lambda: _expand_csr_row_ids(row_ptr, e),
        "segment_sum_csr": lambda: segment_sum(edge_feat, row_ptr=row_ptr),
        "segment_sum_coo": lambda: segment_sum(edge_feat, dst=dst, num_dst=n),
    }
    for key, fn in calls.items():
        stats, _ = timer(fn, warmup, iters)
        mem_key = "peak_mem_bytes" if device == "cuda" else "proc_maxrss_bytes"
        res[key] = {
            "median_ms": round(stats.median_ms, 4),
            "iqr_ms": round(stats.iqr_ms, 4),
            mem_key: stats.peak_mem_bytes,
        }
    return res


def _run_cpu_rss_worker(spec: dict[str, Any]) -> None:
    torch.set_num_threads(1)
    dtype = torch.float32 if spec["dtype"] == "fp32" else torch.float64
    data_dir = Path(spec["data_dir"])
    cases = load_eval_cases(data_dir, device="cpu", include_hard=True)
    case = next((c for c in cases if c.name == spec["case_name"]), None)
    if case is None:
        case = next(c for c in _build_uncapped_suite_cases(data_dir) if c.name == spec["case_name"])
    case = _cast_case(case, dtype, "cpu")
    mod = _load_backend(spec["backend"])
    fn = _build_callables(mod, case, spec["cutoff"], spec["cap"])[spec["method"]]
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    _ = fn()
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(max(0, int(rss_after - rss_before) * 1024))


def _env_metadata() -> dict[str, Any]:
    meta: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        meta["gpu"] = torch.cuda.get_device_name(0)
        meta["gpu_count"] = torch.cuda.device_count()
    for pkg in ("warp", "triton"):
        try:
            m = importlib.import_module(pkg)
            meta[pkg] = getattr(m, "__version__", "installed")
        except ImportError:
            meta[pkg] = None
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark qneighbor direct CSR vs COO/Matrix baselines.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--cutoffs", type=float, nargs="+", default=[6.0, 12.0])
    parser.add_argument("--caps", type=_parse_cap, nargs="+", default=[16, 32, 128])
    parser.add_argument("--uncapped-suite", action="store_true", help="Run uncapped (None) vs k=32 comparison suite.")
    parser.add_argument("--dtypes", type=str, nargs="+", default=["fp32", "fp64"], choices=["fp32", "fp64"])
    parser.add_argument("--backends", type=str, nargs="+", default=["warp", "triton", "cpu"])
    parser.add_argument("--cases", type=str, nargs="+", default=None)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--cpu-iters", type=int, default=5)
    parser.add_argument("--cpu-rss-subproc", action="store_true")
    parser.add_argument("--with-qgraph", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--_cpu-rss-worker", type=str, default=None)
    args = parser.parse_args()

    if args._cpu_rss_worker is not None:
        _run_cpu_rss_worker(json.loads(args._cpu_rss_worker))
        return

    meta = _env_metadata()
    print(f"Environment: {json.dumps(meta)}")

    if args.uncapped_suite:
        all_cases_cpu = _build_uncapped_suite_cases(args.data_dir)
        if args.caps == [16, 32, 128]:
            args.caps = [32, None]
        if args.cutoffs == [6.0, 12.0]:
            args.cutoffs = [6.0]
        if args.dtypes == ["fp32", "fp64"]:
            args.dtypes = ["fp32"]
        args.with_qgraph = True
    else:
        selected_names = (
            set(args.cases) if args.cases else set(REPRESENTATIVE_STRAT_CASES) | set(REPRESENTATIVE_HARD_CASES)
        )
        all_cases_cpu = [
            c for c in load_eval_cases(args.data_dir, device="cpu", include_hard=True) if c.name in selected_names
        ]
    records: list[dict[str, Any]] = []

    for backend_name in args.backends:
        device = "cpu" if backend_name == "cpu" else "cuda"
        if device == "cuda" and not torch.cuda.is_available():
            print(f"Skipping {backend_name}: CUDA unavailable")
            continue
        mod = _load_backend(backend_name)
        if device == "cpu":
            torch.set_num_threads(1)
        timer = _time_cuda if device == "cuda" else _time_cpu
        iters = args.iters if device == "cuda" else args.cpu_iters

        for dtype_name in args.dtypes:
            dtype = torch.float32 if dtype_name == "fp32" else torch.float64
            for cutoff in args.cutoffs:
                for cap in args.caps:
                    cap_label = "None" if cap is None else str(cap)
                    mem_col = "CSR(MB)" if device == "cuda" else ("dRSS(MB)" if args.cpu_rss_subproc else "ProcRSS(MB)")
                    mem_w = max(7, len(mem_col))
                    print(f"\n=== backend={backend_name} dtype={dtype_name} cutoff={cutoff:.1f} k={cap_label} ===")
                    print(
                        f"{'Case':<28} | {'k':>4} | {'N':>6} | {'E':>8} | {'Occ':>5} | "
                        f"{'CSR(ms)':>9} | {mem_col:>{mem_w}} | {'COO+s(ms)':>9} | {'COO(ms)':>9} | {'Mat(ms)':>9} | "
                        f"{'COOs/CSR':>8} | {'COO/CSR':>7} | {'Mat/CSR':>7}"
                    )
                    print("-" * (137 + mem_w))
                    for base_case in all_cases_cpu:
                        if device == "cpu" and args.cases is None and len(base_case.pos) > 5000:
                            continue
                        if base_case.name == "hard_pbc_bulk_4k_fp64" and dtype_name == "fp32":
                            continue
                        eff_cap = base_case.k_override if base_case.k_override is not None and cap == 32 else cap
                        eff_cap_label = "None" if eff_cap is None else str(eff_cap)
                        case = _cast_case(base_case, dtype, device)
                        callables = _build_callables(mod, case, cutoff, eff_cap)

                        rec: dict[str, Any] = {
                            "backend": backend_name,
                            "dtype": dtype_name,
                            "cutoff": cutoff,
                            "requested_k": cap,
                            "k": eff_cap,
                            "case": case.name,
                            "kind": case.kind,
                            "n": len(case.pos),
                            "methods": {},
                        }
                        try:
                            csr_stats, csr_out = timer(callables["direct_csr"], args.warmup, iters)
                        except Exception as exc:
                            rec["error"] = f"direct_csr:{type(exc).__name__}:{exc}"
                            records.append(rec)
                            print(f"{case.name:<28} | {eff_cap_label:>4} | {len(case.pos):>6} | ERR: {rec['error']}")
                            continue

                        e = int(csr_out[1].shape[0])
                        occ = None if eff_cap is None else e / max(1, len(case.pos) * eff_cap)
                        occ_str = f"{'-':>5}" if occ is None else f"{occ:5.2f}"
                        rec["e"] = e
                        rec["occupancy"] = None if occ is None else round(occ, 4)
                        rec["csr_output_bytes"] = _output_bytes(csr_out)
                        mem_field = "peak_mem_bytes" if device == "cuda" else "proc_maxrss_bytes"
                        rec["methods"]["direct_csr"] = {
                            "median_ms": round(csr_stats.median_ms, 4),
                            "iqr_ms": round(csr_stats.iqr_ms, 4),
                            "min_ms": round(csr_stats.min_ms, 4),
                            mem_field: csr_stats.peak_mem_bytes,
                        }

                        coo_out_for_qg = None
                        matrix_eligible = eff_cap is not None and _check_matrix_int32_eligible(csr_out, case.kind)
                        for mname in ("raw_list", "coo_to_csr_sort", "coo_to_csr_nosort", "matrix_to_csr"):
                            if mname == "matrix_to_csr" and not matrix_eligible:
                                reason = "uncapped_matrix_unsupported" if eff_cap is None else "int32_shift_overflow"
                                rec["methods"][mname] = {"skipped": reason}
                                continue
                            try:
                                st, out_m = timer(callables[mname], args.warmup, iters)
                                rec["methods"][mname] = {
                                    "median_ms": round(st.median_ms, 4),
                                    "iqr_ms": round(st.iqr_ms, 4),
                                    "min_ms": round(st.min_ms, 4),
                                    mem_field: st.peak_mem_bytes,
                                }
                                if mname == "raw_list":
                                    coo_out_for_qg = out_m[0] if case.kind == "pbc" else out_m
                            except Exception as exc:
                                rec["methods"][mname] = {"error": f"{type(exc).__name__}:{exc}"}

                        if device == "cpu" and args.cpu_rss_subproc:
                            for mname in ("direct_csr", "coo_to_csr_sort", "matrix_to_csr"):
                                if "median_ms" in rec["methods"].get(mname, {}):
                                    rec["methods"][mname]["subproc_rss_delta_bytes"] = _measure_cpu_rss_subprocess(
                                        backend_name,
                                        case.name,
                                        case.kind,
                                        cutoff,
                                        eff_cap,
                                        dtype_name,
                                        mname,
                                        args.data_dir,
                                    )

                        if (
                            args.with_qgraph
                            and coo_out_for_qg is not None
                            and dtype_name == "fp32"
                            and (cap == 32 or cap is None)
                        ):
                            qg = _run_qgraph_breakdown(
                                case, csr_out[0], csr_out[1], coo_out_for_qg, device, args.warmup, iters
                            )
                            rec["qgraph"] = qg
                            fc = qg["from_csr"]
                            ss = qg["segment_sum_csr"]
                            if device == "cuda":
                                fc_mem = f"{fc['peak_mem_bytes'] / 1e6:.2f}MB"
                                ss_mem = f"{ss['peak_mem_bytes'] / 1e6:.2f}MB"
                            else:
                                fc_mem = f"proc_maxrss={fc['proc_maxrss_bytes'] / 1e6:.2f}MB"
                                ss_mem = f"proc_maxrss={ss['proc_maxrss_bytes'] / 1e6:.2f}MB"
                            print(
                                f"  qgraph({case.name}, k={eff_cap_label}): "
                                f"from_csr={fc['median_ms']:.3f}ms/{fc_mem} "
                                f"segment_sum_csr={ss['median_ms']:.3f}ms/{ss_mem}"
                            )

                        def _ms(key: str) -> str:
                            entry = rec["methods"].get(key, {})
                            if "median_ms" in entry:
                                return f"{entry['median_ms']:9.3f}"
                            if "skipped" in entry:
                                return f"{'SKIP':>9}"
                            return f"{'ERR':>9}"

                        def _ratio(base_key: str) -> str:
                            entry = rec["methods"].get(base_key, {})
                            if "median_ms" in entry and csr_stats.median_ms > 0:
                                return f"{entry['median_ms'] / csr_stats.median_ms:6.2f}x"
                            return f"{'-':>7}"

                        csr_mem_bytes = (
                            rec["methods"]["direct_csr"]["subproc_rss_delta_bytes"]
                            if (device == "cpu" and args.cpu_rss_subproc)
                            else csr_stats.peak_mem_bytes
                        )
                        csr_mb = csr_mem_bytes / 1e6
                        print(
                            f"{case.name:<28} | {eff_cap_label:>4} | {len(case.pos):>6} | {e:>8} | {occ_str} | "
                            f"{_ms('direct_csr')} | {csr_mb:{mem_w}.2f} | {_ms('coo_to_csr_sort')} | {_ms('coo_to_csr_nosort')} | {_ms('matrix_to_csr')} | "
                            f"{_ratio('coo_to_csr_sort'):>8} | {_ratio('coo_to_csr_nosort'):>7} | {_ratio('matrix_to_csr'):>7}"
                        )
                        records.append(rec)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"metadata": meta, "records": records}
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
