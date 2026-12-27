"""Time exact kNN on the Linux qneighbor workloads.

OBC reference run (2026-12-27): all 396 configurations completed, none skipped.
Xeon Platinum 8480+ (one PyTorch thread), shared NVIDIA H800, PyTorch 2.8.0+cu128,
SciPy 1.16.1, Warp 1.20.0, Triton 3.4.0. See data/knn_obc.csv for every measurement.
Each entry below is median ms / peak MiB for hard_obc_single_50k (3 warmups, 10 calls).
CPU uses isolated process peak RSS. CUDA uses incremental peak PyTorch allocation.

Backend   dtype       k              matrix                list
cpu       float32   16   209.1686 / 351.004   214.6023 / 368.445
cpu       float32   32   390.7870 / 355.762   350.7063 / 393.676
cpu       float32  128  1007.4664 / 392.379  1109.0909 / 591.035
cpu       float64   16   204.9582 / 350.855   216.5103 / 368.449
cpu       float64   32   379.4956 / 355.789   401.5360 / 392.172
cpu       float64  128  1575.3947 / 407.090  1111.9417 / 604.918
warp      float32   16     6.5460 /  10.895     5.1362 /  17.190
warp      float32   32     5.8887 /  20.050     6.8979 /  32.449
warp      float32  128    11.5360 /  74.981     8.0931 / 124.346
warp      float64   16    14.1969 /  14.538    14.3147 /  17.782
warp      float64   32    10.2394 /  26.745    15.1617 /  33.041
warp      float64  128    25.1536 /  99.987    25.2574 / 124.937
triton    float32   16     7.0172 /   4.801     7.0506 /  17.190
triton    float32   32     9.8477 /   7.843     9.8998 /  32.449
triton    float32  128    18.6268 /  26.153    19.3201 / 124.346
triton    float64   16    24.7197 /   5.382    24.7026 /  17.782
triton    float64   32    32.5324 /   8.434    32.5480 /  33.041
triton    float64  128   150.8245 /  26.745   151.5047 / 124.937

Warp partial PBC after scaling the bin margin in Cartesian units (shared H800).
FP64 knn_list_pbc, one atom at the origin, k=1, periodic x and y only.
Cell = h * [[1, 1, 0], [-1, 1, 0], [0, 0, 1]]. Median synchronized ms
after 3 warmups and 10 calls per scale, alternating the order of scales.

h            1.0     1e-11     5e-12    2.5e-12    1.25e-12    1e-110
median ms  2.722     3.318     2.732      3.803       2.702     3.268

PBC ranking fixes versus the preceding implementation (data/knn_pbc_ranking.csv).
Each row summarizes 24 configurations using the same grid as the earlier PBC snapshot.
Primary uses the seeded cubic workload. Translated adds one x period to every other atom.
Ratios use before / after median ms, alternating order, 3 warmups and 20 calls per version.
Counts use the recorded times before rounding ratios. Shared H800 load varied.

Input        Backend        min     median       max   cases below 1x
primary      cpu         0.977x      0.992x    1.012x              23
primary      warp        0.959x      1.001x    1.004x               6
primary      triton      0.754x      1.001x    1.387x              10
translated   cpu         0.984x      0.992x    0.998x              24
translated   warp        0.976x      0.995x    1.001x              22
translated   triton      0.724x      0.999x    1.532x              13

PBC snapshot before the half-cell and KDTree tie fixes, compared with the version
before the preceding periodic precision and fixed-width search changes.
Both revisions ran in alternating order with synchronization after each GPU call.
For each backend, the 24 cases cover 64/128 atoms, FP32/FP64, k=16/32/128 and
both layouts. Ratios are before / after median ms (3 warmups, 40 calls each).
Shared GPU load varied. See data/knn_pbc.csv for timings and repeat runs.

Backend   min ratio   median ratio   max ratio   cases below 1x
cpu          0.975x         0.996x      1.044x               16
warp         0.998x         1.001x      1.003x                7
triton       0.874x         1.302x      2.592x                4

Earlier optimization snapshot (NVIDIA H800, FP64 positions, 2026-12-27).
This comparison predates the periodic precision and fixed-width search fixes.
Each entry shows optimized median ms (pre-optimization median / optimized median).
The two versions ran in alternating order with CUDA synchronization after each call.
Ratios below 1x indicate a slowdown. The CLI times the selected backend alone.

Case                         k     Triton matrix       Triton list       Warp matrix         Warp list
qm9_typical                 16   0.7839 ( 1.61x)   1.6399 ( 1.14x)   0.7794 ( 1.56x)   0.5818 ( 2.48x)
qm9_typical                 32   1.0086 ( 1.15x)   0.6766 ( 2.61x)   0.5528 ( 1.59x)   0.9565 ( 1.27x)
qm9_typical                128   0.8093 ( 1.88x)   1.0097 ( 1.44x)   1.0096 ( 1.20x)   0.6385 ( 2.42x)
qo2mol_large                16   0.9344 ( 1.57x)   0.7959 ( 1.92x)   0.8349 ( 1.39x)   0.9028 ( 1.77x)
qo2mol_large                32   1.5319 ( 0.96x)   1.0470 ( 1.61x)   0.9365 ( 1.31x)   0.9731 ( 1.78x)
qo2mol_large               128   0.7736 ( 2.82x)   0.7320 ( 3.34x)   1.4520 ( 1.09x)   1.4544 ( 1.38x)
hard_obc_skewed_1x4k_63x16  16   1.2484 ( 1.28x)   1.2912 ( 1.55x)   2.5816 ( 1.93x)   2.6230 ( 1.93x)
hard_obc_skewed_1x4k_63x16  32   2.0034 ( 1.06x)   1.4595 ( 1.75x)   3.7131 ( 2.26x)   3.6407 ( 1.91x)
hard_obc_skewed_1x4k_63x16 128   6.3372 ( 1.16x)   4.0113 ( 1.62x)   9.2002 ( 1.53x)   9.0275 ( 1.62x)
hard_obc_single_10k         16   1.8137 ( 2.46x)   1.7555 ( 2.83x)   4.1175 ( 2.02x)   4.2389 ( 2.06x)
hard_obc_single_10k         32   2.4166 ( 2.25x)   2.3744 ( 2.61x)   5.8816 ( 1.89x)   6.2417 ( 1.86x)
hard_obc_single_10k        128   9.2833 ( 1.81x)   9.5272 ( 2.11x)  11.4953 ( 2.19x)  11.5018 ( 2.62x)
hard_obc_single_50k         16   7.3552 (11.17x)   7.3662 (10.66x)  16.2571 ( 4.72x)  15.9469 ( 5.87x)
hard_obc_single_50k         32  23.3012 ( 3.38x)  12.7731 ( 7.33x)  20.9250 ( 4.13x)  21.5677 ( 3.50x)
hard_obc_single_50k        128  53.9548 ( 3.37x)  48.6713 ( 3.74x)  34.4383 ( 4.41x)  34.6527 ( 4.39x)
pbc64                       16   7.0938 ( 2.29x)   7.2317 ( 3.35x)   6.9952 ( 2.87x)   7.0722 ( 3.16x)
pbc64                      128  24.0963 ( 0.91x)  23.3382 ( 1.43x)  22.4733 ( 1.72x)  23.4563 ( 1.29x)
pbc128                      16  21.9652 ( 1.45x)  20.0412 ( 0.94x)  24.5533 ( 0.62x)  19.9824 ( 1.24x)
pbc128                     128  81.7248 ( 2.29x)  81.6795 ( 2.26x)  82.9313 ( 2.25x)  80.8846 ( 2.30x)
"""

import argparse
import csv
import importlib
import itertools
import multiprocessing
import resource
import statistics
import time

import torch
from benchmark import DATA_DIR, EvalCase, load_eval_cases


def measure(name, case, dtype, k, layout, path):
    cpu = name == "cpu"
    device = "cpu" if cpu else "cuda"
    positions, batch = case.pos.to(device, dtype), case.batch.to(device)
    namespace = "cpu" if cpu else f"cuda.{name}"
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    function = getattr(backend, f"knn_{layout}_{case.kind}")
    kwargs = {} if case.cell is None else {"cell": case.cell.to(device, dtype)}
    search = lambda: function(positions, k, batch, **kwargs)
    for _ in range(3):
        search()
    if not cpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    times = []
    for _ in range(10):
        start = time.perf_counter()
        search()
        if not cpu:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    peak = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        if cpu
        else (torch.cuda.max_memory_allocated() - base) / 2**20
    )
    with open(path, "a", newline="") as out:
        csv.writer(out).writerow(
            [
                name,
                case.name,
                str(dtype).removeprefix("torch."),
                k,
                layout,
                round(statistics.median(times), 4),
                round(peak, 3),
            ]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("backend", choices=("cpu", "warp", "triton"))
    parser.add_argument("output")
    parser.add_argument("--periodic", action="store_true", help="Benchmark cubic periodic structures instead of OBC")
    args = parser.parse_args()
    torch.set_num_threads(1)
    widths = (16, 32, 128)
    layouts = ("matrix", "list")
    if args.periodic:
        cases = []
        for n in (64, 128):
            points = torch.rand((n, 3), generator=torch.Generator().manual_seed(55), dtype=torch.float64) * 10
            cases.append(EvalCase("pbc", f"pbc{n}", "pbc", points, torch.zeros(n, dtype=torch.long), torch.eye(3) * 10))
    else:
        hard = {"hard_obc_single_10k", "hard_obc_single_50k", "hard_obc_skewed_1x4k_63x16"}
        cases = [case for case in load_eval_cases(DATA_DIR, "cpu") if case.suite == "obc_stratum" or case.name in hard]
    with open(args.output, "x", newline="") as out:
        csv.writer(out).writerow(["backend", "case", "dtype", "k", "layout", "median_ms", "peak_MiB"])
    for config in itertools.product(cases, (torch.float32, torch.float64), widths, layouts):
        params = (args.backend, *config, args.output)
        if args.backend == "cpu":
            # A fresh CPU process keeps peak RSS independent of earlier cases.
            child = multiprocessing.get_context("fork").Process(target=measure, args=params)
            child.start()
            child.join()
            if child.exitcode:
                raise RuntimeError(f"CPU benchmark failed for {config[0].name}")
        else:
            measure(*params)


if __name__ == "__main__":
    main()
