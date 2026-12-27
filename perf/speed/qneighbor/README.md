# qneighbor Performance & Correctness Evaluation Suite

Standardized benchmark suite under `perf/speed/qneighbor/` for `qqtools.plugins.qneighbor`.

## Fixed Evaluation Cutoffs

All standard runs evaluate **`cutoff = 6.0`** (short-range) and **`cutoff = 12.0`** (long-range / heavy periodic-image expansion).

## Two-Tier Test Coverage

1. **Real Stratified Datasets (`data/*.npz`, compressed via `np.savez_compressed`, ~596 KB total)**:
   - `obc_stratified.npz` (200 KB, 512 molecules from **QM9 + QO2Mol**, 8 strata × 64): size (`N=5..111`), compact vs elongated (`aspect_ratio` up to `17,068`), and `obc_extreme`.
   - `pbc_stratified.npz` (396 KB, 512 structures from **OC20 + OC22**, 8 strata × 64): `min_height` down to `2.64 Å`, triclinic `skew` up to `5.40`, vacuum `aniso` up to `18.60`, `N` up to `225`, plus derived `pbc_mixed_slab_64` and `pbc_unwrapped_extreme_64` views.
2. **Handcrafted Hard Cases (`hard_cases.py`, 0 bytes stored in git)**:
   - `hard_obc_single_{10k,50k}`: large single-graph OBC (stresses $O(N^2)$ and tile limits).
   - `hard_pbc_bulk_{32k,100k}`: large high-density bulk PBC (~700 candidates/atom at `r=12`).
   - `hard_pbc_tiny_3d_cell_32x4`: all-3-axis `3×3×3 Å` primitive cell (`9×9×9 = 729` image box at `r=12`).
   - `hard_pbc_exact_ties_fcc_2k`: perfect FCC crystal with exact symmetric distance ties.
   - `hard_obc_skewed_1x4k_63x16`: extreme batch imbalance (`1×4096` + `63×16`).
   - `hard_obc_sparse_500A_gap`: two 512-atom clusters separated by `500 Å` in one graph.
   - `hard_pbc_bulk_4k_k128` & `hard_pbc_bulk_4k_fp64`: high-`k` and FP64 stress cases.

## Usage

```bash
# Full standardized evaluation (cutoffs 6.0 and 12.0)
PYTHONPATH=src python3 perf/speed/qneighbor/benchmark.py

# Run only the handcrafted hard cases
PYTHONPATH=src python3 perf/speed/qneighbor/benchmark.py --only-hard

# Compare production backends against experimental modules
PYTHONPATH=src:.tmp_qneighbor_opt python3 perf/speed/qneighbor/benchmark.py --backends warp triton warp_v3_fast triton_v3
```

## Exact kNN

[benchmark_knn.py](benchmark_knn.py) records the hardware, library versions and
reference timings. [OBC measurements](data/knn_obc.csv) cover all 396 configurations.
[Periodic ranking measurements](data/knn_pbc_ranking.csv) compare the half-cell
and KDTree tie fixes against their immediate baseline with 20 timed calls per
version. The translated input adds 10 to the x coordinate of every even-indexed
atom after casting to the benchmark dtype.

[Earlier periodic measurements](data/knn_pbc.csv) cover the preceding precision
and fixed-width search changes. The two full sweeps used 10 and 40 timed calls per
version. Five additional 20-call trials cover the four Triton cases that were
slower in the 40-call sweep. The paired runs record GPU memory only, leaving
CPU memory fields empty because both versions shared one process.

Run the cross-backend checks and benchmarks explicitly from the repository root.
The checks include exhaustive comparisons, image ties, unwrapped offsets and
Warp CUDA Graph replay. Select a single implementation with e.g. `-k triton`.

```bash
python -m pytest -q perf/speed/qneighbor/test_*.py
for backend in cpu warp triton; do
    PYTHONPATH=src python perf/speed/qneighbor/benchmark_knn.py "$backend" "/tmp/knn-$backend.csv"
done
```

Each new CSV contains eight OBC strata and three hard cases (10k, 50k and
skewed), both layouts, float32 and float64 inputs, and k of 16, 32 and 128.
Times are medians of 10 calls after 3 warmups with GPU synchronization at
timing boundaries. Peak MiB measures Linux process RSS in a separate CPU
process per configuration or incremental PyTorch CUDA allocation above the
warmed baseline. CPU runs use one PyTorch thread.

The periodic option benchmarks fully periodic cubic cells of side 10 with
64 and 128 uniformly sampled atoms (seed 55), both layouts and all three widths.

```bash
PYTHONPATH=src python perf/speed/qneighbor/benchmark_knn.py warp /tmp/knn-warp-pbc.csv --periodic
PYTHONPATH=src python perf/speed/qneighbor/benchmark_knn.py triton /tmp/knn-triton-pbc.csv --periodic
```
