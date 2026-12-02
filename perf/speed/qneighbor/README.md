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
