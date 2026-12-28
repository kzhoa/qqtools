# qneighbor User Guide

`qneighbor` (`qqtools.plugins.qneighbor`) provides batched 3D neighbor-list construction for open boundary conditions (OBC) and periodic boundary conditions (PBC) with pluggable CUDA (Warp, Triton) and CPU (SciPy) backends.

## Installation

The Warp GPU extra is independent of `qqtools[full]`:

```bash
# Warp backend (default CUDA backend when installed; wheel must match host driver)
pip install "qqtools[qneighbor]"
```

If Warp is not installed, the CUDA interface falls back to Triton (typically bundled with CUDA PyTorch wheels; `triton>=3.4` recommended). The CPU backend uses SciPy (included in core `qqtools`) and runs without ASE, Warp, or Triton.

## Quick Start

```python
from qqtools.plugins.qneighbor import neighbor_list

# Open boundary conditions (pbc=False by default)
edge_index, cell_offsets = neighbor_list(positions, cutoff=5.0, batch=batch)

# Periodic boundary conditions
edge_index, cell_offsets = neighbor_list(
    positions, cutoff=6.0, batch=batch, cell=cell, pbc=pbc
)
```

`neighbor_list` chooses open or periodic search from `pbc` (default `False`). It always returns `int64` edges and cell offsets on the `positions` device. Open boundaries produce zero offsets. Omit `batch` for a single structure.

### Dedicated Boundary Calls

For known boundaries, dedicated entry points avoid the generic boundary check (which can synchronize CUDA for tensor flags):

- **COO edge lists** (`max_neighbors: int | None = 32`):
  - `neighbor_list_obc(positions, cutoff, batch=None, max_neighbors=32)` returns only `edge_index` `(2, E)` and avoids allocating zero offsets.
  - `neighbor_list_pbc(positions, cutoff, batch=None, max_neighbors=32, *, cell=..., pbc=True)` returns `(edge_index, cell_offsets)`.
- **Direct CSR** (`max_neighbors: int | None = 32`):
  - `neighbor_csr(positions, cutoff, batch=None, max_neighbors=32, *, cell=None, pbc=False)` returns `(row_ptr, edge_src, cell_offsets)`.
  - `neighbor_csr_obc(positions, cutoff, batch=None, max_neighbors=32)` returns `(row_ptr, edge_src)` and avoids allocating zero offsets.
  - `neighbor_csr_pbc(positions, cutoff, batch=None, max_neighbors=32, *, cell=..., pbc=True)` returns `(row_ptr, edge_src, cell_offsets)`.
- **Fixed-shape padded matrices** (`max_neighbors: int = 32`): `neighbor_matrix`, `neighbor_matrix_obc`, `neighbor_matrix_pbc` return `int32` fixed-width `(N, max_neighbors)` tensors plus per-node `counts`. Passing `max_neighbors=None` raises `TypeError`.

## Backend Selection by Import Path

The default CUDA interface accepts CUDA `float32`/`float64` positions of shape `(N, 3)`. On first search-function import or access, it selects Warp if installed, falling back to Triton only if Warp is absent. A broken installation raises its original error. The default namespace and `qqtools.plugins.qneighbor.cuda` bind the selected backend's functions directly; subsequent searches use those functions without a selection lock. Importing the package itself does not load either optional backend.

| Import `neighbor_list` from | Implementation |
| --- | --- |
| `qqtools.plugins.qneighbor` | Default CUDA backend |
| `qqtools.plugins.qneighbor.cuda.warp` | Warp |
| `qqtools.plugins.qneighbor.cuda.triton` | Triton |
| `qqtools.plugins.qneighbor.cpu` | SciPy on CPU |

Each path exports the same search names. For example, use `from qqtools.plugins.qneighbor.cuda.warp import neighbor_list_pbc` for periodic search with Warp. Explicit backends can coexist in one process; importing one does not select the default backend.

## Exact kNN without a cutoff

Use `knn_list*` for COO edges or `knn_matrix*` for fixed-width rows.
Every entry takes `positions, k, batch=None`. The suffix selects the boundary.

```python
from qqtools.plugins.qneighbor import knn_list, knn_matrix_obc, knn_matrix_pbc

edges, offsets = knn_list(positions, k=16, batch=batch, cell=cell, pbc=pbc)
ids, counts = knn_matrix_obc(positions, k=16, batch=batch, fill_value=-1)
ids, shifts, counts = knn_matrix_pbc(positions, k=16, batch=batch, cell=cell)
```

| Boundary | COO output | Matrix output |
| --- | --- | --- |
| Open | `knn_list_obc` returns edges | `knn_matrix_obc` returns indices and counts |
| Periodic by default | `knn_list_pbc` returns edges and offsets | `knn_matrix_pbc` returns indices, shifts and counts |
| Choose with `pbc` (default `False`) | `knn_list` returns edges and offsets | `knn_matrix` returns indices, shifts and counts |

Pass `cell` and `pbc` by keyword for periodic or generic calls. Use a finite
nonsingular row-vector cell for any periodic graph. A single cell or axis
mask broadcasts across graphs. Interleaved nonnegative int64 batch IDs are
supported with default validation. Each open target has `min(k, graph_size - 1)`
neighbors. Distinct atoms at identical coordinates remain eligible. A periodic
target has k neighbors, counting each source image separately and excluding
only the zero-offset self edge. For one atom periodic along x, the first two
offsets are `(-1, 0, 0)` and `(1, 0, 0)`.

All results stay on the input device without autograd. Lists use int64 edges
`(2, E)` in source/target order and offsets `(E, 3)`. The displacement is
`positions[target] - positions[source] + offset @ cell`. Rows rank by squared
distance, then original source index, then lexicographic offset. CPU and
`float64` inputs use `float64` squared distances; CUDA `float32` inputs use
`float32` squared distances within the safe coordinate/cell range and promote
to `float64` when magnitudes, lattice windings or cell skew exceed that range.
Periodic CUDA searches also use `float64` when validation is disabled. Near ties can vary
with floating-point arithmetic. Matrix indices `(N, k)`, shifts `(N, k, 3)` and
counts `(N,)` use int32. Open offsets and unused shifts are zero. A shift
outside int32 raises `OverflowError` for matrices. Use a list for larger
offsets.

Mask by count before gathering features. Padding defaults to -1 and a custom
`fill_value` can coincide with a valid source. To recover the exact open list
order from an open matrix, use

```python
rank = torch.arange(ids.shape[1], device=ids.device)
target, slot = (rank[None, :] < counts[:, None]).nonzero(as_tuple=True)
edges = torch.stack((ids[target, slot].long(), target))
```

### kNN limits and capture

- All backends accept finite float32 or float64 positions of shape `(N, 3)`,
  integer k from 1 through 1024, and `N * max(3, k) <= 2**31 - 1`, subject
  to available memory. Validation rejects magnitudes above
  `sqrt(float64_max) / 4` to prevent squared-distance overflow.
- CPU OBC uses small dense queries and batched SciPy KDTree queries with
  fast-path separation checks and tie repair. Small CUDA graphs use block tile
  sorting (Warp `tile_sort` / Triton `tl.sort`). For large graphs both CUDA
  backends sort points in 21-bit Morton order, build a two-level bounding-box
  hierarchy, and traverse blocks bidirectionally with exact Euclidean lower
  bounds and cooperative shared-memory/2D-tiled source reuse. Worst-case work
  remains quadratic, with O(Nk) storage. Open COO packing uses degree prefix
  sums and reuses the validation transfer for edge counts.
- Periodic graphs wrap coordinates with exact `int64` windings and validate
  nonsingular finite cells and fractional range (`max(max(abs(positions),
  axis=0) @ abs(inv(cell))) * cond(cell) <= 2**46` per graph). CPU PBC uses
  adaptive-cutoff wrapped KDTree queries; Warp uses a batched expanding-shell
  spatial-grid kernel; Triton uses batched adaptive-cutoff spatial queries with
  an exact tiled fallback. Anisotropic LLL-reduced self-image bounds guard
  pathological cells: boxes above 65536 images per pair, distance bounds
  outside `[1e-150, 1e150]` and unsafe fractional coordinates raise
  `OverflowError`.
- Matrix calls accept keyword-only `fill_value=-1, num_graphs=None, validate=True`.
  For warmed Warp `knn_matrix_obc` CUDA Graph capture use fixed shapes,
  `num_graphs=B` and `validate=False`. Supply safe finite inputs and sorted
  consecutive batch IDs from 0 to B-1. Other kNN paths have no capture guarantee.

## Radius Search Input/Output Contract

- **Batching**: OBC accepts optional `int64` graph labels on the `positions` device. PBC requires nonnegative `int64` batch IDs, row-vector cells `(3, 3)` or `(B, 3, 3)`, and PBC flags `(3,)`, `(B, 3)`, or a Python `bool`. Single metadata rows broadcast. Pass `cell=None` for all-open PBC input. CPU accepts arbitrary nonnegative `int64` batch IDs; CUDA workspaces scale with `max(batch) + 1`, so callers should pass contiguous `0 .. B - 1` IDs.
- **COO (`neighbor_list*`)**: Returned `int64` edges `(2, E)` are `(source, target)`; `int64` offsets `(E, 3)` satisfy:
  `positions[target] - positions[source] + offset @ cell_for_target`.
- **Direct CSR (`neighbor_csr*`)**: Returns `int64` `row_ptr` of shape `(N + 1,)` and `edge_src` of shape `(E,)` (plus `int64` `cell_offsets` of shape `(E, 3)` for `neighbor_csr` and `neighbor_csr_pbc`) on `positions.device`. Invariants: `row_ptr[0] == 0`, `row_ptr[-1] == E`, `0 <= row_ptr[i + 1] - row_ptr[i] <= max_neighbors` (unbounded when `max_neighbors=None`), and target `i`'s incoming neighbors occupy `edge_src[row_ptr[i] : row_ptr[i + 1]]` (with aligned `cell_offsets[row_ptr[i] : row_ptr[i + 1]]`). For `N == 0`, `row_ptr` is `[0]` and `edge_src` is empty `(0,)`; input validation runs before empty returns. Because `E` is data-dependent and requires host synchronization to allocate output buffers, `neighbor_csr*` is **not** CUDA Graph captureable (use `neighbor_matrix*` on Warp with `validate=False` for zero-sync capture).
- **Neighbor selection and numerical boundary contract**: The default neighbor cap is `32` across these entries. Radius searches return nearest incoming neighbors whose squared distance is strictly less than the squared cutoff in the search working precision (`float64` on CPU and CUDA `float64`; `float32` on CUDA `float32` and Warp `float16`/`bfloat16` fallbacks); `cutoff` is converted to that working precision and squared in that precision (`cutoff_working * cutoff_working`), so points at exactly the representable cutoff are excluded. Self-edges with zero offset are excluded. Distance arithmetic may differ by a few ULPs across CPU/CUDA backends, layouts, and OBC/PBC routes due to FMA, summation order, spatial transforms, and periodic wrapping; membership within a few ULPs of the cutoff boundary and near distance ties is implementation-defined. Applications requiring a hard classification boundary should add their own geometric margin.
- **Autograd and ordering**: Searches do not record autograd; per-row neighbor ordering is not part of the shared cross-backend contract.

### Uncapped Radius Search (`max_neighbors=None`)

Pass `max_neighbors=None` to `neighbor_list*` or `neighbor_csr*` to enumerate all eligible incoming neighbors within the strict cutoff without a top-`k` cap (`neighbor_matrix*` remains `max_neighbors: int = 32` and raises `TypeError` on `None`). Non-positive caps (`0`, `-1`, `False`) raise `ValueError`; non-indexable caps (e.g., `3.0`) raise `TypeError`.

- **Ordering and determinism (3-layer contract)**:
  1. *Outer target grouping (guaranteed)*: CSR rows follow `0 .. N - 1`, COO `edge_index[1]` is non-decreasing, offsets stay aligned, and same-backend COO matches expanded CSR identically.
  2. *Within-row order (unspecified)*: Do not interpret within-row order under `max_neighbors=None` as distance or source ranking. Finite positive caps retain existing nearest-neighbor ordering.
  3. *Same-backend reproducibility (required)*: Identical inputs, backend, device, software version, and configuration produce repeatable edge and offset sequences. Ordering may differ across backends, hardware, or layouts.
- **Host synchronization and resource model**: Like all variable-length `neighbor_list*`/`neighbor_csr*` calls, uncapped search synchronizes with the host to read `E` (and to verify the GPU count/fill error flag) and is **not** CUDA Graph captureable. GPU backends eliminate the `O(N * k)` selection heap using a CSR-first two-pass count+fill design (~`2C` candidate evaluations; dense graphs can therefore do more work than a tight finite cap). Output buffers still scale with `E` (e.g., periodic `int64` COO needs 40 bytes/edge), guarded by exact `int64` overflow checks before allocation.

## Radius Search Backend Notes

### CPU (SciPy)

CPU searches accept CPU tensors with the same argument and result conventions and never select or load a CUDA backend (the default top-level interface remains CUDA-only):

- OBC uses direct `float64` squared distances for graphs with at most 64 atoms (bounding each distance matrix to `64²` entries) and KDTree pair queries for larger graphs.
- PBC uses a KDTree of periodic images. PBC cells must be finite and nonsingular, including partial PBC.
- Sparse neighborhoods use radius enumeration; dense neighborhoods use nearest-K queries with complete distance-tie repair. Shared selection keeps the nearest K incoming neighbors.
- CPU distance arithmetic is `float64`. The large-graph OBC and sparse periodic paths materialize in-cutoff candidates before applying K. Dense periodic queries reduce candidate storage, but complete distance-tie repair can still collect large groups. Periodic images themselves remain materialized, so memory is not bounded by returned edge count. Very small/skewed cells and large cutoffs can require many periodic images.

### Warp (CUDA)

Warp PBC uses grid search with target bin width `2 Å`. Its optional `bin_width` control on `neighbor_list_pbc`, `neighbor_csr_pbc`, and `neighbor_matrix_pbc` is Warp-specific and is not part of the shared signature (generic `neighbor_list`, `neighbor_csr`, and `neighbor_matrix` omit `bin_width`). Import from `qqtools.plugins.qneighbor.cuda.warp` to use this option explicitly. Periodic windings must stay strictly inside `(-2**29, 2**29)` so `int32` wrap differences cannot overflow, and uncapped Warp outputs are limited to at most `2**31 - 1` edges (matching Warp's `int32` array shape and indexing limits).

### Triton (CUDA)

Triton PBC uses the optimized whole/stream/spatial query implementation. Periodic ghost expansion consumes memory and enforces explicit limits (at most `65536` base images per atom plus total ghost budget); exceeding them raises an error. Uncapped Triton OBC supports both `float32` and `float64` via fixed-size source tiles without the `65536`-atom single-tile cap (capped Triton OBC still supports at most `65536` atoms per graph).

Neither CUDA backend promises universal speed superiority; choose explicitly by import path when benchmarking a specific workload.

## Package Layout

```text
qneighbor/
  __init__.py     # top-level CUDA aliases
  _boundary.py    # shared OBC/PBC boundary selection
  cpu/
    obc.py
    pbc.py
    knn_obc.py
    knn_pbc.py
    _search.py
  cuda/
    warp/    # obc.py, pbc.py, knn_obc.py, knn_pbc.py and Warp query/preparation kernels
    triton/  # obc.py, pbc.py, knn_obc.py, knn_pbc.py and bounded periodic ghost queries
```
