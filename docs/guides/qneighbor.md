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

For known boundaries, two dedicated entry points avoid the generic boundary check (which can synchronize CUDA for tensor flags):

- `neighbor_list_obc(positions, cutoff, batch=None, max_neighbors=32)` returns only edges and avoids allocating zero offsets. `radius_graph` is its alias.
- `neighbor_list_pbc(positions, cutoff, batch=None, max_neighbors=32, *, cell=..., pbc=True)` returns edges and offsets. Pass a `cell` for periodic axes.

## Backend Selection by Import Path

The default CUDA interface accepts CUDA `float32`/`float64` positions of shape `(N, 3)`. On first search-function import or access, it selects Warp if installed, falling back to Triton only if Warp is absent. A broken installation raises its original error. The default namespace and `qqtools.plugins.qneighbor.cuda` bind the selected backend's functions directly; subsequent searches use those functions without a selection lock. Importing the package itself does not load either optional backend.

| Import `neighbor_list` from | Implementation |
| --- | --- |
| `qqtools.plugins.qneighbor` | Default CUDA backend |
| `qqtools.plugins.qneighbor.cuda.warp` | Warp |
| `qqtools.plugins.qneighbor.cuda.triton` | Triton |
| `qqtools.plugins.qneighbor.cpu` | SciPy on CPU |

Each path exports the same search names. For example, use `from qqtools.plugins.qneighbor.cuda.warp import neighbor_list_pbc` for periodic search with Warp. Explicit backends can coexist in one process; importing one does not select the default backend.

## Shared Input/Output Contract

- **Batching**: OBC accepts optional `int64` graph labels on the `positions` device. PBC requires nonnegative `int64` batch IDs, row-vector cells `(3, 3)` or `(B, 3, 3)`, and PBC flags `(3,)`, `(B, 3)`, or a Python `bool`. Single metadata rows broadcast. Pass `cell=None` for all-open PBC input.
- **Edges and offsets**: Returned `int64` edges `(2, E)` are `(source, target)`; `int64` offsets `(E, 3)` satisfy:
  `positions[target] - positions[source] + offset @ cell_for_target`.
- **Neighbor selection**: The default neighbor cap is `32` across these entries. Neighbors are nearest neighbors strictly inside the cutoff; self-edges with zero offset are excluded.
- **Autograd and ordering**: Searches do not record autograd; edge order is not part of the shared contract. FP32 near-ties can differ between backends.

## Backend Notes

### CPU (SciPy)

CPU searches accept CPU tensors with the same argument and result conventions and never select or load a CUDA backend (the default top-level interface remains CUDA-only):

- OBC uses direct `float64` squared distances for graphs with at most 64 atoms (bounding each distance matrix to `64²` entries) and KDTree pair queries for larger graphs.
- PBC uses a KDTree of periodic images. PBC cells must be finite and nonsingular, including partial PBC.
- Sparse neighborhoods use radius enumeration; dense neighborhoods use nearest-K queries with complete distance-tie repair. Shared selection keeps the nearest K incoming neighbors.
- CPU distance arithmetic is `float64`. The large-graph OBC and sparse periodic paths materialize in-cutoff candidates before applying K. Dense periodic queries reduce candidate storage, but complete distance-tie repair can still collect large groups. Periodic images themselves remain materialized, so memory is not bounded by returned edge count. Very small/skewed cells and large cutoffs can require many periodic images.

### Warp (CUDA)

Warp PBC uses grid search with target bin width `2 Å`. Its optional `bin_width` control is Warp-specific and is not part of the shared signature. Import the function from `qqtools.plugins.qneighbor.cuda.warp` to use this option explicitly.

### Triton (CUDA)

Triton PBC uses the optimized whole/stream/spatial query implementation. Periodic ghost expansion consumes memory and has explicit indexing/image-tile limits; exceeding them raises an error. Triton OBC currently supports at most `65536` atoms in an individual graph.

Neither CUDA backend promises universal speed superiority. See [the qneighbor validation record](../development/qneighbor-validation.md) for the rationale behind retaining grid search and withdrawing the experimental Warp auto interface.

## Package Layout

```text
qneighbor/
  __init__.py     # top-level CUDA aliases
  _boundary.py    # shared OBC/PBC boundary selection
  cpu/
    obc.py
    pbc.py
    _search.py
  cuda/
    warp/    # obc.py, pbc.py and Warp query/preparation kernels
    triton/  # obc.py, pbc.py and bounded periodic ghost queries
```
