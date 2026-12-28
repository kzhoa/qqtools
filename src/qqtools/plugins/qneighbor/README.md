# Choosing a qneighbor import

**The default import is CUDA-only.** Use
`from qqtools.plugins.qneighbor import neighbor_list` for CUDA tensors.
CPU tensors require an explicit CPU import:
`from qqtools.plugins.qneighbor.cpu import neighbor_list`.

Read `from qqtools.plugins.qneighbor.cuda.warp import neighbor_list_pbc` in two
parts. The path `cuda.warp` selects the device and backend. The function name
`neighbor_list_pbc` selects the periodic neighbor search. Switching to Triton
changes only the import path.

## Choose the function by output format and boundary condition

For exact kNN use `knn_list`, `knn_list_obc`, `knn_list_pbc`, `knn_matrix`,
`knn_matrix_obc` or `knn_matrix_pbc`. They follow the table below with
`k` replacing both `cutoff` and `max_neighbors`. Open rows can have fewer
than k neighbors. Periodic rows count distinct images including nonzero
self images. See the [kNN contract and limits](../../../../docs/guides/qneighbor.md#exact-knn-without-a-cutoff).

Radius searches provide three output layouts:

- **`neighbor_list*`** (`max_neighbors: int | None = 32`) returns variable-length sparse COO edge lists `(2, E)` (`int64`).
- **`neighbor_csr*`** (`max_neighbors: int | None = 32`) returns variable-length target-major CSR arrays `row_ptr` `(N + 1,)` and `edge_src` `(E,)` (`int64`), avoiding `edge_dst` materialization and downstream target sorting.
- **`neighbor_matrix*`** (`max_neighbors: int = 32`) returns fixed-shape padded neighbor matrices `(N, K)` (`int32`) plus per-atom `counts` `(N,)` (`int32`). Passing `max_neighbors=None` raises `TypeError`. Valid neighbors are compacted into slots `0 .. counts[i] - 1`; padded slots hold `fill_value` (default `-1`) and zero shifts.

| Function | When to use it | Returns |
| --- | --- | --- |
| `neighbor_list` | General edge-list entry point. Pass `pbc` to select the boundary condition at call time. The default is open. | `(edge_index, cell_offsets)`, with zero offsets for open boundaries |
| `neighbor_list_obc` | Open boundary conditions (OBC) edge list. Skip allocating offsets. | `edge_index` |
| `neighbor_list_pbc` | Periodic boundary conditions (PBC) edge list. Supply a lattice `cell` to include periodic images. | `(edge_index, cell_offsets)` |
| `neighbor_csr` | General direct-CSR entry point. Pass `pbc` to select the boundary condition at call time. The default is open. | `(row_ptr, edge_src, cell_offsets)` (`int64`), with zero offsets for open boundaries |
| `neighbor_csr_obc` | OBC direct CSR. Skip allocating offsets. | `(row_ptr, edge_src)` (`int64`) |
| `neighbor_csr_pbc` | PBC direct CSR. Supply a lattice `cell` to include periodic images. | `(row_ptr, edge_src, cell_offsets)` (`int64`) |
| `neighbor_matrix` | General padded-matrix entry point. Pass `pbc` to select the boundary condition at call time. The default is open. | `(nbr_idx, nbr_shifts, counts)` (`int32`), with zero shifts for open boundaries |
| `neighbor_matrix_obc` | OBC padded matrix. Skip allocating shifts. | `(nbr_idx, counts)` (`int32`) |
| `neighbor_matrix_pbc` | PBC padded matrix. Supply a lattice `cell` to include periodic images. | `(nbr_idx, nbr_shifts, counts)` (`int32`) |

### Zero-sync & CUDA Graph fast path (`neighbor_matrix*`)

On the **Warp CUDA backend** (`qqtools.plugins.qneighbor.cuda.warp`, which is
selected by default when Warp is installed), with `float32` or `float64`
positions, passing `validate=False` together with an explicit `num_graphs=B`
(and a Python `bool` `pbc` when using `neighbor_matrix` / `neighbor_matrix_pbc`)
avoids all host-device (D2H) synchronizations and supports
`torch.cuda.CUDAGraph` capture and `torch.compile`. Callers that strictly
require CUDA Graph capture should import from
`qqtools.plugins.qneighbor.cuda.warp` directly (the Triton fallback, `float16`
positions, and variable-length `neighbor_list*` / `neighbor_csr*` outputs do
not guarantee zero-sync capture):

```python
from qqtools.plugins.qneighbor.cuda.warp import neighbor_matrix_pbc

nbr_idx, nbr_shifts, counts = neighbor_matrix_pbc(
    positions,
    cutoff=6.0,
    batch=batch,
    max_neighbors=32,
    cell=cell,
    pbc=True,
    num_graphs=B,
    validate=False,
)
```

When `validate=False`, callers must guarantee that positions are finite,
periodic `cell` matrices are non-singular, and `batch` IDs are nonnegative,
contiguous (`0 .. num_graphs - 1`), and **sorted in non-decreasing order**
(grouped by graph). Interleaved `batch` IDs require the default
`validate=True`. Note also that the optional `bin_width` keyword argument on
`neighbor_list_pbc` / `neighbor_csr_pbc` / `neighbor_matrix_pbc` is Warp-specific.

For example, these two atoms are 0.9 units apart in open space and 0.1 units
apart across the boundary of a unit cell:

```python
import torch
from qqtools.plugins.qneighbor.cpu import neighbor_list_obc, neighbor_list_pbc

positions = torch.tensor([[0.05, 0.0, 0.0], [0.95, 0.0, 0.0]])
edges = neighbor_list_obc(positions, cutoff=0.2)  # No neighbors.
edges, shifts = neighbor_list_pbc(positions, cutoff=0.2, cell=torch.eye(3))
# Each atom has the other as a neighbor across the periodic x boundary.
```

## Choose the import path by device and backend

Each path below exports `neighbor_list*`, `neighbor_csr*`, and `neighbor_matrix*` families.
The examples use `neighbor_list` so you can see exactly which part of the import
changes.

| Device and backend | Import |
| --- | --- |
| CUDA, default selection | `from qqtools.plugins.qneighbor import neighbor_list` |
| CUDA, explicit Warp | `from qqtools.plugins.qneighbor.cuda.warp import neighbor_list` |
| CUDA, explicit Triton | `from qqtools.plugins.qneighbor.cuda.triton import neighbor_list` |
| CPU, SciPy | `from qqtools.plugins.qneighbor.cpu import neighbor_list` |

The top-level path and `qqtools.plugins.qneighbor.cuda` select Warp on first
function access and fall back to Triton if Warp is absent.

## Batch ID and numerical boundary contract

Callers are responsible for passing valid, nonnegative, contiguous `int64` graph
IDs (`0 .. B - 1`), preferably ordered/grouped by graph. `qneighbor` does **not**
compact or remap sparse, out-of-range, or pathological `batch` indices: GPU
workspaces scale with `max(batch) + 1`, so passing sparse gaps (e.g. `[0, 10**6]`)
or otherwise malformed batch indices is unsupported and may cause excessive memory
allocation, OOM, or severe performance degradation.

Radius searches compare squared distances strictly (`<`) against
`cutoff_working * cutoff_working` evaluated in the search working precision
(`float64` on CPU/FP64 CUDA, `float32` on FP32/FP16/BF16 CUDA), excluding points
at the representable cutoff boundary. Membership within a few ULPs of `cutoff`
and near distance ties may vary across backends, layouts, and OBC/PBC routes.

With `max_neighbors=None`, `neighbor_list*` and `neighbor_csr*` enumerate all
strict-cutoff neighbors subject to backend limits: target grouping is guaranteed
and same-backend COO matches expanded CSR, within-row order is unspecified, and
repeated identical calls are reproducible. Variable-length uncapped calls
synchronize with the host (not CUDA Graph captureable) and eliminate the
`O(N * k)` heap using two-pass GPU work, though outputs still scale with `E`
(e.g., 40 B/edge for periodic `int64` COO). See
[qneighbor User Guide](../../../../docs/guides/qneighbor.md#uncapped-radius-search-max_neighborsnone)
for full contract, memory model, and backend limits.
