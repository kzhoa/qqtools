# `qgraph` & `q3g` User Guide

`qqtools.plugins.qgraph` provides deterministic, zero-atomic CSR sparse graph primitives (CUDA FP32 Triton kernels with pure-PyTorch deterministic fallback and higher-order autograd support). All public graph and scatter entry points are also re-exported lazily through the flat `qqtools.q3g` facade.

## Quick Start (`qqtools.q3g`)

```python
from qqtools import q3g

# 1. One-off row ops directly on raw COO dst indices (no explicit preprocessing required)
alpha = q3g.segment_softmax(logits, dst=dst, num_dst=n, edge_weight=envelope, sink_logit=b0)
agg = q3g.segment_sum(messages, dst=dst, num_dst=n)

# 2. Multi-layer GNN / MLIP pipeline with shared Topology (preprocess once)
topo = q3g.Topology.from_coo(src, dst, num_src=ns, num_dst=nd)
envelope_c = topo.reorder_edges(envelope)

for layer in layers:
    scores = q3g.sddmm(q, k, topo, num_heads=H)
    alpha = q3g.segment_softmax(scores, topo, edge_weight=envelope_c, sink_logit=b0)
    out = q3g.spmm(alpha, v, topo)
```

`q3g` also exposes the atomic scatter family directly as functions (`q3g.scatter`, `q3g.scatter_sum`, `q3g.scatter_add`, `q3g.scatter_mean`, `q3g.scatter_max`, `q3g.scatter_min`, `q3g.scatter_prod`, `q3g.scatter_softmax`, `q3g.padded_softmax`, `q3g.SoftmaxLayout`) alongside `q3g.o3` and `q3g.neighbor`.

## Layout & Edge-Order Contract

Three reusable layout types exist across `qqtools`; they differ in **who manages edge reordering** and **what metadata they carry**:

| API / Layout | Purpose | Input Edge Order | Output Edge Order (`segment_softmax`) | Who Reorders? |
| --- | --- | --- | --- | --- |
| `SoftmaxLayout.softmax(x)` (`qscatter`) | Self-contained multi-layer dense/padded/scatter softmax | **raw** | **raw** | Internal (`SoftmaxLayout` restores automatically) |
| `q3g.segment_softmax(x, dst=dst)` / `segment_sum(..., dst=dst)` | One-off bare CSR row op on raw COO `dst` | **raw** | **raw** | Internal (sorts & restores per call) |
| `q3g.segment_softmax(x, row_ptr=ptr)` / `segment_sum(..., row_ptr=ptr)` | Bare CSR row op on existing CSR `row_ptr` | **CSR** | **CSR** | Caller (already CSR-ordered) |
| `RowLayout` + `q3g.segment_softmax(x, rows)` / `segment_sum(x, rows)` | Reusable single-axis CSR grouping (no source/transpose index) | **CSR** | **CSR** | Caller via `rows.reorder_edges` / `rows.restore_edges` |
| `Topology` + `spmm` / `sddmm` / `segment_softmax` / `segment_sum` / `edge_node_dot` | Full two-sided graph topology (forward CSR + transpose CSC for source gradients) | **CSR** | **CSR** | Caller via `topo.reorder_edges` / `topo.restore_edges` |

> **Edge-order definitions**:
> - **raw**: caller-supplied edge sequence before `qgraph`'s destination-row permutation.
> - **CSR** (CSR row order): edges stably grouped by destination row to match `row_ptr`. Within each row, source indices are not required to be sorted and parallel duplicate edges (e.g. periodic images) are preserved.
>
> **Important**: When `RowLayout.from_index(index, ...)` or `Topology.from_coo(src, dst, ...)` is built from an unsorted index, edge tensors (`logits`, `edge_weight`, `edge_basis`, etc.) **must** be aligned once via `layout.reorder_edges(x)` before calling CSR-ordered ops. Passing un-reordered raw edge tensors into a `RowLayout` or `Topology` will silently compute over mismatched edges.

## Constructing `Topology` and `RowLayout`

- **From COO edges**: `Topology.from_coo(src, dst, num_src=ns, num_dst=nd)` (permanent equivalent of `Topology.from_edges`). Graph-convention `(src, dst)` corresponds to sparse matrix $A_{\mathrm{dst}, \mathrm{src}}$; for a SciPy COO matrix `adj`, pass `(adj.col, adj.row)`.
- **From forward CSR**: `Topology.from_csr(row_ptr, edge_src, num_src=ns)` avoids re-sorting `dst` when edges are already CSR-ordered. Set `validate=True` to opt in to D2H monotonicity/bounds checks; default `validate=False` keeps GPU hot paths sync-free.
- **Skipping transpose CSC**: Pass `build_transpose=False` for inference or when source-node features do not require gradients.
- **Ghost-node views**: `topo_real = topo_all.with_source(src_real, num_src=n_real, input_order="csr")` reuses the shared `RowLayout` (`topo_real.rows is topo_all.rows`) with a separate source index (`input_order="raw"` if `src_real` is in caller-supplied raw edge order, `"csr"` if already aligned with `topo_all.row_ptr`).
- **Single-axis grouping**: `RowLayout.from_index(index, num_rows=n)` or `RowLayout.from_csr(row_ptr, num_edges=E)` when only `segment_softmax` / `segment_sum` is needed.

## Key Operator Semantics

### `sddmm(a, b, topo, *, num_heads=None)`

Computes per-edge sampled dot products in `topo` CSR row order:

$$Y_{e, h} = \sum_{m, k} A_{\mathrm{dst}(e), m, h, k}\, B_{\mathrm{src}(e), m, h, k}$$

- `a` has shape `[N_dst, *M, H*K]` (destination / query side); `b` has shape `[N_src, *M, H*K]` (source / key side).
- `num_heads=None` defaults to `a.shape[-1]` (`K = 1`):
  - `[N, 128]` with `num_heads=None` → `[E, 128]` (channel-wise product)
  - `[N, 128]` with `num_heads=1` → `[E, 1]` (scalar dot product)
  - `[N, 16, 128]` with `num_heads=8` → `[E, 8]` (8-head dot product)

### `segment_softmax(logits, topo=None, *, dst=None, row_ptr=None, num_dst=None, edge_weight=None, sink_logit=None)`

With optional `edge_weight` ($c_e \ge 0$) and attention `sink_logit` ($b$, scalar / `(H,)` / `(N_dst, H)`):

$$\alpha_{e, h} = \frac{c_{e, h}\, e^{z_{e, h}}}{e^{b_{\mathrm{dst}(e), h}} + \sum_{e':\,\mathrm{dst}(e') = \mathrm{dst}(e)} c_{e', h}\, e^{z_{e', h}}}$$

When both `edge_weight` and `sink_logit` are `None`, reduces to standard grouped softmax over incoming edges per destination node.

## `torch.compile` and Autograd Notes

- Construct reusable `RowLayout` / `Topology` objects under `torch.no_grad()` rather than `torch.inference_mode()` when they will be used in autograd training.
- For `torch.compile(fullgraph=True)` on bare calls or `RowLayout`, pass `num_dst` (with `dst=`) or `num_edges` (with `RowLayout.from_csr`) explicitly to avoid data-dependent `.item()` scalar reads.
- `torch.compile` supports 1st-order training; 2nd-order conservative-force training (`create_graph=True`) should run in eager mode with `qgraph` Triton kernels.
