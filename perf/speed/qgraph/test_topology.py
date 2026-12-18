from __future__ import annotations

import pytest
import torch
from torch.utils import _pytree

from qqtools import plugins
from qqtools.plugins import qgraph


def test_plugin_lazy_export():
    assert "qgraph" in plugins.__all__
    assert plugins.qgraph is qgraph
    assert hasattr(qgraph, "Topology")
    assert hasattr(qgraph, "spmm")
    assert hasattr(qgraph, "sddmm")
    assert hasattr(qgraph, "segment_sum")


def test_topology_multigraph_selfloop_isolated_and_reorder_restore():
    # Parallel PBC edges (1 -> 2 repeated), self-loop (0 -> 0), isolated dst=1 and src=3
    src = torch.tensor([1, 0, 1, 2], dtype=torch.int32)
    dst = torch.tensor([2, 0, 2, 0], dtype=torch.int32)

    g = qgraph.Topology.from_edges(src, dst, num_src=4, num_dst=4, build_inverse=False)
    assert g.num_src == 4
    assert g.num_dst == 4
    assert g.num_edges == 4
    assert g.edge_src.dtype is torch.int64
    assert g.edge_dst.dtype is torch.int64
    assert g.edge_src.is_contiguous()
    assert g.edge_dst.is_contiguous()
    assert g.row_ptr.tolist() == [0, 2, 2, 4, 4]  # isolated dst=1 repeats 2, dst=3 repeats 4
    assert g.col_ptr is not None
    assert g.col_ptr.tolist() == [0, 1, 3, 4, 4]  # isolated src=3 repeats 4
    assert g.edge_order is not None
    assert g.inv_order is None

    # Differentiable reorder/restore round-trip without prebuilt inv_order
    raw_attr = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    csr_attr = g.reorder_edges(raw_attr)
    restored = g.restore_edges(csr_attr)
    assert torch.equal(restored, raw_attr)
    loss = (restored * torch.arange(1, 13, dtype=torch.float64).view(4, 3)).sum()
    loss.backward()
    assert torch.allclose(raw_attr.grad, torch.arange(1, 13, dtype=torch.float64).view(4, 3))

    # With build_inverse=True
    g_inv = qgraph.Topology.from_edges(src, dst, num_src=4, num_dst=4, build_inverse=True)
    assert g_inv.inv_order is not None
    assert torch.equal(g_inv.restore_edges(g_inv.reorder_edges(raw_attr.detach())), raw_attr.detach())

    # Within-row src indices need not be sorted and duplicate edges are preserved stably
    src_unsorted_row = torch.tensor([3, 1, 3, 2, 0], dtype=torch.int64)
    dst_unsorted_row = torch.tensor([1, 0, 1, 0, 1], dtype=torch.int64)
    g_u = qgraph.Topology.from_coo(src_unsorted_row, dst_unsorted_row, num_src=4, num_dst=2)
    assert g_u.row_ptr.tolist() == [0, 2, 5]
    # dst=0 gets [1, 2], dst=1 preserves unsorted [3, 3, 0] in stable input order
    assert g_u.edge_src.tolist() == [1, 2, 3, 3, 0]
    g_u_csr = qgraph.Topology.from_csr(g_u.row_ptr, g_u.edge_src, num_src=4, validate=True)
    assert g_u_csr.edge_src.tolist() == [1, 2, 3, 3, 0]


def test_topology_assume_sorted_and_with_source():
    src = torch.tensor([2, 0, 1, 3], dtype=torch.int64)
    dst = torch.tensor([0, 0, 2, 3], dtype=torch.int64)
    g = qgraph.Topology.from_edges(src, dst, num_src=5, num_dst=4, assume_sorted_by_dst=True)
    assert g.edge_order is None
    assert g.inv_order is None
    attr = torch.randn(4, 2)
    assert g.reorder_edges(attr) is attr
    assert g.restore_edges(attr) is attr

    # Unsorted topology + with_source raw vs csr sharing _rows
    src_raw = torch.tensor([3, 1, 2, 0], dtype=torch.int64)
    dst_raw = torch.tensor([2, 0, 2, 1], dtype=torch.int64)
    g_all = qgraph.Topology.from_edges(src_raw, dst_raw, num_src=4, num_dst=3)
    all2real = torch.tensor([1, 0, 1, 0], dtype=torch.int64)
    g_real_csr = g_all.with_source(all2real[g_all.edge_src], num_src=2, input_order="csr")
    g_real_raw = g_all.with_source(all2real[src_raw], num_src=2, input_order="raw")
    assert g_real_csr._rows is g_all._rows
    assert g_real_raw._rows is g_all._rows
    assert torch.equal(g_real_csr.edge_src, g_real_raw.edge_src)
    assert g_real_csr.col_ptr is not None and g_real_raw.col_ptr is not None
    assert torch.equal(g_real_csr.col_ptr, g_real_raw.col_ptr)
    assert torch.equal(g_real_csr.col_edge, g_real_raw.col_edge)


def test_topology_strided_inputs_and_empty_graphs():
    edge_index = torch.tensor([[0, 2, 1], [1, 0, 2]], dtype=torch.int64)
    g = qgraph.Topology.from_edges(edge_index.T[:, 0], edge_index.T[:, 1], num_src=3, num_dst=3)
    assert g.edge_src.is_contiguous()
    assert g.edge_dst.is_contiguous()

    for n_src, n_dst in [(0, 0), (0, 3), (3, 0), (3, 4)]:
        empty = torch.empty((0,), dtype=torch.int64)
        ge = qgraph.Topology.from_edges(empty, empty, num_src=n_src, num_dst=n_dst)
        assert ge.num_edges == 0
        assert ge.row_ptr.tolist() == [0] * (n_dst + 1)
        assert ge.col_ptr is not None
        assert ge.col_ptr.tolist() == [0] * (n_src + 1)


def test_topology_validation_and_dtype_errors():
    src = torch.tensor([0, 1], dtype=torch.int64)
    dst = torch.tensor([1, 0], dtype=torch.int64)

    with pytest.raises(TypeError, match="int32 or torch.int64"):
        qgraph.Topology.from_edges(src.to(torch.uint8), dst, num_src=2, num_dst=2)
    with pytest.raises(TypeError, match="int32 or torch.int64"):
        qgraph.Topology.from_edges(src.to(torch.uint64), dst, num_src=2, num_dst=2)
    with pytest.raises(TypeError, match="int32 or torch.int64"):
        qgraph.Topology.from_edges(src.float(), dst, num_src=2, num_dst=2)
    with pytest.raises(TypeError, match="int32 or torch.int64"):
        qgraph.Topology.from_edges(src.bool(), dst, num_src=2, num_dst=2)

    with pytest.raises(ValueError, match="non-decreasing"):
        qgraph.Topology.from_edges(src, dst, num_src=2, num_dst=2, assume_sorted_by_dst=True, validate=True)
    with pytest.raises(ValueError, match="range"):
        qgraph.Topology.from_edges(torch.tensor([0, 2]), dst, num_src=2, num_dst=2, validate=True)
    with pytest.raises(ValueError, match="range"):
        qgraph.Topology.from_edges(torch.tensor([-1, 0]), dst, num_src=2, num_dst=2, validate=True)
    with pytest.raises(ValueError, match="num_nodes is 0"):
        qgraph.Topology.from_edges(src, dst, num_src=0, num_dst=2, validate=True)
    with pytest.raises(ValueError, match="identical length"):
        qgraph.Topology.from_edges(src[:1], dst, num_src=2, num_dst=2)

    g = qgraph.Topology.from_edges(src, dst, num_src=2, num_dst=2)
    with pytest.raises(ValueError, match="input_order"):
        g.with_source(src, num_src=2, input_order="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="input_order"):
        g.with_source(src, num_src=2, input_order="canonical")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="does not match topology edge count"):
        g.with_source(src[:1], num_src=2, input_order="csr")


def test_topology_pytree_roundtrip():
    src = torch.tensor([2, 0, 1, 2], dtype=torch.int64)
    dst = torch.tensor([1, 0, 2, 0], dtype=torch.int64)

    g_t = qgraph.Topology.from_edges(src, dst, num_src=3, num_dst=3, build_transpose=True)
    assert g_t._source._num_src is None
    leaves_t, spec_t = _pytree.tree_flatten(g_t)
    # No Python int leaf in transpose=True path
    assert all(isinstance(x, torch.Tensor) for x in leaves_t)
    g_t2 = _pytree.tree_unflatten(leaves_t, spec_t)
    assert g_t2.num_src == 3 and g_t2.num_dst == 3
    assert torch.equal(g_t2.row_ptr, g_t.row_ptr)
    assert g_t2.col_ptr is not None and g_t.col_ptr is not None
    assert torch.equal(g_t2.col_ptr, g_t.col_ptr)

    g_nt = qgraph.Topology.from_edges(src, dst, num_src=5, num_dst=3, build_transpose=False)
    assert g_nt._source._num_src == 5
    leaves_nt, spec_nt = _pytree.tree_flatten(g_nt)
    g_nt2 = _pytree.tree_unflatten(leaves_nt, spec_nt)
    assert g_nt2.num_src == 5 and g_nt2.num_dst == 3
    assert g_nt2.col_ptr is None


def test_topology_constructed_under_inference_mode_usable_in_training():
    # Regression for R2 P2: topologies built inside inference_mode must work in subsequent training
    with torch.inference_mode():
        src = torch.tensor([0, 1, 2, 0], dtype=torch.int64)
        dst = torch.tensor([1, 2, 0, 2], dtype=torch.int64)
        g = qgraph.Topology.from_edges(src, dst, num_src=3, num_dst=3)
        g_real = g.with_source(
            torch.tensor([0, 1, 0, 1], dtype=torch.int64),
            num_src=2,
            input_order="csr",
        )

    w = torch.randn(4, 2, requires_grad=True)
    x = torch.randn(3, 2, 4, requires_grad=True)
    xr = torch.randn(2, 2, 4, requires_grad=True)
    b = torch.randn(4, 4, requires_grad=True)
    xn = torch.randn(2, 4, 3, requires_grad=True)

    y = qgraph.spmm(w, x, g)
    yr = qgraph.spmm(w, xr, g_real)
    ed = qgraph.edge_node_dot(b, xn, g_real, groups=(1, 3), side="src")
    (y.pow(2).sum() + yr.pow(2).sum() + ed.pow(2).sum()).backward()
    assert w.grad is not None and x.grad is not None and xr.grad is not None and xn.grad is not None


def test_topology_from_coo_from_csr_and_row_layout():
    src = torch.tensor([1, 0, 1, 2], dtype=torch.int64)
    dst = torch.tensor([2, 0, 2, 0], dtype=torch.int64)

    g_edges = qgraph.Topology.from_edges(src, dst, num_src=4, num_dst=4)
    g_coo = qgraph.Topology.from_coo(src, dst, num_src=4, num_dst=4)
    assert torch.equal(g_coo.row_ptr, g_edges.row_ptr)
    assert torch.equal(g_coo.edge_src, g_edges.edge_src)
    assert torch.equal(g_coo.edge_dst, g_edges.edge_dst)
    assert g_coo.col_ptr is not None and g_edges.col_ptr is not None
    assert torch.equal(g_coo.col_ptr, g_edges.col_ptr)
    assert isinstance(g_coo.rows, qgraph.RowLayout)
    assert g_coo.rows is g_coo._rows

    # from_csr matches CSR-ordered from_edges with zero reordering
    g_csr = qgraph.Topology.from_csr(g_edges.row_ptr.to(torch.int32), g_edges.edge_src.to(torch.int32), num_src=4)
    assert g_csr.num_src == 4
    assert g_csr.num_dst == 4
    assert g_csr.num_edges == 4
    assert g_csr.edge_order is None
    assert torch.equal(g_csr.row_ptr, g_edges.row_ptr)
    assert torch.equal(g_csr.edge_dst, g_edges.edge_dst)
    assert torch.equal(g_csr.edge_src, g_edges.edge_src)
    assert g_csr.col_ptr is not None and torch.equal(g_csr.col_ptr, g_edges.col_ptr)

    # Empty graph from_csr and opt-in validate=True errors
    g_empty = qgraph.Topology.from_csr(
        torch.zeros((4,), dtype=torch.int64), torch.empty((0,), dtype=torch.int64), num_src=2, validate=True
    )
    assert g_empty.num_dst == 3 and g_empty.num_edges == 0
    with pytest.raises(ValueError, match="row_ptr\\[0\\]"):
        qgraph.Topology.from_csr(torch.tensor([1, 2]), torch.tensor([0, 1]), num_src=2, validate=True)
    with pytest.raises(ValueError, match="row_ptr\\[-1\\]"):
        qgraph.Topology.from_csr(torch.tensor([0, 1]), torch.tensor([0, 1]), num_src=2, validate=True)
    with pytest.raises(ValueError, match="non-decreasing"):
        qgraph.Topology.from_csr(torch.tensor([0, 2, 1, 2]), torch.tensor([0, 1]), num_src=2, validate=True)

    # Public RowLayout.from_index / from_csr + pytree roundtrip
    rows_idx = qgraph.RowLayout.from_index(dst, num_rows=4, build_inverse=True)
    assert rows_idx.num_rows == 4 and rows_idx.num_edges == 4
    assert torch.equal(rows_idx.row_ptr, g_edges.row_ptr)
    attr = torch.randn(4, 3, requires_grad=True)
    assert torch.equal(rows_idx.restore_edges(rows_idx.reorder_edges(attr)), attr)

    rows_csr = qgraph.RowLayout.from_csr(g_edges.row_ptr)
    assert torch.equal(rows_csr.edge_dst, g_edges.edge_dst)
    leaves, spec = _pytree.tree_flatten(rows_idx)
    rows_rt = _pytree.tree_unflatten(leaves, spec)
    assert torch.equal(rows_rt.row_ptr, rows_idx.row_ptr)
    assert torch.equal(rows_rt.edge_dst, rows_idx.edge_dst)

    # Zero-sync structural shape checks
    with pytest.raises(ValueError, match="0 rows"):
        qgraph.RowLayout.from_csr(torch.tensor([0]), num_edges=3)
    with pytest.raises(ValueError, match="num_rows is 0"):
        qgraph.RowLayout.from_index(dst, num_rows=0)
    with pytest.raises(ValueError, match="num_src is 0"):
        qgraph.Topology.from_csr(g_edges.row_ptr, g_edges.edge_src, num_src=0)
