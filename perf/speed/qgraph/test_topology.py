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
    can_attr = g.reorder_edges(raw_attr)
    restored = g.restore_edges(can_attr)
    assert torch.equal(restored, raw_attr)
    loss = (restored * torch.arange(1, 13, dtype=torch.float64).view(4, 3)).sum()
    loss.backward()
    assert torch.allclose(raw_attr.grad, torch.arange(1, 13, dtype=torch.float64).view(4, 3))

    # With build_inverse=True
    g_inv = qgraph.Topology.from_edges(src, dst, num_src=4, num_dst=4, build_inverse=True)
    assert g_inv.inv_order is not None
    assert torch.equal(g_inv.restore_edges(g_inv.reorder_edges(raw_attr.detach())), raw_attr.detach())


def test_topology_assume_sorted_and_with_source():
    src = torch.tensor([2, 0, 1, 3], dtype=torch.int64)
    dst = torch.tensor([0, 0, 2, 3], dtype=torch.int64)
    g = qgraph.Topology.from_edges(src, dst, num_src=5, num_dst=4, assume_sorted_by_dst=True)
    assert g.edge_order is None
    assert g.inv_order is None
    attr = torch.randn(4, 2)
    assert g.reorder_edges(attr) is attr
    assert g.restore_edges(attr) is attr

    # Unsorted topology + with_source raw vs canonical sharing _rows
    src_raw = torch.tensor([3, 1, 2, 0], dtype=torch.int64)
    dst_raw = torch.tensor([2, 0, 2, 1], dtype=torch.int64)
    g_all = qgraph.Topology.from_edges(src_raw, dst_raw, num_src=4, num_dst=3)
    all2real = torch.tensor([1, 0, 1, 0], dtype=torch.int64)
    g_real_can = g_all.with_source(all2real[g_all.edge_src], num_src=2, input_order="canonical")
    g_real_raw = g_all.with_source(all2real[src_raw], num_src=2, input_order="raw")
    assert g_real_can._rows is g_all._rows
    assert g_real_raw._rows is g_all._rows
    assert torch.equal(g_real_can.edge_src, g_real_raw.edge_src)
    assert g_real_can.col_ptr is not None and g_real_raw.col_ptr is not None
    assert torch.equal(g_real_can.col_ptr, g_real_raw.col_ptr)
    assert torch.equal(g_real_can.col_edge, g_real_raw.col_edge)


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
    with pytest.raises(ValueError, match="does not match topology edge count"):
        g.with_source(src[:1], num_src=2, input_order="canonical")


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
            input_order="canonical",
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
