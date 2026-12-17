"""Unit tests for the lazy ``qqtools.q3g`` facade."""

from __future__ import annotations

import importlib
import sys

import pytest


def test_q3g_lazy_import_does_not_eagerly_load_submodules(monkeypatch):
    for mod_name in (
        "qqtools.q3g",
        "qqtools.o3",
        "qqtools.plugins.qneighbor",
        "qqtools.torch.qscatter",
        "qqtools.plugins.qgraph",
    ):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)

    q3g = importlib.import_module("qqtools.q3g")
    expected = {
        "o3",
        "neighbor",
        "RowLayout",
        "SoftmaxLayout",
        "Topology",
        "edge_node_dot",
        "padded_softmax",
        "scatter",
        "scatter_add",
        "scatter_max",
        "scatter_mean",
        "scatter_min",
        "scatter_prod",
        "scatter_softmax",
        "scatter_sum",
        "sddmm",
        "segment_softmax",
        "segment_sum",
        "spmm",
    }
    assert "qqtools.o3" not in sys.modules
    assert "qqtools.plugins.qneighbor" not in sys.modules
    assert "qqtools.torch.qscatter" not in sys.modules
    assert "qqtools.plugins.qgraph" not in sys.modules
    assert set(q3g.__all__) == expected
    assert expected.issubset(set(dir(q3g)))


def test_q3g_exports_resolve_to_canonical_modules():
    from qqtools import q3g
    from qqtools.q3g import (
        RowLayout,
        SoftmaxLayout,
        Topology,
        edge_node_dot,
        neighbor,
        o3,
        padded_softmax,
        scatter,
        scatter_add,
        scatter_max,
        scatter_mean,
        scatter_min,
        scatter_prod,
        scatter_softmax,
        scatter_sum,
        sddmm,
        segment_softmax,
        segment_sum,
        spmm,
    )

    qgraph = importlib.import_module("qqtools.plugins.qgraph")
    qscatter = importlib.import_module("qqtools.torch.qscatter")
    assert q3g.o3 is o3 is importlib.import_module("qqtools.o3")
    assert q3g.neighbor is neighbor is importlib.import_module("qqtools.plugins.qneighbor")
    assert q3g.RowLayout is RowLayout is qgraph.RowLayout
    assert q3g.Topology is Topology is qgraph.Topology
    assert q3g.edge_node_dot is edge_node_dot is qgraph.edge_node_dot
    assert q3g.sddmm is sddmm is qgraph.sddmm
    assert q3g.segment_softmax is segment_softmax is qgraph.segment_softmax
    assert q3g.segment_sum is segment_sum is qgraph.segment_sum
    assert q3g.spmm is spmm is qgraph.spmm
    assert q3g.SoftmaxLayout is SoftmaxLayout is qscatter.SoftmaxLayout
    assert q3g.padded_softmax is padded_softmax is qscatter.padded_softmax
    assert q3g.scatter is scatter is qscatter.scatter
    assert q3g.scatter_add is scatter_add is qscatter.scatter_add
    assert q3g.scatter_max is scatter_max is qscatter.scatter_max
    assert q3g.scatter_mean is scatter_mean is qscatter.scatter_mean
    assert q3g.scatter_min is scatter_min is qscatter.scatter_min
    assert q3g.scatter_prod is scatter_prod is qscatter.scatter_prod
    assert q3g.scatter_softmax is scatter_softmax is qscatter.scatter_softmax
    assert q3g.scatter_sum is scatter_sum is qscatter.scatter_sum
    assert callable(q3g.scatter)

    with pytest.raises(AttributeError, match="no attribute 'graph'"):
        _ = q3g.graph
    with pytest.raises(AttributeError, match="no attribute 'softmax'"):
        _ = q3g.softmax
    with pytest.raises(AttributeError, match="no attribute 'unknown_attr'"):
        _ = q3g.unknown_attr
