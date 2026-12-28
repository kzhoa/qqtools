"""Integration tests verifying qneighbor neighbor_csr* with qgraph Topology and segment_sum."""

from __future__ import annotations

import importlib
import importlib.util

import pytest
import torch

from qqtools.plugins.qgraph import Topology, segment_softmax, segment_sum

pytestmark = pytest.mark.integration

_BACKENDS = [
    pytest.param("cpu", "cpu", id="cpu"),
    *[
        pytest.param(
            f"cuda.{backend}",
            "cuda",
            id=backend,
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(
                    not torch.cuda.is_available() or importlib.util.find_spec(backend) is None,
                    reason=f"CUDA and {backend} required",
                ),
            ],
        )
        for backend in ("warp", "triton")
    ],
]


@pytest.mark.parametrize("namespace,device", _BACKENDS)
@pytest.mark.parametrize("is_periodic", [False, True])
def test_qneighbor_csr_feeds_qgraph_topology_and_segment_sum(namespace, device, is_periodic):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    g = torch.Generator().manual_seed(101)
    n = 40
    batch = torch.repeat_interleave(torch.arange(2, dtype=torch.long), n // 2).to(device)
    if is_periodic:
        cell = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0).repeat(2, 1, 1) * 8.0
        pos = (torch.rand((n, 3), generator=g, dtype=torch.float32) * 8.0).to(device)
        row_ptr, edge_src, csr_offsets = backend.neighbor_csr_pbc(
            pos, 4.0, batch, max_neighbors=16, cell=cell, pbc=True
        )
        ref_edges, ref_offsets = backend.neighbor_list_pbc(pos, 4.0, batch, max_neighbors=16, cell=cell, pbc=True)
    else:
        pos = (torch.randn((n, 3), generator=g, dtype=torch.float32) * 2.5).to(device)
        row_ptr, edge_src = backend.neighbor_csr_obc(pos, 4.0, batch, max_neighbors=16)
        csr_offsets = None
        ref_edges = backend.neighbor_list_obc(pos, 4.0, batch, max_neighbors=16)
        ref_offsets = None

    topo_csr = Topology.from_csr(row_ptr, edge_src, num_src=n, validate=True)
    topo_coo = Topology.from_coo(ref_edges[0], ref_edges[1], num_src=n, num_dst=n, validate=True)
    assert topo_csr.num_edges == topo_coo.num_edges
    torch.testing.assert_close(topo_csr.row_ptr, topo_coo.row_ptr)

    # Compare node aggregation via segment_sum(..., row_ptr=row_ptr) against COO reference.
    node_feat = torch.randn((n, 8), generator=g, dtype=torch.float32).to(device)
    if is_periodic:
        assert csr_offsets is not None and ref_offsets is not None
        csr_edge_feat = node_feat[edge_src] + csr_offsets.to(node_feat.dtype).sum(dim=-1, keepdim=True)
        coo_edge_feat = node_feat[ref_edges[0]] + ref_offsets.to(node_feat.dtype).sum(dim=-1, keepdim=True)
    else:
        csr_edge_feat = node_feat[edge_src]
        coo_edge_feat = node_feat[ref_edges[0]]

    out_csr = segment_sum(csr_edge_feat, row_ptr=row_ptr)
    out_coo = segment_sum(coo_edge_feat, dst=ref_edges[1], num_dst=n)
    torch.testing.assert_close(out_csr, out_coo, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
def test_qneighbor_csr_qgraph_empty_and_isolated_nodes(namespace, device):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    # Empty graph
    empty = torch.zeros((0, 3), device=device)
    row_ptr, edge_src = backend.neighbor_csr_obc(empty, 2.0)
    topo = Topology.from_csr(row_ptr, edge_src, num_src=0, validate=True)
    assert topo.num_edges == 0 and topo.num_dst == 0

    # Non-empty graph with 0 edges (all nodes isolated)
    far = torch.tensor([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [100.0, 0.0, 0.0]], device=device)
    row_ptr, edge_src = backend.neighbor_csr_obc(far, 1.0)
    topo_iso = Topology.from_csr(row_ptr, edge_src, num_src=3, validate=True)
    assert topo_iso.num_edges == 0 and topo_iso.num_dst == 3
    out = segment_sum(torch.empty((0, 4), device=device), row_ptr=row_ptr)
    assert out.shape == (3, 4) and not bool(out.any())


@pytest.mark.parametrize("namespace,device", _BACKENDS)
@pytest.mark.parametrize("is_periodic", [False, True])
def test_qneighbor_uncapped_csr_qgraph_integration(namespace, device, is_periodic):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    g = torch.Generator().manual_seed(202)
    n = 48
    if is_periodic:
        # Small cell + cutoff 2.5 produces degrees > 32 and parallel periodic images (including self-images).
        cell = torch.eye(3, dtype=torch.float32, device=device) * 2.0
        pos = (torch.rand((n, 3), generator=g, dtype=torch.float32) * 2.0).to(device)
        batch = torch.zeros(n, dtype=torch.long, device=device)
        row_ptr, edge_src, csr_offsets = backend.neighbor_csr_pbc(
            pos, 2.5, batch, max_neighbors=None, cell=cell, pbc=True
        )
        ref_edges, ref_offsets = backend.neighbor_list_pbc(pos, 2.5, batch, max_neighbors=None, cell=cell, pbc=True)
        assert bool((csr_offsets.abs().sum(dim=-1) > 0).any())
    else:
        # Dense cluster with degree > 32.
        pos = (torch.randn((n, 3), generator=g, dtype=torch.float32) * 0.5).to(device)
        batch = torch.zeros(n, dtype=torch.long, device=device)
        row_ptr, edge_src = backend.neighbor_csr_obc(pos, 4.0, batch, max_neighbors=None)
        csr_offsets = None
        ref_edges = backend.neighbor_list_obc(pos, 4.0, batch, max_neighbors=None)
        ref_offsets = None

    assert int((row_ptr[1:] - row_ptr[:-1]).max()) > 32
    topo_csr = Topology.from_csr(row_ptr, edge_src, num_src=n, validate=True)
    topo_coo = Topology.from_coo(ref_edges[0], ref_edges[1], num_src=n, num_dst=n, validate=True)
    assert topo_csr.num_edges == topo_coo.num_edges
    torch.testing.assert_close(topo_csr.row_ptr, topo_coo.row_ptr)

    node_feat = torch.randn((n, 6), generator=g, dtype=torch.float32).to(device)
    scores = torch.randn((edge_src.shape[0], 1), generator=g, dtype=torch.float32).to(device)
    if is_periodic:
        assert csr_offsets is not None and ref_offsets is not None
        csr_edge_feat = node_feat[edge_src] + csr_offsets.to(node_feat.dtype).sum(dim=-1, keepdim=True)
        coo_edge_feat = node_feat[ref_edges[0]] + ref_offsets.to(node_feat.dtype).sum(dim=-1, keepdim=True)
    else:
        csr_edge_feat = node_feat[edge_src]
        coo_edge_feat = node_feat[ref_edges[0]]

    sum_csr = segment_sum(csr_edge_feat, row_ptr=row_ptr)
    sum_coo = segment_sum(coo_edge_feat, dst=ref_edges[1], num_dst=n)
    torch.testing.assert_close(sum_csr, sum_coo, rtol=1e-5, atol=1e-5)

    sm_csr = segment_softmax(scores, row_ptr=row_ptr)
    sm_coo = segment_softmax(scores, dst=ref_edges[1], num_dst=n)
    torch.testing.assert_close(sm_csr, sm_coo, rtol=1e-5, atol=1e-5)
    # Softmax weights sum to 1 for every non-empty row.
    row_sums = segment_sum(sm_csr, row_ptr=row_ptr)
    torch.testing.assert_close(row_sums, torch.ones_like(row_sums), rtol=1e-5, atol=1e-5)
