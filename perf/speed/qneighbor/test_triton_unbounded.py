"""Independent oracle and contract tests for Triton uncapped radius search."""

from __future__ import annotations

import importlib.util

import pytest
import torch
from test_unbounded_radius import (
    _csr_to_coo,
    _oracle_obc,
    _oracle_pbc,
    _row_multisets_from_coo,
    _row_multisets_from_csr,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        importlib.util.find_spec("triton") is None or not torch.cuda.is_available(),
        reason="Triton and CUDA required",
    ),
]


def _assert_coo_csr_equal(
    edges: torch.Tensor, row_ptr: torch.Tensor, edge_src: torch.Tensor, off_coo=None, off_csr=None
):
    torch.testing.assert_close(_csr_to_coo(row_ptr, edge_src), edges)
    if off_coo is not None:
        torch.testing.assert_close(off_csr, off_coo)


def test_matrix_rejects_none():
    from qqtools.plugins.qneighbor.cuda.triton import neighbor_matrix, neighbor_matrix_obc, neighbor_matrix_pbc

    pos = torch.zeros((2, 3), device="cuda")
    cell = torch.eye(3, device="cuda")
    msg = "neighbor_matrix requires a positive integer max_neighbors"
    with pytest.raises(TypeError, match=msg):
        neighbor_matrix_obc(pos, 1.0, max_neighbors=None)
    with pytest.raises(TypeError, match=msg):
        neighbor_matrix_pbc(pos, 1.0, cell=cell, pbc=True, max_neighbors=None)
    with pytest.raises(TypeError, match=msg):
        neighbor_matrix(pos, 1.0, max_neighbors=None, pbc=False)
    with pytest.raises(TypeError, match=msg):
        neighbor_matrix(pos, 1.0, max_neighbors=None, cell=cell, pbc=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_obc_dense_exceeds_32_and_determinism(dtype):
    from qqtools.plugins.qneighbor.cuda.triton import neighbor_csr, neighbor_csr_obc, neighbor_list, neighbor_list_obc

    gen = torch.Generator(device="cuda").manual_seed(7)
    pos = torch.rand((80, 3), generator=gen, device="cuda", dtype=dtype) * 0.8
    cutoff = 1.5
    edges = neighbor_list_obc(pos, cutoff, max_neighbors=None)
    row_ptr, edge_src = neighbor_csr_obc(pos, cutoff, max_neighbors=None)
    assert int((row_ptr[1:] - row_ptr[:-1]).max()) > 32
    _assert_coo_csr_equal(edges, row_ptr, edge_src)
    expected = _oracle_obc(pos, None, cutoff)
    assert _row_multisets_from_coo(edges, len(pos)) == expected
    assert _row_multisets_from_csr(row_ptr, edge_src) == expected

    # Determinism
    edges2 = neighbor_list_obc(pos, cutoff, max_neighbors=None)
    ptr2, src2 = neighbor_csr_obc(pos, cutoff, max_neighbors=None)
    torch.testing.assert_close(edges2, edges)
    torch.testing.assert_close(ptr2, row_ptr)
    torch.testing.assert_close(src2, edge_src)

    # Dispatched entry points
    d_edges, d_off = neighbor_list(pos, cutoff, max_neighbors=None, pbc=False)
    d_ptr, d_src, d_csr_off = neighbor_csr(pos, cutoff, max_neighbors=None, pbc=False)
    torch.testing.assert_close(d_edges, edges)
    torch.testing.assert_close(d_ptr, row_ptr)
    torch.testing.assert_close(d_src, edge_src)
    assert d_off.shape == (edges.shape[1], 3) and bool((d_off == 0).all())
    assert d_csr_off.shape == (edge_src.shape[0], 3) and bool((d_csr_off == 0).all())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_obc_collapsed_and_huge_cutoff_single_and_mixed_batch(dtype):
    from qqtools.plugins.qneighbor.cuda.triton import neighbor_csr_obc, neighbor_list_obc

    # Single graph: coincident atoms with huge finite cutoff
    pos_single = torch.zeros((40, 3), device="cuda", dtype=dtype)
    cutoff = 1e6
    edges = neighbor_list_obc(pos_single, cutoff, max_neighbors=None)
    row_ptr, edge_src = neighbor_csr_obc(pos_single, cutoff, max_neighbors=None)
    _assert_coo_csr_equal(edges, row_ptr, edge_src)
    assert edges.shape[1] == 40 * 39
    assert _row_multisets_from_coo(edges, 40) == _oracle_obc(pos_single, None, cutoff)

    # Mixed batch: graph 0 collapsed on all axes, graph 1 anisotropic/spread, interleaved
    g0 = torch.zeros((20, 3), device="cuda", dtype=dtype)
    g1 = torch.stack(
        (
            torch.linspace(0.0, 50.0, 20, device="cuda", dtype=dtype),
            torch.zeros(20, device="cuda", dtype=dtype),
            torch.zeros(20, device="cuda", dtype=dtype),
        ),
        dim=1,
    )
    pos = torch.cat((g0, g1), dim=0)
    batch = torch.cat(
        (torch.zeros(20, device="cuda", dtype=torch.long), torch.ones(20, device="cuda", dtype=torch.long))
    )
    perm = torch.arange(40, device="cuda").reshape(2, 20).T.reshape(-1)
    pos, batch = pos[perm], batch[perm]
    edges_m = neighbor_list_obc(pos, cutoff, batch, max_neighbors=None)
    ptr_m, src_m = neighbor_csr_obc(pos, cutoff, batch, max_neighbors=None)
    _assert_coo_csr_equal(edges_m, ptr_m, src_m)
    assert _row_multisets_from_coo(edges_m, 40) == _oracle_obc(pos, batch, cutoff)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_obc_interleaved_exact_boundary_and_empty(dtype):
    from qqtools.plugins.qneighbor.cuda.triton import neighbor_csr_obc, neighbor_list_obc

    pos = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 0, 0], [2, 0, 0], [0, 1, 0], [0, -1, 0]], device="cuda", dtype=dtype)
    batch = torch.tensor([0, 0, 2, 0, 2, 2], device="cuda", dtype=torch.long)
    edges = neighbor_list_obc(pos, 1.0, batch, max_neighbors=None)
    ptr, src = neighbor_csr_obc(pos, 1.0, batch, max_neighbors=None)
    _assert_coo_csr_equal(edges, ptr, src)
    assert edges.shape[1] == 0  # strict d < cutoff excludes d == 1.0

    # Empty, singleton, isolated
    empty_pos = torch.empty((0, 3), device="cuda", dtype=dtype)
    e_empty = neighbor_list_obc(empty_pos, 1.0, max_neighbors=None)
    p_empty, s_empty = neighbor_csr_obc(empty_pos, 1.0, max_neighbors=None)
    assert e_empty.shape == (2, 0) and p_empty.shape == (1,) and int(p_empty[0]) == 0 and s_empty.shape == (0,)

    one_pos = torch.zeros((1, 3), device="cuda", dtype=dtype)
    assert neighbor_list_obc(one_pos, 1.0, max_neighbors=None).shape == (2, 0)
    with pytest.raises(ValueError, match="nonnegative"):
        neighbor_list_obc(one_pos, 1.0, torch.tensor([-1], device="cuda", dtype=torch.long), max_neighbors=None)
    with pytest.raises(ValueError, match="nonnegative"):
        neighbor_csr_obc(one_pos, 1.0, torch.tensor([-1], device="cuda", dtype=torch.long), max_neighbors=None)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("axes", [(True, True, True), (True, False, True)])
def test_pbc_skewed_partial_and_self_images(dtype, axes):
    from qqtools.plugins.qneighbor.cuda.triton import neighbor_csr_pbc, neighbor_list_pbc

    pos = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 0.0]], device="cuda", dtype=dtype)
    cell = torch.tensor([[3.0, 0.8, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]], device="cuda", dtype=dtype)
    pbc = torch.tensor(axes, device="cuda", dtype=torch.bool)
    cutoff = 4.5
    edges, off = neighbor_list_pbc(pos, cutoff, max_neighbors=None, cell=cell, pbc=pbc)
    ptr, src, csr_off = neighbor_csr_pbc(pos, cutoff, max_neighbors=None, cell=cell, pbc=pbc)
    _assert_coo_csr_equal(edges, ptr, src, off, csr_off)
    expected = _oracle_pbc(pos, None, cell, pbc, cutoff)
    assert _row_multisets_from_coo(edges, len(pos), off) == expected
    assert _row_multisets_from_csr(ptr, src, csr_off) == expected
    # Confirm nonzero-offset self-images are present
    assert bool(((edges[0] == edges[1]) & off.ne(0).any(dim=1)).any())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pbc_dense_and_large_rigid_translation(dtype):
    from qqtools.plugins.qneighbor.cuda.triton import neighbor_csr, neighbor_csr_pbc, neighbor_list, neighbor_list_pbc

    # Dense >32 neighbors under PBC
    gen = torch.Generator(device="cuda").manual_seed(11)
    pos = torch.rand((45, 3), generator=gen, device="cuda", dtype=dtype) * 2.0
    cell = torch.eye(3, device="cuda", dtype=dtype) * 2.5
    cutoff = 2.0
    edges, off = neighbor_list_pbc(pos, cutoff, max_neighbors=None, cell=cell, pbc=True)
    ptr, src, csr_off = neighbor_csr_pbc(pos, cutoff, max_neighbors=None, cell=cell, pbc=True)
    assert int((ptr[1:] - ptr[:-1]).max()) > 32
    _assert_coo_csr_equal(edges, ptr, src, off, csr_off)
    expected = _oracle_pbc(pos, None, cell, True, cutoff)
    assert _row_multisets_from_coo(edges, len(pos), off) == expected

    # Dispatched entry points
    d_edges, d_off = neighbor_list(pos, cutoff, max_neighbors=None, cell=cell, pbc=True)
    d_ptr, d_src, d_csr_off = neighbor_csr(pos, cutoff, max_neighbors=None, cell=cell, pbc=True)
    torch.testing.assert_close(d_edges, edges)
    torch.testing.assert_close(d_off, off)
    torch.testing.assert_close(d_ptr, ptr)
    torch.testing.assert_close(d_src, src)
    torch.testing.assert_close(d_csr_off, csr_off)

    # Large rigid periodic translations (16777220 / 16777222)
    if dtype == torch.float64:
        base = torch.tensor(
            [[16777220.0, 0.0, 0.0], [16777222.0, 0.0, 0.0], [16777220.5, 1.0, 0.0]],
            device="cuda",
            dtype=dtype,
        )
        c_big = torch.eye(3, device="cuda", dtype=dtype) * 10.0
        eb, ob = neighbor_list_pbc(base, 2.5, max_neighbors=None, cell=c_big, pbc=True)
        pb, sb, cob = neighbor_csr_pbc(base, 2.5, max_neighbors=None, cell=c_big, pbc=True)
        _assert_coo_csr_equal(eb, pb, sb, ob, cob)
        assert _row_multisets_from_coo(eb, 3, ob) == _oracle_pbc(base, None, c_big, True, 2.5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pbc_spatial_bins_branch(dtype):
    from qqtools.plugins.qneighbor.cuda.triton import neighbor_csr_pbc, neighbor_list_pbc
    from qqtools.plugins.qneighbor.cuda.triton._periodic_geometry import prepare_geometry
    from qqtools.plugins.qneighbor.cuda.triton._periodic_uncapped import _prepare_pbc_uncapped

    # N=150, cell=6*I, cutoff=4.5 guarantees graph_max > 2048 and dims > 1 -> has_spatial_bins=True.
    gen = torch.Generator(device="cuda").manual_seed(23)
    pos = torch.rand((150, 3), generator=gen, device="cuda", dtype=dtype) * 6.0
    cell = torch.eye(3, device="cuda", dtype=dtype) * 6.0
    cutoff = 4.5
    batch = torch.zeros(len(pos), device="cuda", dtype=torch.long)
    geom = prepare_geometry(pos, cell.unsqueeze(0), batch, cutoff, masks=None)
    state = _prepare_pbc_uncapped(pos, cell.unsqueeze(0), None, batch, cutoff, geom)
    assert state.has_spatial_bins is True

    edges, off = neighbor_list_pbc(pos, cutoff, max_neighbors=None, cell=cell, pbc=True)
    ptr, src, csr_off = neighbor_csr_pbc(pos, cutoff, max_neighbors=None, cell=cell, pbc=True)
    _assert_coo_csr_equal(edges, ptr, src, off, csr_off)
    assert _row_multisets_from_coo(edges, len(pos), off) == _oracle_pbc(pos, None, cell, True, cutoff)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pbc_singleton_self_images_and_open_masks(dtype):
    from qqtools.plugins.qneighbor.cuda.triton import neighbor_csr_pbc, neighbor_list_pbc

    # N=1 with nonzero-offset self-images.
    pos_one = torch.zeros((1, 3), device="cuda", dtype=dtype)
    cell_one = torch.eye(3, device="cuda", dtype=dtype)
    edges, off = neighbor_list_pbc(pos_one, 1.5, max_neighbors=None, cell=cell_one, pbc=True)
    ptr, src, csr_off = neighbor_csr_pbc(pos_one, 1.5, max_neighbors=None, cell=cell_one, pbc=True)
    _assert_coo_csr_equal(edges, ptr, src, off, csr_off)
    assert edges.shape[1] > 0 and bool(off.ne(0).any(dim=1).all())
    assert _row_multisets_from_coo(edges, 1, off) == _oracle_pbc(pos_one, None, cell_one, True, 1.5)

    # neighbor_list_pbc / neighbor_csr_pbc with pbc=False and all-False tensor mask.
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]], device="cuda", dtype=dtype)
    for mask in (False, torch.tensor([False, False, False], device="cuda", dtype=torch.bool)):
        e, o = neighbor_list_pbc(pos, 1.2, max_neighbors=None, cell=None, pbc=mask)
        p, s, co = neighbor_csr_pbc(pos, 1.2, max_neighbors=None, cell=None, pbc=mask)
        _assert_coo_csr_equal(e, p, s, o, co)
        assert bool((o == 0).all()) and bool((co == 0).all())
        assert _row_multisets_from_coo(e, len(pos)) == _oracle_obc(pos, None, 1.2)


def test_pbc_ghost_box_limit_raises_value_error():
    from qqtools.plugins.qneighbor.cuda.triton import neighbor_list_pbc

    pos = torch.zeros((2, 3), device="cuda", dtype=torch.float32)
    cell = torch.eye(3, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="budget"):
        neighbor_list_pbc(pos, 100.0, max_neighbors=None, cell=cell, pbc=True)


def test_obc_and_pbc_fill_overfill_and_underfill_detection():
    from qqtools.plugins.qneighbor.cuda.triton._obc_grid import _fill_obc_uncapped, _prepare_obc_uncapped
    from qqtools.plugins.qneighbor.cuda.triton._periodic_geometry import prepare_geometry
    from qqtools.plugins.qneighbor.cuda.triton._periodic_uncapped import _fill_pbc_uncapped, _prepare_pbc_uncapped

    pos = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]], device="cuda", dtype=torch.float32)
    batch = torch.zeros(3, device="cuda", dtype=torch.long)

    # OBC: exact row_ptr is [0, 2, 4, 6] for cutoff=1.5
    state_obc = _prepare_obc_uncapped(pos, 1.5, batch)
    under_ptr = torch.tensor([0, 3, 5, 7], device="cuda", dtype=torch.long)
    over_ptr = torch.tensor([0, 1, 3, 5], device="cuda", dtype=torch.long)
    with pytest.raises(RuntimeError, match="code=1"):
        _fill_obc_uncapped(state_obc, over_ptr, 5, write_coo=True)
    with pytest.raises(RuntimeError, match="code=2"):
        _fill_obc_uncapped(state_obc, under_ptr, 7, write_coo=False)

    # PBC: exact row_ptr is [0, 2, 4, 6] for cell=10*I, cutoff=1.5
    cell = torch.eye(3, device="cuda", dtype=torch.float32).unsqueeze(0) * 10.0
    geom = prepare_geometry(pos, cell, batch, 1.5, masks=None)
    state_pbc = _prepare_pbc_uncapped(pos, cell, None, batch, 1.5, geom)
    with pytest.raises(RuntimeError, match="code=1"):
        _fill_pbc_uncapped(state_pbc, over_ptr, 5, write_coo=True)
    with pytest.raises(RuntimeError, match="code=2"):
        _fill_pbc_uncapped(state_pbc, under_ptr, 7, write_coo=False)


def test_obc_grid_int64_coordinate_indexing_and_host_bounds():
    """OBC grid kernels must widen coordinate/pack/scan indexing to int64 and enforce int32 host bounds."""
    from qqtools.plugins.qneighbor.cuda.triton import neighbor_csr_obc
    from qqtools.plugins.qneighbor.cuda.triton._obc_grid import (
        _assign_obc,
        _check_obc_grid_index_bounds,
        _gather_obc,
        _pack_obc_edges,
        _query_obc_2d,
        _query_obc_uncapped,
        open_grid_graph,
    )

    int32_max = torch.iinfo(torch.int32).max
    _check_obc_grid_index_bounds(int32_max, 1)
    _check_obc_grid_index_bounds(1, int32_max)
    with pytest.raises(ValueError, match="int32 atom or graph index range"):
        _check_obc_grid_index_bounds(int32_max + 1, 1)
    with pytest.raises(ValueError, match="int32 atom or graph index range"):
        _check_obc_grid_index_bounds(1, int32_max + 1)

    pos = torch.randn((64, 3), device="cuda", dtype=torch.float32)
    batch = torch.zeros(64, device="cuda", dtype=torch.long)
    neighbor_csr_obc(pos, 1.5, max_neighbors=None)
    open_grid_graph(pos, 1.5, batch, 32)
    for fn in (_assign_obc, _gather_obc, _query_obc_uncapped, _query_obc_2d):
        kernels = [k for cache_entry in fn.device_caches.values() for k in cache_entry[0].values()]
        assert kernels, f"Expected compiled kernels for {fn.__name__}"
        for compiled in kernels:
            ptx = compiled.asm.get("ptx", "")
            assert ptx, f"Expected non-empty PTX for {fn.__name__}"
            bad = [line.strip() for line in ptx.splitlines() if "mul.lo.s32" in line and ", 3;" in line]
            assert not bad, f"{fn.__name__} emitted 32-bit multiply by 3 before widening: {bad}"

    # P1-2: _pack_obc_edges must widen target before shifting/multiplying by K (no shl.b32 -> mul.wide.s32).
    pack_kernels = [k for cache_entry in _pack_obc_edges.device_caches.values() for k in cache_entry[0].values()]
    assert pack_kernels, "Expected compiled _pack_obc_edges kernel"
    for compiled in pack_kernels:
        ptx = compiled.asm.get("ptx", "")
        assert "shl.b32" not in ptx, f"_pack_obc_edges emitted 32-bit shift before widening:\n{ptx}"

    # P2-3: _query_obc_2d scan loop induction must use i64 (no overflowing i32 add by B-K=32).
    q2d_kernels = [k for cache_entry in _query_obc_2d.device_caches.values() for k in cache_entry[0].values()]
    for compiled in q2d_kernels:
        llir = compiled.asm.get("llir", "")
        assert llir, "Expected non-empty LLVM IR for _query_obc_2d"
        bad_step = [line.strip() for line in llir.splitlines() if "add i32 " in line and ", 32" in line]
        assert not bad_step, f"_query_obc_2d emitted int32 scan induction step: {bad_step}"
