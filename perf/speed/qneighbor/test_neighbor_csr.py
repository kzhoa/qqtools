"""Contract, equivalence, fallback, and stress tests for neighbor_csr*."""

from __future__ import annotations

import importlib
import importlib.util
from collections import Counter

import pytest
import torch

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

_REQUIRES_WARP = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or importlib.util.find_spec("warp") is None,
        reason="CUDA and Warp required",
    ),
]

_REQUIRES_TRITON = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
        reason="CUDA and Triton required",
    ),
]


def _assert_csr_invariants(
    row_ptr: torch.Tensor,
    edge_src: torch.Tensor,
    n: int,
    device: torch.device,
    *,
    cap: int | None = None,
    offsets: torch.Tensor | None = None,
) -> None:
    assert row_ptr.shape == (n + 1,) and row_ptr.dtype == torch.long and row_ptr.device == device
    assert edge_src.ndim == 1 and edge_src.dtype == torch.long and edge_src.device == device
    e = edge_src.shape[0]
    assert int(row_ptr[0]) == 0
    assert int(row_ptr[-1]) == e
    degrees = row_ptr[1:] - row_ptr[:-1]
    assert bool((degrees >= 0).all())
    if cap is not None:
        assert bool((degrees <= cap).all())
    if e > 0:
        assert bool((edge_src >= 0).all()) and bool((edge_src < n).all())
    if offsets is not None:
        assert offsets.shape == (e, 3) and offsets.dtype == torch.long and offsets.device == device


def _csr_to_coo(row_ptr: torch.Tensor, edge_src: torch.Tensor) -> torch.Tensor:
    n = row_ptr.shape[0] - 1
    degrees = row_ptr[1:] - row_ptr[:-1]
    dst = torch.repeat_interleave(torch.arange(n, device=row_ptr.device, dtype=torch.long), degrees)
    return torch.stack((edge_src, dst))


def _coo_to_row_multisets(
    edges: torch.Tensor, n: int, offsets: torch.Tensor | None = None
) -> list[Counter[tuple[int, ...]]]:
    rows: list[Counter[tuple[int, ...]]] = [Counter() for _ in range(n)]
    src = edges[0].cpu().tolist()
    dst = edges[1].cpu().tolist()
    if offsets is None:
        for s, d in zip(src, dst):
            rows[d][(s,)] += 1
    else:
        sh = offsets.cpu().tolist()
        for s, d, o in zip(src, dst, sh):
            rows[d][(s, o[0], o[1], o[2])] += 1
    return rows


def _csr_to_row_multisets(
    row_ptr: torch.Tensor, edge_src: torch.Tensor, offsets: torch.Tensor | None = None
) -> list[Counter[tuple[int, ...]]]:
    ptr = row_ptr.cpu().tolist()
    src = edge_src.cpu().tolist()
    sh = offsets.cpu().tolist() if offsets is not None else None
    rows: list[Counter[tuple[int, ...]]] = []
    for i in range(len(ptr) - 1):
        c: Counter[tuple[int, ...]] = Counter()
        for k in range(ptr[i], ptr[i + 1]):
            if sh is None:
                c[(src[k],)] += 1
            else:
                o = sh[k]
                c[(src[k], o[0], o[1], o[2])] += 1
        rows.append(c)
    return rows


def _assert_matches_list_exact_order(
    row_ptr: torch.Tensor,
    edge_src: torch.Tensor,
    ref_edges: torch.Tensor,
    *,
    offsets: torch.Tensor | None = None,
    ref_offsets: torch.Tensor | None = None,
) -> None:
    actual_coo = _csr_to_coo(row_ptr, edge_src)
    torch.testing.assert_close(actual_coo, ref_edges)
    if offsets is not None:
        assert ref_offsets is not None
        torch.testing.assert_close(offsets, ref_offsets)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("interleaved", [False, True])
def test_neighbor_csr_obc_matches_neighbor_list(namespace, device, dtype, interleaved):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    g = torch.Generator().manual_seed(17)
    pos = (torch.randn((48, 3), generator=g, dtype=dtype) * 2.2).to(device)
    if interleaved:
        batch = (torch.arange(48, dtype=torch.long) % 3).to(device)
    else:
        batch = torch.repeat_interleave(torch.arange(3, dtype=torch.long), 16).to(device)
    k = 12

    ref_edges = backend.neighbor_list_obc(pos, 3.5, batch, k)
    row_ptr, edge_src = backend.neighbor_csr_obc(pos, 3.5, batch, k)
    _assert_csr_invariants(row_ptr, edge_src, len(pos), pos.device, cap=k)
    _assert_matches_list_exact_order(row_ptr, edge_src, ref_edges)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("mode", [True, False, [True, True, False], [[True, False, True], [False, False, False]]])
@pytest.mark.parametrize("interleaved", [False, True])
def test_neighbor_csr_pbc_and_unified_match_neighbor_list(namespace, device, dtype, mode, interleaved):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    g = torch.Generator().manual_seed(23)
    cell = torch.tensor(
        [
            [[5.5, 1.2, 0.3], [0.0, 5.2, 0.8], [0.0, 0.0, 9.0]],
            [[6.0, -0.5, 0.0], [0.5, 6.5, 0.0], [0.0, 0.0, 8.0]],
        ],
        dtype=dtype,
        device=device,
    )
    if interleaved:
        batch = (torch.arange(40, dtype=torch.long) % 2).to(device)
    else:
        batch = torch.repeat_interleave(torch.arange(2, dtype=torch.long), 20).to(device)
    frac = torch.rand((40, 3), generator=g, dtype=dtype).to(device)
    pos = (frac[:, None, :] @ cell[batch]).squeeze(1)
    pbc = mode if isinstance(mode, bool) else torch.tensor(mode, device=device)
    k = 16

    ref_edges, ref_offsets = backend.neighbor_list(pos, 4.2, batch, k, cell=cell, pbc=pbc)
    row_ptr, edge_src, offsets = backend.neighbor_csr(pos, 4.2, batch, k, cell=cell, pbc=pbc)
    _assert_csr_invariants(row_ptr, edge_src, len(pos), pos.device, cap=k, offsets=offsets)
    _assert_matches_list_exact_order(row_ptr, edge_src, ref_edges, offsets=offsets, ref_offsets=ref_offsets)

    pbc_ptr, pbc_src, pbc_off = backend.neighbor_csr_pbc(pos, 4.2, batch, k, cell=cell, pbc=pbc)
    _assert_matches_list_exact_order(pbc_ptr, pbc_src, ref_edges, offsets=pbc_off, ref_offsets=ref_offsets)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
def test_neighbor_csr_boundaries_strict_cutoff_ties_and_isolated(namespace, device):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    # Strict cutoff: distance == 2.0 must be excluded; isolated node 3 has 0 neighbors.
    # Nodes 1 and 2 are equidistant (1.0) from node 0 to verify deterministic tie-breaking.
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
        device=device,
    )
    row_ptr, edge_src = backend.neighbor_csr_obc(pos, 2.0, max_neighbors=1)
    _assert_csr_invariants(row_ptr, edge_src, 5, pos.device, cap=1)
    ref = backend.neighbor_list_obc(pos, 2.0, max_neighbors=1)
    _assert_matches_list_exact_order(row_ptr, edge_src, ref)
    # Target 0 must pick source 1 (smaller source ID among equal distance 1.0), excluding node 4 (d == 2.0).
    assert edge_src[row_ptr[0] : row_ptr[1]].tolist() == [1]
    # Isolated node 3 has empty slice.
    assert int(row_ptr[4] - row_ptr[3]) == 0

    # N > 0, E = 0 case
    far = torch.tensor([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], device=device)
    ptr0, src0, off0 = backend.neighbor_csr(far, 1.0, pbc=False)
    assert ptr0.tolist() == [0, 0, 0] and src0.shape == (0,) and off0.shape == (0, 3)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
def test_neighbor_csr_pbc_repeated_images_and_unwrapped(namespace, device):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    # Tiny 2x2x2 cell with cutoff 2.5 -> multiple periodic images of the same source atom (including self images).
    cell = torch.tensor([[2.0, 0.2, 0.0], [0.0, 2.0, 0.1], [0.0, 0.0, 2.0]], dtype=torch.float64, device=device)
    # Unwrapped coordinates shifted by several cell vectors.
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
        ],
        dtype=torch.float64,
        device=device,
    )
    pos[1] = pos[1] + 5.0 * cell[0] - 3.0 * cell[1] + 4.0 * cell[2]

    ref_edges, ref_offsets = backend.neighbor_list_pbc(pos, 2.5, max_neighbors=32, cell=cell, pbc=True)
    row_ptr, edge_src, offsets = backend.neighbor_csr_pbc(pos, 2.5, max_neighbors=32, cell=cell, pbc=True)
    _assert_csr_invariants(row_ptr, edge_src, 2, pos.device, cap=32, offsets=offsets)
    _assert_matches_list_exact_order(row_ptr, edge_src, ref_edges, offsets=offsets, ref_offsets=ref_offsets)
    # Confirm repeated periodic images of the same source atom exist in row 0.
    row0_src = edge_src[row_ptr[0] : row_ptr[1]].cpu().tolist()
    assert row0_src.count(0) > 1 and row0_src.count(1) > 1
    # Verify exact displacement norm < cutoff for every returned edge.
    dst = torch.repeat_interleave(torch.arange(2, device=device), row_ptr[1:] - row_ptr[:-1])
    disp = pos[dst] - pos[edge_src] + offsets.to(pos.dtype) @ cell
    assert bool((disp.norm(dim=-1) < 2.5).all())


def test_cpu_csr_non_contiguous_batch_ids_and_dense_vs_kdtree():
    from qqtools.plugins.qneighbor import cpu

    # Non-contiguous nonnegative CPU batch IDs (both grouped and interleaved) and N > 64 (cKDTree path).
    g = torch.Generator().manual_seed(31)
    pos_small = torch.randn((24, 3), generator=g, dtype=torch.float64) * 2.0
    for batch in (
        torch.tensor([2] * 12 + [7] * 12, dtype=torch.long),
        torch.tensor([7, 2] * 12, dtype=torch.long),
    ):
        ref = cpu.neighbor_list_obc(pos_small, 3.0, batch, max_neighbors=8)
        row_ptr, edge_src = cpu.neighbor_csr_obc(pos_small, 3.0, batch, max_neighbors=8)
        _assert_csr_invariants(row_ptr, edge_src, len(pos_small), pos_small.device, cap=8)
        _assert_matches_list_exact_order(row_ptr, edge_src, ref)

    # Single large graph > _DENSE_ATOM_LIMIT (64) to exercise cKDTree path.
    pos_large = torch.randn((96, 3), generator=g, dtype=torch.float64) * 4.0
    ref_large = cpu.neighbor_list_obc(pos_large, 3.5, max_neighbors=16)
    ptr_l, src_l = cpu.neighbor_csr_obc(pos_large, 3.5, max_neighbors=16)
    _assert_csr_invariants(ptr_l, src_l, len(pos_large), pos_large.device, cap=16)
    _assert_matches_list_exact_order(ptr_l, src_l, ref_large)


@pytest.mark.parametrize("_mark", [pytest.param(None, marks=_REQUIRES_WARP)])
def test_warp_csr_fallbacks_and_large_grid(_mark):
    from qqtools.plugins.qneighbor.cuda import warp as qn_warp

    g = torch.Generator(device="cuda").manual_seed(41)

    # 1. _torch_csr fallback: float16 + bfloat16 (both sorted and interleaved batch)
    for dtype in (torch.float16, torch.bfloat16):
        pos = torch.randn((32, 3), device="cuda", generator=g, dtype=dtype) * 2.0
        for batch in (
            torch.repeat_interleave(torch.arange(2, device="cuda"), 16),
            torch.arange(32, device="cuda") % 2,
        ):
            ref = qn_warp.neighbor_list_obc(pos, 3.0, batch, max_neighbors=8)
            ptr, src = qn_warp.neighbor_csr_obc(pos, 3.0, batch, max_neighbors=8)
            _assert_csr_invariants(ptr, src, len(pos), pos.device, cap=8)
            _assert_matches_list_exact_order(ptr, src, ref)

    # 2. Large k >= 256 (routed to compiled Warp kernels, including exact FP32/FP64 cutoff exclusion)
    pos_k = torch.randn((300, 3), device="cuda", generator=g, dtype=torch.float32) * 3.0
    ref_k = qn_warp.neighbor_list_obc(pos_k, 4.0, max_neighbors=260)
    ptr_k, src_k = qn_warp.neighbor_csr_obc(pos_k, 4.0, max_neighbors=260)
    _assert_csr_invariants(ptr_k, src_k, len(pos_k), pos_k.device, cap=260)
    _assert_matches_list_exact_order(ptr_k, src_k, ref_k)

    pos_ulp = torch.zeros((257, 3), device="cuda", dtype=torch.float32)
    pos_ulp[2:, 0] = torch.arange(2, 257, device="cuda", dtype=torch.float32) * 10.0
    pos_ulp[1, 0] = 0.7
    ref_ulp = qn_warp.neighbor_list_obc(pos_ulp, 0.7, max_neighbors=256)
    ptr_ulp, src_ulp = qn_warp.neighbor_csr_obc(pos_ulp, 0.7, max_neighbors=256)
    assert ref_ulp.shape == (2, 0) and src_ulp.shape == (0,)
    _assert_csr_invariants(ptr_ulp, src_ulp, len(pos_ulp), pos_ulp.device, cap=256)
    _assert_matches_list_exact_order(ptr_ulp, src_ulp, ref_ulp)

    pos_f64_ulp = torch.tensor([[0.0, 0.0, 0.0], [12.457, 0.0, 0.0]], device="cuda", dtype=torch.float64)
    assert qn_warp.neighbor_list_obc(pos_f64_ulp, 12.457).shape == (2, 0)
    ptr_f64, src_f64 = qn_warp.neighbor_csr_obc(pos_f64_ulp, 12.457)
    assert ptr_f64.tolist() == [0, 0, 0] and src_f64.shape == (0,)

    # 2b. Unused periodic rows in (B, 3) pbc mask must preserve neighbor_list_pbc row ordering.
    pos_ord = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], device="cuda", dtype=torch.float32)
    pbc_unused = torch.tensor([[False, False, False], [True, True, True]], device="cuda")
    ref_ord_e, ref_ord_o = qn_warp.neighbor_list_pbc(pos_ord, 3.0, max_neighbors=2, cell=None, pbc=pbc_unused)
    ptr_ord, src_ord, off_ord = qn_warp.neighbor_csr_pbc(pos_ord, 3.0, max_neighbors=2, cell=None, pbc=pbc_unused)
    _assert_csr_invariants(ptr_ord, src_ord, len(pos_ord), pos_ord.device, cap=2, offsets=off_ord)
    _assert_matches_list_exact_order(ptr_ord, src_ord, ref_ord_e, offsets=off_ord, ref_offsets=ref_ord_o)

    # 3. Large OBC spatial grid path (N > 4096, pairwise_work > 25M), including interleaved batch!
    pos_big = torch.rand((5100, 3), device="cuda", generator=g, dtype=torch.float32) * 35.0
    for batch in (
        torch.zeros(5100, device="cuda", dtype=torch.long),
        torch.cat(
            (torch.zeros(5050, device="cuda", dtype=torch.long), torch.ones(50, device="cuda", dtype=torch.long))
        )[torch.randperm(5100, device="cuda", generator=g)],
    ):
        ref_b = qn_warp.neighbor_list_obc(pos_big, 5.0, batch, max_neighbors=16)
        ptr_b, src_b = qn_warp.neighbor_csr_obc(pos_big, 5.0, batch, max_neighbors=16)
        _assert_csr_invariants(ptr_b, src_b, len(pos_big), pos_big.device, cap=16)
        _assert_matches_list_exact_order(ptr_b, src_b, ref_b)

    # 4. Warp PBC explicit vec3i shift path (image offset >= 513 -> unpacked vec3i kernel)
    cell_long = torch.diag(torch.tensor([1000.0, 1000.0, 1.0], device="cuda"))
    pos_one = torch.zeros((1, 3), device="cuda")
    ref_e, ref_s = qn_warp.neighbor_list_pbc(pos_one, 513.5, max_neighbors=1026, cell=cell_long, pbc=True)
    assert int(ref_s.abs().max()) >= 513
    ptr_v, src_v, off_v = qn_warp.neighbor_csr_pbc(pos_one, 513.5, max_neighbors=1026, cell=cell_long, pbc=True)
    _assert_csr_invariants(ptr_v, src_v, 1, pos_one.device, cap=1026, offsets=off_v)
    _assert_matches_list_exact_order(ptr_v, src_v, ref_e, offsets=off_v, ref_offsets=ref_s)


@pytest.mark.parametrize("_mark", [pytest.param(None, marks=_REQUIRES_WARP)])
def test_warp_obc_large_k_avoids_torch_fallback(_mark, monkeypatch):
    """FP32 OBC with large max_neighbors >= 256 must use compiled Warp kernels, not _torch_* loops."""
    from qqtools.plugins.qneighbor import cpu
    from qqtools.plugins.qneighbor.cuda.warp import obc as warp_obc

    def _forbid(*args, **kwargs):
        raise AssertionError("Unexpected fallback to Python-looped _torch_* path for FP32 large-k OBC")

    monkeypatch.setattr(warp_obc, "_torch_edges", _forbid)
    monkeypatch.setattr(warp_obc, "_torch_csr", _forbid)

    g = torch.Generator(device="cuda").manual_seed(61)

    # 1. Batched small graphs (128 x 20 atoms) with max_neighbors=512 -> clamps k to 19 -> open_csr / open_edges.
    pos_batch = torch.randn((2560, 3), device="cuda", generator=g, dtype=torch.float32) * 2.5
    for batch in (
        torch.repeat_interleave(torch.arange(128, device="cuda", dtype=torch.long), 20),
        torch.arange(2560, device="cuda", dtype=torch.long) % 128,
    ):
        ref_edges = warp_obc.neighbor_list_obc(pos_batch, 3.5, batch, max_neighbors=512)
        ptr, src = warp_obc.neighbor_csr_obc(pos_batch, 3.5, batch, max_neighbors=512)
        _assert_csr_invariants(ptr, src, len(pos_batch), pos_batch.device, cap=512)
        _assert_matches_list_exact_order(ptr, src, ref_edges)
        cpu_ptr, cpu_src = cpu.neighbor_csr_obc(pos_batch.cpu().double(), 3.5, batch.cpu(), max_neighbors=512)
        assert _csr_to_row_multisets(ptr, src) == _csr_to_row_multisets(cpu_ptr, cpu_src)

    # Matrix layout must preserve caller's full requested column width (512).
    nbr_idx, counts = warp_obc.neighbor_matrix_obc(pos_batch, 3.5, batch, max_neighbors=512)
    assert nbr_idx.shape == (2560, 512) and counts.shape == (2560,)
    assert int(counts.sum()) == int(src.shape[0])

    # 2. All-singleton batch with max_neighbors=512 -> clamps k to 0 -> immediate empty output.
    pos_single = torch.randn((16, 3), device="cuda", generator=g, dtype=torch.float32)
    batch_single = torch.arange(16, device="cuda", dtype=torch.long)
    assert warp_obc.neighbor_list_obc(pos_single, 5.0, batch_single, max_neighbors=512).shape == (2, 0)
    s_ptr, s_src = warp_obc.neighbor_csr_obc(pos_single, 5.0, batch_single, max_neighbors=512)
    assert s_ptr.tolist() == [0] * 17 and s_src.shape == (0,)

    # 3. Single graph N=300 with true k=260 >= 256 -> routes to compiled Warp grid_* kernels.
    pos_dense = torch.randn((300, 3), device="cuda", generator=g, dtype=torch.float32) * 3.0
    ref_dense = warp_obc.neighbor_list_obc(pos_dense, 4.0, max_neighbors=260)
    ptr_d, src_d = warp_obc.neighbor_csr_obc(pos_dense, 4.0, max_neighbors=260)
    _assert_csr_invariants(ptr_d, src_d, 300, pos_dense.device, cap=260)
    _assert_matches_list_exact_order(ptr_d, src_d, ref_dense)
    mat_d, cnt_d = warp_obc.neighbor_matrix_obc(pos_dense, 4.0, max_neighbors=260)
    assert mat_d.shape == (300, 260) and int(cnt_d.sum()) == int(src_d.shape[0])

    # 4. Large finite cutoffs (FP32 cutoff^2 == inf and FP64 cutoff^2 > 1e60) must terminate cleanly on grid_*.
    pos_huge = torch.randn((300, 3), device="cuda", generator=g, dtype=torch.float32)
    batch_huge = torch.cat(
        (torch.zeros(280, device="cuda", dtype=torch.long), torch.ones(20, device="cuda", dtype=torch.long))
    )
    ref_h = warp_obc.neighbor_list_obc(pos_huge, 1e20, batch_huge, max_neighbors=260)
    ptr_h, src_h = warp_obc.neighbor_csr_obc(pos_huge, 1e20, batch_huge, max_neighbors=260)
    assert int(ptr_h[280]) == 280 * 260 and int(ptr_h[-1]) == 280 * 260 + 20 * 19
    _assert_matches_list_exact_order(ptr_h, src_h, ref_h)

    pos_huge64 = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device="cuda", dtype=torch.float64)
    ref_h64 = warp_obc.neighbor_list_obc(pos_huge64, 1e40, max_neighbors=4)
    ptr_h64, src_h64 = warp_obc.neighbor_csr_obc(pos_huge64, 1e40, max_neighbors=4)
    assert ref_h64.shape == (2, 2) and ptr_h64.tolist() == [0, 1, 2]
    _assert_matches_list_exact_order(ptr_h64, src_h64, ref_h64)

    # 5. Tiny positive cutoffs must not overflow int64 grid dimensions (separated and coincident points).
    for pos_tiny in (
        torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device="cuda", dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], device="cuda", dtype=torch.float64),
    ):
        expected_e = 0 if float(pos_tiny[1, 0]) > 0 else 2
        ref_t = warp_obc.neighbor_list_obc(pos_tiny, 1e-30, max_neighbors=4)
        ptr_t, src_t = warp_obc.neighbor_csr_obc(pos_tiny, 1e-30, max_neighbors=4)
        _, cnt_t = warp_obc.neighbor_matrix_obc(pos_tiny, 1e-30, max_neighbors=4)
        assert ref_t.shape == (2, expected_e) and src_t.shape == (expected_e,) and int(cnt_t.sum()) == expected_e

    # 5b. Anisotropic collinear points with huge cutoff must not overflow per-axis search bounds in grid_*.
    pos_aniso = torch.tensor(
        [[0.0, 0.0, 0.0], [1.9e6, 0.0, 0.0], [2.1e6, 0.0, 0.0], [1.0e7, 0.0, 0.0]],
        device="cuda",
        dtype=torch.float64,
    )
    ref_aniso = warp_obc.neighbor_list_obc(pos_aniso, 1.0e6, max_neighbors=4)
    ptr_aniso, src_aniso = warp_obc.neighbor_csr_obc(pos_aniso, 1.0e6, max_neighbors=4)
    _, cnt_aniso = warp_obc.neighbor_matrix_obc(pos_aniso, 1.0e6, max_neighbors=4)
    assert ref_aniso.tolist() == [[2, 1], [1, 2]]
    assert ptr_aniso.tolist() == [0, 0, 1, 2, 2] and src_aniso.tolist() == [2, 1]
    assert cnt_aniso.tolist() == [0, 1, 1, 0]

    # 6. FP32 and FP64 singleton batches with n * k > INT32_MAX must clamp before grid_csr / grid_neighbors.
    from qqtools.plugins.qneighbor.cuda.warp import _pbc_grid

    seen_grid_k: list[int] = []
    real_grid_csr = _pbc_grid.grid_csr

    def _spy_grid_csr(*args, **kwargs):
        seen_grid_k.append(args[5])
        return real_grid_csr(*args, **kwargs)

    monkeypatch.setattr(_pbc_grid, "grid_csr", _spy_grid_csr)
    pos_batch64 = pos_batch.double()
    batch_g = torch.repeat_interleave(torch.arange(128, device="cuda", dtype=torch.long), 20)
    ptr64, src64 = warp_obc.neighbor_csr_obc(pos_batch64, 3.5, batch_g, max_neighbors=10000)
    assert seen_grid_k == [19] and ptr64.shape == (2561,)
    ref64 = warp_obc.neighbor_list_obc(pos_batch64, 3.5, batch_g, max_neighbors=10000)
    _assert_matches_list_exact_order(ptr64, src64, ref64)

    monkeypatch.setattr(_pbc_grid, "grid_csr", _forbid)
    monkeypatch.setattr(_pbc_grid, "grid_neighbors", _forbid)
    n_sing = 65536
    batch_sing_big = torch.arange(n_sing, device="cuda", dtype=torch.long)
    for dt in (torch.float32, torch.float64):
        pos_sing_big = torch.zeros((n_sing, 3), device="cuda", dtype=dt)
        big_ptr, big_src = warp_obc.neighbor_csr_obc(pos_sing_big, 5.0, batch_sing_big, max_neighbors=40000)
        assert big_ptr.shape == (n_sing + 1,) and int(big_ptr[-1]) == 0 and big_src.shape == (0,)
        assert warp_obc.neighbor_list_obc(pos_sing_big, 5.0, batch_sing_big, max_neighbors=40000).shape == (2, 0)


@pytest.mark.parametrize("_mark", [pytest.param(None, marks=_REQUIRES_TRITON)])
def test_triton_csr_all_search_paths(_mark):
    from qqtools.plugins.qneighbor.cuda import triton as qn_triton

    g = torch.Generator(device="cuda").manual_seed(53)

    # 1. Triton OBC spatial grid path (B > 4096), including k=128 (M=2, B=256)
    pos_big = torch.rand((5000, 3), device="cuda", generator=g, dtype=torch.float32) * 35.0
    for cap_big in (16, 128):
        ref_g = qn_triton.neighbor_list_obc(pos_big, 5.0, max_neighbors=cap_big)
        ptr_g, src_g = qn_triton.neighbor_csr_obc(pos_big, 5.0, max_neighbors=cap_big)
        _assert_csr_invariants(ptr_g, src_g, len(pos_big), pos_big.device, cap=cap_big)
        _assert_matches_list_exact_order(ptr_g, src_g, ref_g)

    # 2. Triton PBC bounded spatial-bin path (graph_max > 2048)
    cell_big = torch.eye(3, device="cuda", dtype=torch.float32) * 30.0
    pos_pbc_big = torch.rand((2500, 3), device="cuda", generator=g, dtype=torch.float32) * 30.0
    ref_pe, ref_po = qn_triton.neighbor_list_pbc(pos_pbc_big, 4.5, max_neighbors=16, cell=cell_big, pbc=True)
    ptr_p, src_p, off_p = qn_triton.neighbor_csr_pbc(pos_pbc_big, 4.5, max_neighbors=16, cell=cell_big, pbc=True)
    _assert_csr_invariants(ptr_p, src_p, len(pos_pbc_big), pos_pbc_big.device, cap=16, offsets=off_p)
    _assert_matches_list_exact_order(ptr_p, src_p, ref_pe, offsets=off_p, ref_offsets=ref_po)

    # 3. Triton PBC search_whole path (cap > 256)
    cell_w = torch.eye(3, device="cuda", dtype=torch.float32) * 12.0
    pos_w = torch.rand((128, 3), device="cuda", generator=g, dtype=torch.float32) * 12.0
    ref_we, ref_wo = qn_triton.neighbor_list_pbc(pos_w, 5.0, max_neighbors=280, cell=cell_w, pbc=True)
    ptr_w, src_w, off_w = qn_triton.neighbor_csr_pbc(pos_w, 5.0, max_neighbors=280, cell=cell_w, pbc=True)
    _assert_csr_invariants(ptr_w, src_w, len(pos_w), pos_w.device, cap=280, offsets=off_w)
    _assert_matches_list_exact_order(ptr_w, src_w, ref_we, offsets=off_w, ref_offsets=ref_wo)

    # 4. Triton PBC _search_radius_chunked_csr fallback tested directly on a modest box.
    from qqtools.plugins.qneighbor.cuda.triton._periodic_geometry import prepare_geometry, prepare_image_bounds
    from qqtools.plugins.qneighbor.cuda.triton._periodic_whole import _search_radius_chunked, _search_radius_chunked_csr

    cell_c = torch.eye(3, device="cuda", dtype=torch.float32).unsqueeze(0) * 6.0
    pos_c = torch.rand((24, 3), device="cuda", generator=g, dtype=torch.float32) * 6.0
    batch_c = torch.zeros(24, device="cuda", dtype=torch.long)
    geom = prepare_geometry(pos_c, cell_c, batch_c, 4.0)
    low, shape, *_ = prepare_image_bounds(geom, None, allow_chunked=True)
    ref_ce, ref_co = _search_radius_chunked(pos_c, cell_c, batch_c, 4.0, 12, geom, low, shape)
    ptr_c, src_c, off_c = _search_radius_chunked_csr(pos_c, cell_c, batch_c, 4.0, 12, geom, low, shape)
    _assert_csr_invariants(ptr_c, src_c, len(pos_c), pos_c.device, cap=12, offsets=off_c)
    _assert_matches_list_exact_order(ptr_c, src_c, ref_ce, offsets=off_c, ref_offsets=ref_co)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or importlib.util.find_spec("warp") is None
    or importlib.util.find_spec("triton") is None,
    reason="CUDA, Warp, and Triton required",
)
def test_cross_backend_csr_multiset_equivalence():
    """CPU, Warp, and Triton CSR must agree on per-row multisets (with multiplicities)."""
    from qqtools.plugins.qneighbor import cpu
    from qqtools.plugins.qneighbor.cuda import triton as qn_triton
    from qqtools.plugins.qneighbor.cuda import warp as qn_warp

    g = torch.Generator().manual_seed(77)
    cell_cpu = torch.tensor(
        [
            [[6.5, 1.0, 0.0], [0.0, 6.2, 0.5], [0.0, 0.0, 7.0]],
            [[5.8, -0.4, 0.2], [0.0, 6.0, 0.0], [0.0, 0.0, 6.4]],
        ],
        dtype=torch.float64,
    )
    batch_cpu = torch.repeat_interleave(torch.arange(2, dtype=torch.long), 32)
    pos_cpu = (torch.rand((64, 3), generator=g, dtype=torch.float64)[:, None, :] @ cell_cpu[batch_cpu]).squeeze(1)

    # OBC cross-backend check
    cpu_ptr, cpu_src = cpu.neighbor_csr_obc(pos_cpu, 4.0, batch_cpu, max_neighbors=16)
    cpu_rows = _csr_to_row_multisets(cpu_ptr, cpu_src)
    for mod in (qn_warp, qn_triton):
        ptr, src = mod.neighbor_csr_obc(pos_cpu.cuda(), 4.0, batch_cpu.cuda(), max_neighbors=16)
        assert _csr_to_row_multisets(ptr, src) == cpu_rows

    # PBC cross-backend check
    cpu_ptr, cpu_src, cpu_off = cpu.neighbor_csr_pbc(pos_cpu, 4.5, batch_cpu, max_neighbors=16, cell=cell_cpu, pbc=True)
    cpu_pbc_rows = _csr_to_row_multisets(cpu_ptr, cpu_src, cpu_off)
    for mod in (qn_warp, qn_triton):
        ptr, src, off = mod.neighbor_csr_pbc(
            pos_cpu.cuda(), 4.5, batch_cpu.cuda(), max_neighbors=16, cell=cell_cpu.cuda(), pbc=True
        )
        assert _csr_to_row_multisets(ptr, src, off) == cpu_pbc_rows
