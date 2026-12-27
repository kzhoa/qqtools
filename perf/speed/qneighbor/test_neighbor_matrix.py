"""Contract, equivalence, and zero-sync CUDA Graph tests for neighbor_matrix*."""

import importlib
import importlib.util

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

requires_warp_cuda = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or importlib.util.find_spec("warp") is None,
        reason="CUDA and Warp required",
    ),
]


def _matrix_to_coo_obc(nbr_idx: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    k = nbr_idx.shape[1]
    mask = torch.arange(k, device=nbr_idx.device)[None] < counts[:, None]
    dst, slot = mask.nonzero(as_tuple=True)
    return torch.stack((nbr_idx[dst, slot].long(), dst))


def _matrix_to_pbc_set(nbr_idx: torch.Tensor, nbr_shifts: torch.Tensor, counts: torch.Tensor) -> set[tuple[int, ...]]:
    k = nbr_idx.shape[1]
    mask = torch.arange(k, device=nbr_idx.device)[None] < counts[:, None]
    dst, slot = mask.nonzero(as_tuple=True)
    src = nbr_idx[dst, slot].long()
    sh = nbr_shifts[dst, slot].long()
    rows = torch.cat((src[:, None], dst[:, None], sh), dim=1).cpu().tolist()
    return set(map(tuple, rows))


@pytest.mark.parametrize("namespace,device", _BACKENDS)
@pytest.mark.parametrize("dtype,fill_value", [(torch.float32, -1), (torch.float64, 999)])
def test_neighbor_matrix_obc_matches_neighbor_list(namespace, device, dtype, fill_value):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    g = torch.Generator().manual_seed(7)
    pos = (torch.randn((32, 3), generator=g, dtype=dtype) * 2.5).to(device)
    batch = torch.repeat_interleave(torch.arange(2, dtype=torch.long), 16).to(device)
    k = 12
    expected = backend.neighbor_list_obc(pos, 3.5, batch, k)
    nbr_idx, counts = backend.neighbor_matrix_obc(pos, 3.5, batch, k, fill_value=fill_value)
    assert nbr_idx.shape == (32, k) and nbr_idx.dtype == torch.int32 and nbr_idx.device == pos.device
    assert counts.shape == (32,) and counts.dtype == torch.int32 and counts.device == pos.device
    invalid = torch.arange(k, device=device)[None] >= counts[:, None]
    assert bool((nbr_idx[invalid] == fill_value).all())
    # Exact order match (target, distance^2, source)
    torch.testing.assert_close(_matrix_to_coo_obc(nbr_idx, counts), expected)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
@pytest.mark.parametrize("mode,fill_value", [(True, -1), (False, 123), ([True, True, False], -1)])
def test_neighbor_matrix_pbc_and_unified_match_neighbor_list(namespace, device, mode, fill_value):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    g = torch.Generator().manual_seed(11)
    cell = torch.tensor([[6.0, 1.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 12.0]], device=device)
    pos = (torch.rand((32, 3), generator=g) @ cell.cpu()).to(device)
    batch = torch.repeat_interleave(torch.arange(2, dtype=torch.long), 16).to(device)
    pbc = mode if isinstance(mode, bool) else torch.tensor(mode, device=device)
    k = 12

    ref_edges, ref_shifts = backend.neighbor_list(pos, 4.5, batch, k, cell=cell, pbc=pbc)
    nbr_idx, nbr_shifts, counts = backend.neighbor_matrix(pos, 4.5, batch, k, cell=cell, pbc=pbc, fill_value=fill_value)
    assert nbr_idx.shape == (32, k) and nbr_shifts.shape == (32, k, 3) and counts.shape == (32,)
    assert nbr_idx.dtype == nbr_shifts.dtype == counts.dtype == torch.int32
    invalid = torch.arange(k, device=device)[None] >= counts[:, None]
    assert bool((nbr_idx[invalid] == fill_value).all())
    assert not bool(nbr_shifts[invalid].any())

    ref_set = set(map(tuple, torch.cat((ref_edges.T, ref_shifts), dim=1).cpu().tolist()))
    actual_set = _matrix_to_pbc_set(nbr_idx, nbr_shifts, counts)
    assert actual_set == ref_set


@pytest.mark.parametrize("namespace,device", _BACKENDS)
def test_neighbor_matrix_empty_and_singleton(namespace, device):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    for n in (0, 1):
        pos = torch.zeros((n, 3), device=device)
        idx, cnt = backend.neighbor_matrix_obc(pos, 2.0, max_neighbors=8, fill_value=-1)
        assert idx.shape == (n, 8) and cnt.shape == (n,)
        assert bool((idx == -1).all()) and not bool(cnt.any())


@pytest.mark.parametrize("mode", ["obc_small", "obc_large", "pbc_full", "pbc_false_bin_width"])
@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("warp") is None,
    reason="CUDA and Warp required",
)
def test_warp_neighbor_matrix_zero_sync_cuda_graph_capture(mode):
    """Verify validate=False + num_graphs executes with 0 D2H syncs inside a CUDA Graph."""
    from qqtools.plugins.qneighbor.cuda import warp as qn_warp

    g = torch.Generator(device="cuda").manual_seed(99)
    if mode == "obc_small":
        pos = torch.randn((64, 3), device="cuda", generator=g) * 4.0
        batch = torch.repeat_interleave(torch.arange(2, device="cuda"), 32)
        run = lambda p: qn_warp.neighbor_matrix_obc(p, 5.0, batch, 16, num_graphs=2, validate=False)
        ref_edges = qn_warp.neighbor_list_obc(pos, 5.0, batch, 16)
    elif mode == "obc_large":
        pos = torch.rand((4100, 3), device="cuda", generator=g) * 36.0
        batch = torch.zeros(4100, device="cuda", dtype=torch.long)
        run = lambda p: qn_warp.neighbor_matrix_obc(p, 5.0, batch, 16, num_graphs=1, validate=False)
        ref_edges = qn_warp.neighbor_list_obc(pos, 5.0, batch, 16)
    elif mode == "pbc_false_bin_width":
        pos = torch.randn((32, 3), device="cuda", generator=g) * 3.0
        batch = torch.repeat_interleave(torch.arange(2, device="cuda"), 16)
        run = lambda p: qn_warp.neighbor_matrix_pbc(
            p, 4.0, batch, 12, pbc=False, bin_width=2.0, num_graphs=2, validate=False
        )
        ref_edges, ref_shifts = qn_warp.neighbor_list_pbc(pos, 4.0, batch, 12, pbc=False, bin_width=2.0)
    else:
        cell = torch.eye(3, device="cuda").unsqueeze(0).repeat(2, 1, 1) * 10.0
        pos = torch.rand((64, 3), device="cuda", generator=g) * 10.0
        batch = torch.repeat_interleave(torch.arange(2, device="cuda"), 32)
        run = lambda p: qn_warp.neighbor_matrix_pbc(
            p, 5.0, batch, 16, cell=cell, pbc=True, num_graphs=2, validate=False
        )
        ref_edges, ref_shifts = qn_warp.neighbor_list_pbc(pos, 5.0, batch, 16, cell=cell, pbc=True)

    # Warmup on a side stream before CUDA Graph capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            run(pos)
    torch.cuda.current_stream().wait_stream(s)

    # Capture entire neighbor_matrix call into a CUDA Graph (fails immediately if any D2H sync occurs!)
    static_pos = pos.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = run(static_pos)
    graph.replay()
    torch.cuda.synchronize()

    if mode in ("pbc_full", "pbc_false_bin_width"):
        nbr_idx, nbr_shifts, counts = static_out
        ref_set = set(map(tuple, torch.cat((ref_edges.T, ref_shifts), dim=1).cpu().tolist()))
        assert _matrix_to_pbc_set(nbr_idx, nbr_shifts, counts) == ref_set
    else:
        nbr_idx, counts = static_out
        torch.testing.assert_close(_matrix_to_coo_obc(nbr_idx, counts), ref_edges)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
def test_neighbor_matrix_obc_interleaved_batch_positive_fill_value(namespace, device):
    """Interleaved batch with fill_value >= N must not index out of bounds during remap."""
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device=device)
    batch = torch.tensor([0, 1, 0, 1], dtype=torch.long, device=device)
    nbr_idx, counts = backend.neighbor_matrix_obc(pos, 2.0, batch, max_neighbors=4, fill_value=999, validate=True)
    expected = backend.neighbor_list_obc(pos, 2.0, batch, max_neighbors=4)
    assert counts.tolist() == [1, 1, 1, 1]
    assert bool((nbr_idx[:, 1:] == 999).all())
    torch.testing.assert_close(_matrix_to_coo_obc(nbr_idx, counts), expected)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("warp") is None,
    reason="CUDA and Warp required",
)
def test_warp_neighbor_matrix_pbc_zero_sync_large_image_offset():
    """Zero-sync PBC path must preserve image offsets strictly exceeding 10-bit packing (>= 513)."""
    from qqtools.plugins.qneighbor.cuda import warp as qn_warp

    cell = torch.diag(torch.tensor([1000.0, 1000.0, 1.0], device="cuda"))
    pos = torch.zeros((1, 3), device="cuda")
    batch = torch.zeros(1, dtype=torch.long, device="cuda")
    ref_edges, ref_shifts = qn_warp.neighbor_list_pbc(pos, 513.5, batch, 1026, cell=cell, pbc=True)
    assert int(ref_shifts.abs().max()) >= 513
    nbr_idx, nbr_shifts, counts = qn_warp.neighbor_matrix_pbc(
        pos, 513.5, batch, 1026, cell=cell, pbc=True, num_graphs=1, validate=False
    )
    ref_set = set(map(tuple, torch.cat((ref_edges.T, ref_shifts), dim=1).cpu().tolist()))
    assert _matrix_to_pbc_set(nbr_idx, nbr_shifts, counts) == ref_set


@pytest.mark.parametrize("namespace,device", _BACKENDS)
def test_neighbor_matrix_rejects_out_of_range_fill_value(namespace, device):
    """All backends must consistently reject fill_value outside signed int32."""
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    pos = torch.zeros((2, 3), device=device)
    with pytest.raises(OverflowError, match="int32"):
        backend.neighbor_matrix_obc(pos, 2.0, max_neighbors=4, fill_value=(1 << 32) + 17)
    with pytest.raises(OverflowError, match="int32"):
        backend.neighbor_matrix_pbc(pos, 2.0, max_neighbors=4, cell=torch.eye(3, device=device), fill_value=-(1 << 32))


def test_cpu_neighbor_matrix_pbc_rejects_int32_shift_overflow():
    """CPU PBC matrix should raise OverflowError instead of silently truncating int64 shifts."""
    from qqtools.plugins.qneighbor.cpu import neighbor_matrix_pbc

    pos = torch.tensor([[0.0, 0.0, 0.0], [float(2**32) + 0.25, 0.0, 0.0]], dtype=torch.float64)
    cell = torch.eye(3, dtype=torch.float64)
    with pytest.raises(OverflowError, match="int32"):
        neighbor_matrix_pbc(pos, 0.5, max_neighbors=4, cell=cell, pbc=True)
