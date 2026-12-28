"""Independent brute-force oracle verification for Warp CUDA uncapped radius search."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from test_unbounded_radius import (
    _csr_to_coo,
    _oracle_obc,
    _oracle_pbc,
    _row_multisets_from_coo,
    _row_multisets_from_csr,
)

from qqtools.plugins.qneighbor._boundary import cutoff_squared_scalar
from qqtools.plugins.qneighbor.cuda import warp
from qqtools.plugins.qneighbor.cuda.warp import _pbc_grid

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _assert_obc(pos: torch.Tensor, batch: torch.Tensor | None, cutoff: float) -> None:
    expected = _oracle_obc(pos, batch, cutoff)
    ptr, src = warp.neighbor_csr_obc(pos, cutoff, batch, max_neighbors=None)
    edges = warp.neighbor_list_obc(pos, cutoff, batch, max_neighbors=None)
    assert ptr.shape == (len(pos) + 1,) and ptr.dtype == torch.long and ptr.device == pos.device
    assert src.dtype == torch.long and src.device == pos.device
    assert torch.equal(_csr_to_coo(ptr, src), edges)
    assert _row_multisets_from_csr(ptr, src) == expected
    assert _row_multisets_from_coo(edges, len(pos)) == expected


def _assert_pbc(
    pos: torch.Tensor,
    batch: torch.Tensor | None,
    cell: torch.Tensor | None,
    pbc: torch.Tensor | bool,
    cutoff: float,
    *,
    bin_width: float | None = None,
) -> None:
    expected = _oracle_pbc(pos, batch, cell, pbc, cutoff)
    ptr, src, off = warp.neighbor_csr_pbc(
        pos, cutoff, batch, max_neighbors=None, cell=cell, pbc=pbc, bin_width=bin_width
    )
    edges, edge_off = warp.neighbor_list_pbc(
        pos, cutoff, batch, max_neighbors=None, cell=cell, pbc=pbc, bin_width=bin_width
    )
    assert ptr.shape == (len(pos) + 1,) and ptr.dtype == torch.long and ptr.device == pos.device
    assert src.dtype == torch.long and off.dtype == torch.long
    assert torch.equal(_csr_to_coo(ptr, src), edges)
    assert torch.equal(off, edge_off)
    assert _row_multisets_from_csr(ptr, src, off) == expected
    assert _row_multisets_from_coo(edges, len(pos), edge_off) == expected


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [0, 1, 12, 48, 65])
def test_warp_uncapped_obc_matches_oracle(dtype, n):
    g = torch.Generator().manual_seed(701 + n)
    pos = (torch.randn((n, 3), generator=g, dtype=dtype) * 1.1).cuda()
    _assert_obc(pos, None, 2.5)


def test_warp_uncapped_obc_degree_over_32_coincident_and_collapsed():
    # 50 coincident atoms (degree 49 > 32), plus isolated and boundary atoms.
    coincident = torch.zeros((50, 3), dtype=torch.float32, device="cuda")
    extras = torch.tensor([[1.0, 0.0, 0.0], [100.0, 0.0, 0.0], [-50.0, 0.0, 0.0]], dtype=torch.float32, device="cuda")
    pos = torch.cat((coincident, extras), dim=0)
    _assert_obc(pos, None, 1.0)
    ptr, _ = warp.neighbor_csr_obc(pos, 1.0, max_neighbors=None)
    assert int((ptr[1] - ptr[0]).item()) == 49

    # Collapsed line along X axis.
    line = torch.zeros((72, 3), dtype=torch.float64, device="cuda")
    line[:, 0] = torch.linspace(0.0, 5.0, 72, dtype=torch.float64, device="cuda")
    _assert_obc(line, None, 3.0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_warp_uncapped_obc_low_precision_fallback(dtype):
    g = torch.Generator().manual_seed(710)
    pos = (torch.randn((48, 3), generator=g, dtype=dtype) * 1.2).cuda()
    batch = torch.tensor(([2, 0, 2, 1] * 12), dtype=torch.long, device="cuda")
    _assert_obc(pos, None, 2.2)
    _assert_obc(pos, batch, 2.2)
    # Empty input.
    empty = torch.empty((0, 3), dtype=dtype, device="cuda")
    _assert_obc(empty, None, 1.5)
    # Low-precision PBC must still reject loudly.
    cell = torch.eye(3, dtype=torch.float32, device="cuda") * 10.0
    with pytest.raises(ValueError, match="float32 or float64"):
        warp.neighbor_csr_pbc(pos, 2.0, max_neighbors=None, cell=cell, pbc=True)
    with pytest.raises(ValueError, match="float32 or float64"):
        warp.neighbor_list_pbc(pos, 2.0, max_neighbors=None, cell=cell, pbc=True)


def test_warp_uncapped_obc_sparse_batch_ids_and_strict_cutoff():
    g = torch.Generator().manual_seed(720)
    pos = (torch.randn((32, 3), generator=g, dtype=torch.float32) * 1.3).cuda()
    # Sparse batch ID >= max(n, 65536) forces _torch_csr_uncapped fallback.
    batch = torch.tensor(([100_000, 100_002] * 16), dtype=torch.long, device="cuda")
    _assert_obc(pos, batch, 2.5)

    # Exact cutoff boundary d == cutoff vs nextafter(cutoff, +inf).
    pair = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64, device="cuda")
    assert warp.neighbor_list_obc(pair, 1.0, max_neighbors=None).shape == (2, 0)
    assert warp.neighbor_list_obc(pair, float(np.nextafter(1.0, 2.0)), max_neighbors=None).shape == (2, 2)

    # N > 0, E = 0.
    far = torch.tensor([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]], dtype=torch.float32, device="cuda")
    ptr0, src0 = warp.neighbor_csr_obc(far, 1.0, max_neighbors=None)
    assert ptr0.tolist() == [0, 0, 0] and src0.shape == (0,)


@pytest.mark.parametrize(
    "coords",
    [
        [[16777220.0, 0.0, 0.0], [16777222.0, 0.0, 0.0]],
        [[16777219.0, 0.0, 0.0], [16777221.0, 0.0, 0.0]],
        [[16777214.0, 0.0, 0.0], [16777216.0, 0.0, 0.0]],
        [[16777218.0, 0.0, 0.0], [16777220.0, 0.0, 0.0]],
    ],
)
def test_warp_uncapped_pbc_fp32_large_rigid_translation(coords):
    pos = torch.tensor(coords, dtype=torch.float32, device="cuda")
    cell = torch.eye(3, dtype=torch.float32, device="cuda") * 10.0
    _assert_pbc(pos, None, cell, True, 2.1)
    ptr, src, off = warp.neighbor_csr_pbc(pos, 2.1, max_neighbors=None, cell=cell, pbc=True)
    # Must not drop valid neighbors (1 -> 0 and 0 -> 1).
    assert ptr.tolist() == [0, 1, 2]
    assert src.tolist() == [1, 0]
    assert off.tolist() == [[0, 0, 0], [0, 0, 0]]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_warp_uncapped_pbc_self_images_skewed_and_bin_width(dtype):
    # Single atom in unit cube with cutoff 2.5 -> 56 nonzero-offset self images (> 32).
    pos_one = torch.zeros((1, 3), dtype=dtype, device="cuda")
    cell_one = torch.eye(3, dtype=dtype, device="cuda")
    _assert_pbc(pos_one, None, cell_one, True, 2.5)
    ptr, _, _ = warp.neighbor_csr_pbc(pos_one, 2.5, max_neighbors=None, cell=cell_one, pbc=True)
    assert int(ptr[-1]) > 32

    # Skewed cell with unwrapped coordinates and explicit bin_width.
    g = torch.Generator().manual_seed(730)
    cell_skew = torch.tensor(
        [[2.2, 0.0, 0.0], [1.4, 1.9, 0.0], [-0.7, 0.8, 2.5]],
        dtype=dtype,
        device="cuda",
    )
    frac = torch.rand((10, 3), generator=g, dtype=dtype).cuda()
    winding = torch.randint(-3, 4, (10, 3), generator=g).cuda()
    pos_skew = (frac + winding.to(dtype)) @ cell_skew
    _assert_pbc(pos_skew, None, cell_skew, True, 3.8)
    _assert_pbc(pos_skew, None, cell_skew, True, 3.8, bin_width=1.5)


def test_warp_uncapped_pbc_partial_mixed_batches_empty_and_strict_cutoff():
    g = torch.Generator().manual_seed(740)
    cells = torch.tensor(
        [
            [[3.0, 0.5, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
            [[2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 2.5]],
            [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        ],
        dtype=torch.float64,
        device="cuda",
    )
    flags = torch.tensor(
        [[True, False, False], [True, True, False], [False, False, False], [True, True, True]],
        device="cuda",
    )
    batch = torch.tensor([3, 0, 1, 2, 3, 1, 0, 2, 3, 0, 1, 3], dtype=torch.long, device="cuda")
    pos = (torch.randn((len(batch), 3), generator=g, dtype=torch.float64) * 1.5).cuda()
    _assert_pbc(pos, batch, cells, flags, 3.2)

    # All-open pbc=False with and without bin_width.
    _assert_pbc(pos, batch, None, False, 2.5)
    _assert_pbc(pos, batch, None, False, 2.5, bin_width=1.2)

    # Empty PBC input and singular cell check.
    empty = torch.empty((0, 3), dtype=torch.float64, device="cuda")
    _assert_pbc(empty, None, cells[0], True, 2.0)
    singular = torch.zeros((3, 3), dtype=torch.float64, device="cuda")
    with pytest.raises(ValueError, match="finite nonsingular"):
        warp.neighbor_csr_pbc(empty, 2.0, max_neighbors=None, cell=singular, pbc=True)

    # Strict cutoff boundary in PBC.
    pair = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64, device="cuda")
    big_cell = torch.eye(3, dtype=torch.float64, device="cuda") * 20.0
    assert warp.neighbor_list_pbc(pair, 1.0, max_neighbors=None, cell=big_cell, pbc=True)[0].shape == (2, 0)
    assert warp.neighbor_list_pbc(pair, float(np.nextafter(1.0, 2.0)), max_neighbors=None, cell=big_cell, pbc=True)[
        0
    ].shape == (2, 2)


def test_warp_uncapped_determinism_and_generic_dispatch():
    g = torch.Generator().manual_seed(750)
    pos = (torch.randn((40, 3), generator=g, dtype=torch.float32) * 1.2).cuda()
    cell = torch.eye(3, dtype=torch.float32, device="cuda") * 4.0

    r1 = warp.neighbor_csr_obc(pos, 2.5, max_neighbors=None)
    r2 = warp.neighbor_csr_obc(pos, 2.5, max_neighbors=None)
    assert torch.equal(r1[0], r2[0]) and torch.equal(r1[1], r2[1])

    p1 = warp.neighbor_csr_pbc(pos, 2.8, max_neighbors=None, cell=cell, pbc=True)
    p2 = warp.neighbor_csr_pbc(pos, 2.8, max_neighbors=None, cell=cell, pbc=True)
    assert torch.equal(p1[0], p2[0]) and torch.equal(p1[1], p2[1]) and torch.equal(p1[2], p2[2])

    # Generic neighbor_list / neighbor_csr dispatch with max_neighbors=None.
    e_gen, o_gen = warp.neighbor_list(pos, 2.8, max_neighbors=None, cell=cell, pbc=True)
    ptr_gen, src_gen, off_gen = warp.neighbor_csr(pos, 2.8, max_neighbors=None, cell=cell, pbc=True)
    assert torch.equal(_csr_to_coo(ptr_gen, src_gen), e_gen)
    assert torch.equal(off_gen, o_gen)
    assert torch.equal(ptr_gen, p1[0]) and torch.equal(src_gen, p1[1]) and torch.equal(off_gen, p1[2])


def test_warp_matrix_rejects_none_and_validation_errors():
    pos = torch.randn((8, 3), dtype=torch.float32, device="cuda")
    cell = torch.eye(3, dtype=torch.float32, device="cuda") * 5.0
    with pytest.raises(TypeError, match="neighbor_matrix requires a positive integer max_neighbors"):
        warp.neighbor_matrix_obc(pos, 2.0, max_neighbors=None)
    with pytest.raises(TypeError, match="neighbor_matrix requires a positive integer max_neighbors"):
        warp.neighbor_matrix_pbc(pos, 2.0, max_neighbors=None, cell=cell, pbc=True)

    # Non-CUDA rejection.
    cpu_pos = pos.cpu()
    with pytest.raises(ValueError, match="CUDA"):
        warp.neighbor_list_obc(cpu_pos, 2.0, max_neighbors=None)
    with pytest.raises(ValueError, match="CUDA"):
        warp.neighbor_csr_obc(cpu_pos, 2.0, max_neighbors=None)


def test_warp_uncapped_winding_and_extent_overflow():
    cell = torch.eye(3, dtype=torch.float64, device="cuda")
    # |x| >= 2^29 must raise OverflowError loudly.
    huge_pos = torch.tensor([[float(1 << 29) + 1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64, device="cuda")
    with pytest.raises(OverflowError, match="winding"):
        warp.neighbor_csr_pbc(huge_pos, 1.5, max_neighbors=None, cell=cell, pbc=True)

    # Search extent exceeding int32 range must raise OverflowError loudly (windings remain in range).
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]], dtype=torch.float64, device="cuda")
    tiny_cell = torch.eye(3, dtype=torch.float64, device="cuda") * 1e-9
    with pytest.raises(OverflowError, match="extent"):
        warp.neighbor_csr_pbc(pos, 10.0, max_neighbors=None, cell=tiny_cell, pbc=True)

    # Collapsed open-axis atoms with huge cutoff=1e6 must not overflow int32 search extents.
    coinc = torch.zeros((16, 3), dtype=torch.float32, device="cuda")
    ptr_big, src_big = warp.neighbor_csr_obc(coinc, 1e6, max_neighbors=None)
    assert int(ptr_big[-1]) == 16 * 15 and src_big.shape == (16 * 15,)


def test_warp_uncapped_fill_pass_detects_overfill_and_underfill():
    import warp as wp

    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
        dtype=torch.float32,
        device="cuda",
    )
    batch = torch.zeros(len(pos), dtype=torch.long, device="cuda")
    cutoff = 1.2
    cutoff2 = cutoff_squared_scalar(cutoff, pos.dtype)
    stream, periodic_images, open_axes, _, _, _, _, _, arrays = _pbc_grid._prepare_grid_state(
        wp,
        pos,
        None,
        False,
        batch,
        cutoff,
        bin_width=None,
        num_graphs=None,
        validate=True,
        zero_sync=False,
        uncapped=True,
    )
    # True counts for pos with cutoff 1.2 are [2, 3, 3, 2] -> total 10.
    true_ptr = torch.tensor([0, 2, 5, 8, 10], dtype=torch.long, device="cuda")
    # Sanity: exact row_ptr succeeds.
    ptr, src = _pbc_grid._run_uncapped_fill_pass(
        wp,
        stream,
        pos.dtype,
        pos.device,
        len(pos),
        periodic_images,
        False,
        arrays,
        cutoff,
        cutoff2,
        true_ptr,
        10,
        write_coo=False,
        return_offsets=False,
    )
    assert torch.equal(ptr, true_ptr) and src.shape == (10,)

    # Overfill: shrink row 1 capacity by 1.
    overfill_ptr = torch.tensor([0, 2, 4, 7, 9], dtype=torch.long, device="cuda")
    with pytest.raises(RuntimeError, match="overfill"):
        _pbc_grid._run_uncapped_fill_pass(
            wp,
            stream,
            pos.dtype,
            pos.device,
            len(pos),
            periodic_images,
            False,
            arrays,
            cutoff,
            cutoff2,
            overfill_ptr,
            9,
            write_coo=False,
            return_offsets=False,
        )

    # Underfill: expand row 1 capacity by 1.
    underfill_ptr = torch.tensor([0, 2, 6, 9, 11], dtype=torch.long, device="cuda")
    with pytest.raises(RuntimeError, match="underfill"):
        _pbc_grid._run_uncapped_fill_pass(
            wp,
            stream,
            pos.dtype,
            pos.device,
            len(pos),
            periodic_images,
            False,
            arrays,
            cutoff,
            cutoff2,
            underfill_ptr,
            11,
            write_coo=False,
            return_offsets=False,
        )


def test_warp_uncapped_coo_1d_slice_descriptors_and_edge_limit_overflow(monkeypatch):
    import warp as wp

    # 1D COO slice descriptors must have strides[0] == 8 independent of row width (avoiding 2D 2^28 overflow).
    edges_view = torch.empty((2, 17), dtype=torch.long, device="cuda")
    d_2d = _pbc_grid._wp_descriptor(wp, edges_view)
    d_src = _pbc_grid._wp_descriptor(wp, edges_view[0])
    d_dst = _pbc_grid._wp_descriptor(wp, edges_view[1])
    assert list(d_2d.strides)[:2] == [17 * 8, 8]
    assert list(d_src.strides)[:2] == [8, 0]
    assert list(d_dst.strides)[:2] == [8, 0]

    # Inject Pass 1 counts summing to 2^31 > int32.max without allocating huge output tensors.
    @wp.kernel(enable_backward=False)
    def _inject_overflow_counts(counts: wp.array(dtype=wp.int64)):
        counts[wp.tid()] = wp.int64(1 << 30)

    real_launch = wp.launch
    pass1_write_coo_flags: list[bool] = []
    real_kernel_fn = _pbc_grid._uncapped_csr_kernel

    def _spy_kernel(dtype, periodic_images, full_pbc=False, is_fill=False, write_coo=False):
        if not is_fill:
            pass1_write_coo_flags.append(write_coo)
        return real_kernel_fn(dtype, periodic_images, full_pbc, is_fill=is_fill, write_coo=write_coo)

    def _fake_launch(kernel, dim, inputs, **kw):
        if len(inputs) == 25 and inputs[19] is not None and inputs[20] is None:
            return real_launch(_inject_overflow_counts, dim=dim, inputs=[inputs[19]], stream=kw.get("stream"))
        return real_launch(kernel, dim=dim, inputs=inputs, **kw)

    monkeypatch.setattr(_pbc_grid, "_uncapped_csr_kernel", _spy_kernel)
    monkeypatch.setattr(wp, "launch", _fake_launch)
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=torch.float32, device="cuda")
    with pytest.raises(OverflowError, match=str(torch.iinfo(torch.int32).max)):
        warp.neighbor_list_obc(pos, 1.0, max_neighbors=None)
    assert pass1_write_coo_flags == [False]


@pytest.mark.parametrize(
    "axis,sign,cell_rows,pbc_mask",
    [
        (
            1,
            1.0,
            [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            [True, False, False],
        ),
        (
            2,
            1.0,
            [[10.0, 1.5, 0.0], [0.0, 10.0, 1.2], [0.5, -0.8, 10.0]],
            [True, True, False],
        ),
        (
            0,
            -1.0,
            [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            [False, True, True],
        ),
    ],
)
def test_warp_uncapped_partial_pbc_large_open_axis_fp32(axis, sign, cell_rows, pbc_mask):
    # Reviewer counterexample (y=[16777214, 16777216], dense linspace in [16777204, 16777226],
    # cell=10*I, pbc=[True, False, False], cutoff=2.01, bin_width=0.1, float32) plus
    # skewed-cell z-axis and negative x-axis class variants.
    dense = torch.linspace(16777204.0, 16777226.0, 64, dtype=torch.float32, device="cuda") * sign
    vals = torch.cat((torch.tensor([16777214.0, 16777216.0], dtype=torch.float32, device="cuda") * sign, dense))
    pos = torch.zeros((len(vals), 3), dtype=torch.float32, device="cuda")
    pos[:, axis] = vals
    cell = torch.tensor(cell_rows, dtype=torch.float32, device="cuda")
    pbc = torch.tensor(pbc_mask, dtype=torch.bool, device="cuda")
    _assert_pbc(pos, None, cell, pbc, 2.01, bin_width=0.1)
    ptr, src, _ = warp.neighbor_csr_pbc(pos, 2.01, max_neighbors=None, cell=cell, pbc=pbc, bin_width=0.1)
    assert 1 in src[ptr[0] : ptr[1]].tolist()
    assert 0 in src[ptr[1] : ptr[2]].tolist()


@pytest.mark.parametrize(
    "coords,expected_shifts",
    [
        ([[4.0, 0.0, 0.0], [1e8, 0.0, 0.0]], [[10000000, 0, 0], [-10000000, 0, 0]]),
        ([[0.0, 0.0, 0.0], [100000008.0, 0.0, 0.0]], [[10000001, 0, 0], [-10000001, 0, 0]]),
    ],
)
def test_warp_uncapped_pbc_fp32_large_winding_diff_multi_bin_width(coords, expected_shifts):
    """Large FP32 winding differences must match direct working-precision evaluation across bin widths."""
    pos = torch.tensor(coords, dtype=torch.float32, device="cuda")
    cell = torch.eye(3, dtype=torch.float32, device="cuda") * 10.0
    cutoff = 0.5
    cutoff2 = cutoff_squared_scalar(cutoff, torch.float32)

    # Independent direct FP32 working-precision enumeration over surrounding shifts.
    p_cpu = pos.cpu()
    c_cpu = cell.cpu()
    expected = {}
    for t in range(2):
        rows = []
        for s in range(2):
            base_shift = int(round(float((p_cpu[s, 0] - p_cpu[t, 0]).double() / 10.0)))
            for dsh in range(-6, 7):
                sh = base_shift + dsh
                if s == t and sh == 0:
                    continue
                shift_vec = torch.tensor([float(sh), 0.0, 0.0], dtype=torch.float32)
                delta = (p_cpu[t] - p_cpu[s]) + shift_vec @ c_cpu
                if float((delta * delta).sum()) < cutoff2:
                    rows.append((s, sh, 0, 0))
        expected[t] = sorted(rows)
    assert expected == {0: [(1, *expected_shifts[0])], 1: [(0, *expected_shifts[1])]}

    for bw in (None, 0.5, 1.0, 5.0, 10.0):
        ptr, src, off = warp.neighbor_csr_pbc(pos, cutoff, max_neighbors=None, cell=cell, pbc=True, bin_width=bw)
        edges, edge_off = warp.neighbor_list_pbc(pos, cutoff, max_neighbors=None, cell=cell, pbc=True, bin_width=bw)
        assert torch.equal(_csr_to_coo(ptr, src), edges)
        assert torch.equal(off, edge_off)
        assert ptr.tolist() == [0, 1, 2]
        assert src.tolist() == [1, 0]
        assert off.tolist() == expected_shifts


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_warp_uncapped_pbc_strongly_anisotropic_cell_and_host_extent_guard(dtype):
    """Anisotropic diagonal cells must not blow up orthogonal-axis margins or traversal extents."""
    cell = torch.diag(torch.tensor([1.0, 1.0, 1e10], dtype=dtype, device="cuda"))
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]], dtype=dtype, device="cuda")
    ptr, src, off = warp.neighbor_csr_pbc(pos, 0.1, max_neighbors=None, cell=cell, pbc=True)
    edges, edge_off = warp.neighbor_list_pbc(pos, 0.1, max_neighbors=None, cell=cell, pbc=True)
    assert torch.equal(_csr_to_coo(ptr, src), edges)
    assert torch.equal(off, edge_off)
    assert ptr.tolist() == [0, 1, 2]
    assert src.tolist() == [1, 0]
    assert off.tolist() == [[0, 0, 0], [0, 0, 0]]

    # Extreme traversal budget must be rejected on host instead of launching a runaway kernel.
    tiny = torch.eye(3, dtype=dtype, device="cuda") * 1e-3
    with pytest.raises(OverflowError, match="extent"):
        warp.neighbor_csr_pbc(pos, 1.0, max_neighbors=None, cell=tiny, pbc=True)

    # Extreme skew outside the FP32 precision envelope must raise OverflowError loudly.
    if dtype == torch.float32:
        ill_skew = torch.tensor([[1.0, 0.0, 0.0], [1.0, 1e-7, 0.0], [0.0, 0.0, 1.0]], dtype=dtype, device="cuda")
        with pytest.raises(OverflowError, match="precision envelope"):
            warp.neighbor_csr_pbc(pos, 0.1, max_neighbors=None, cell=ill_skew, pbc=True)


def test_warp_uncapped_pbc_fp32_displacement_overflow_empty_graphs_and_auto_coarsen():
    """Cover FP32 displacement overflow, unoccupied-graph isolation, and auto-coarsening."""
    # P1-1: FP32 displacement/translation overflow (inf - inf = NaN) must never accept invalid edges.
    pos_ovf = torch.tensor([[-2e38, 0.0, 0.0], [2e38, 1.0, 0.0]], dtype=torch.float32, device="cuda")
    cell_ovf = torch.eye(3, dtype=torch.float32, device="cuda") * 2e38
    with pytest.raises(OverflowError, match="precision envelope"):
        warp.neighbor_csr_pbc(pos_ovf, 0.1, max_neighbors=None, cell=cell_ovf, pbc=True)

    # Tight shift-overflow check must not reject small pairs straddling zero in a huge cell.
    pos_straddle = torch.tensor([[-0.01, 0.0, 0.0], [0.01, 0.0, 0.0]], dtype=torch.float32, device="cuda")
    cell_huge_x = torch.diag(torch.tensor([2e38, 1.0, 1.0], dtype=torch.float32, device="cuda"))
    ptr_s, src_s, off_s = warp.neighbor_csr_pbc(pos_straddle, 0.1, max_neighbors=None, cell=cell_huge_x, pbc=True)
    assert ptr_s.tolist() == [0, 1, 2] and src_s.tolist() == [1, 0] and off_s.tolist() == [[0, 0, 0], [0, 0, 0]]

    # P2-1: Unoccupied graph 1 must not trigger precision or traversal OverflowError.
    pos_gap = torch.zeros((2, 3), dtype=torch.float32, device="cuda")
    batch_gap = torch.tensor([0, 2], dtype=torch.long, device="cuda")
    for unused_cell in (
        torch.eye(3, dtype=torch.float32, device="cuda") * 1e-4,
        torch.tensor([[1.0, 0.0, 0.0], [1.0, 1e-7, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device="cuda"),
    ):
        cells = torch.stack(
            (
                torch.eye(3, dtype=torch.float32, device="cuda"),
                unused_cell,
                torch.eye(3, dtype=torch.float32, device="cuda"),
            )
        )
        ptr, src, off = warp.neighbor_csr_pbc(pos_gap, 0.1, batch_gap, max_neighbors=None, cell=cells, pbc=True)
        assert ptr.tolist() == [0, 0, 0] and src.shape == (0,) and off.shape == (0, 3)

    # Metadata validation for singular unoccupied cells must still raise ValueError.
    cells_sing = torch.eye(3, dtype=torch.float32, device="cuda").repeat(3, 1, 1)
    cells_sing[1].zero_()
    with pytest.raises(ValueError, match="finite periodic cells"):
        warp.neighbor_csr_pbc(pos_gap, 0.1, batch_gap, max_neighbors=None, cell=cells_sing, pbc=True)

    # P2-2: Recoverable large-winding input must auto-coarsen periodic dims instead of raising OverflowError.
    pos_wind = torch.tensor([[0.0, 0.0, 0.0], [1e9, 1e9, 1e9]], dtype=torch.float32, device="cuda")
    cell10 = torch.eye(3, dtype=torch.float32, device="cuda") * 10.0
    ptr_auto, src_auto, off_auto = warp.neighbor_csr_pbc(pos_wind, 0.5, max_neighbors=None, cell=cell10, pbc=True)
    ptr_ref, src_ref, off_ref = warp.neighbor_csr_pbc(
        pos_wind, 0.5, max_neighbors=None, cell=cell10, pbc=True, bin_width=10.0
    )
    assert _row_multisets_from_csr(ptr_auto, src_auto, off_auto) == _row_multisets_from_csr(ptr_ref, src_ref, off_ref)


@pytest.mark.parametrize("cap", [None, 32])
def test_warp_obc_rejects_negative_batch_ids_consistently(cap):
    """Both COO and CSR OBC must reject negative batch IDs for singleton and multi-atom inputs."""
    for pos, batch in (
        (torch.zeros((1, 3), dtype=torch.float32, device="cuda"), torch.tensor([-1], device="cuda")),
        (torch.zeros((2, 3), dtype=torch.float32, device="cuda"), torch.tensor([-1, -1], device="cuda")),
        (torch.zeros((2, 3), dtype=torch.float16, device="cuda"), torch.tensor([-1, 0], device="cuda")),
    ):
        with pytest.raises(ValueError, match="nonnegative"):
            warp.neighbor_list_obc(pos, 1.0, batch, max_neighbors=cap)
        with pytest.raises(ValueError, match="nonnegative"):
            warp.neighbor_csr_obc(pos, 1.0, batch, max_neighbors=cap)
