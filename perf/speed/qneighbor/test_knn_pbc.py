"""Periodic image ordering against independent finite lattice enumeration."""

import importlib.util
import math
from itertools import product

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("unused_periodic", [False, True])
def test_open_tensor_mask_preserves_interleaved_graphs(knn_backend, unused_periodic):
    api, device = knn_backend
    pos = torch.arange(12, device=device, dtype=torch.float64).reshape(4, 3)
    batch = torch.tensor([0, 1, 0, 1], device=device)
    masks = torch.zeros((3, 3), device=device, dtype=torch.bool)
    masks[2] = unused_periodic
    ids, shifts, counts = api.knn_matrix_pbc(pos, 2, batch, pbc=masks)
    assert ids.tolist() == [[2, -1], [3, -1], [0, -1], [1, -1]]
    assert counts.tolist() == [1] * 4
    assert not shifts.any()
    edges, offsets = api.knn_list_pbc(pos, 2, batch, pbc=masks)
    assert edges.tolist() == [[2, 3, 0, 1], [0, 1, 2, 3]]
    assert not offsets.any()


def test_mixed_padding_outside_local_index_range(knn_backend):
    api, device = knn_backend
    pos = torch.zeros(3, 3, device=device)
    batch = torch.tensor([0, 1, 0], device=device)
    masks = torch.tensor([[False] * 3, [True, False, False]], device=device)
    ids, shifts, counts = api.knn_matrix_pbc(pos, 2, batch, cell=torch.eye(3, device=device), pbc=masks, fill_value=42)
    assert ids.tolist() == [[2, 42], [1, 1], [0, 42]]
    assert counts.tolist() == [1, 2, 1]
    assert not shifts[[0, 2]].any()
    assert shifts[1].tolist() == [[-1, 0, 0], [1, 0, 0]]


@pytest.mark.parametrize("full", [True, False])
def test_extreme_aspect_ratio_self_images(knn_backend, full):
    api, device = knn_backend
    pos = torch.zeros(1, 3, dtype=torch.float64, device=device)
    cell = torch.diag(pos.new_tensor([1e-12, 1, 1]))
    mask = True if full else torch.tensor([True, False, False], device=device)
    edges, offsets = api.knn_list_pbc(pos, 8, cell=cell, pbc=mask)
    assert edges.tolist() == [[0] * 8, [0] * 8]
    assert offsets.tolist() == [[i, 0, 0] for i in (-1, 1, -2, 2, -3, 3, -4, 4)]


def test_mixed_images(knn_backend):
    api, device = knn_backend
    cells = np.array([[[2.0, 1, 0], [0, 2, 0], [0, 0, 3]], np.eye(3), np.zeros((3, 3))])
    masks = [[True, True, False], [True] * 3, [False] * 3]
    x = np.array([[6.25, 3.0, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0], [2, 0, 0]])
    batch = [0, 1, 2, 0, 2]
    k = 31
    expected = []
    for t, g in enumerate(batch):
        row = []
        for s, h in enumerate(batch):
            if g != h:
                continue
            for offset in product(*(range(-9, 10) if active else (0,) for active in masks[g])):
                if s == t and not any(offset):
                    continue
                delta = x[t] - x[s] + offset @ cells[g]
                row.append((delta @ delta, s, offset))
        expected.extend((s, t, *offset) for _, s, offset in sorted(row)[:k])
    args = torch.tensor(x, device=device), k, torch.tensor(batch, device=device)
    kw = dict(cell=torch.tensor(cells, device=device), pbc=torch.tensor(masks, device=device))
    edges, offsets = api.knn_list_pbc(*args, **kw)
    torch.testing.assert_close((edges, offsets), api.knn_list(*args, **kw))
    torch.testing.assert_close(torch.cat((edges.T, offsets), 1).cpu(), torch.tensor(expected))
    ids, shifts, counts = api.knn_matrix_pbc(*args, **kw, fill_value=0)
    torch.testing.assert_close((ids, shifts, counts), api.knn_matrix(*args, **kw, fill_value=0))
    assert ids.dtype == counts.dtype == shifts.dtype == torch.int32
    valid = torch.arange(k, device=device) < counts[:, None]
    torch.testing.assert_close(ids[valid].long(), edges[0])
    torch.testing.assert_close(shifts[valid].long(), offsets)
    assert not shifts[~valid].any() and not ids[~valid].any()


def test_unwrapped_shifts(knn_backend):
    api, device = knn_backend
    x = torch.tensor([[0.0, 0, 0], [2**32 + 0.25, 0, 0]], dtype=torch.float64, device=device)
    cell = torch.eye(3, device=device, dtype=x.dtype)
    edges, offset = api.knn_list_pbc(x, 1, cell=cell)
    assert offset.tolist() == [[2**32, 0, 0], [-(2**32), 0, 0]]
    delta = x[edges[1]] - x[edges[0]] + offset.double() @ cell
    assert delta[:, 0].tolist() == [-0.25, 0.25]
    with pytest.raises(OverflowError, match="int32"):
        api.knn_matrix_pbc(x, 1, cell=cell)


def test_self_images_and_errors(knn_backend):
    api, device = knn_backend
    x = torch.zeros(1, 3, device=device)
    cell = torch.eye(3, device=device)
    mask = torch.tensor([True, False, False], device=device)
    _, offset = api.knn_list_pbc(x, 5, cell=cell, pbc=mask)
    assert offset[:, 0].tolist() == [-1, 1, -2, 2, -3]
    with pytest.raises(ValueError, match="cell"):
        api.knn_list_pbc(x, 1)
    with pytest.raises(ValueError, match="nonsingular"):
        api.knn_list_pbc(x, 1, cell=cell * 0)
    # Anisotropic orthogonal cells tighten along the short axis instead of overflowing.
    _, aniso_offset = api.knn_list_pbc(x, 8, cell=cell * cell.new_tensor([1e-6, 1, 1]))
    assert aniso_offset[:, 0].tolist() == [-1, 1, -2, 2, -3, 3, -4, 4]
    # Strongly sheared cells whose required image box still exceeds 65536 must fail.
    sheared = torch.tensor([[1.0, 0.0, 0.0], [1e5, 1e-2, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64, device=device)
    with pytest.raises(OverflowError, match="images"):
        api.knn_list_pbc(x.double(), 8, cell=sheared)


@pytest.fixture
def source_tiles(knn_backend, monkeypatch):
    api, _ = knn_backend
    if not api.__name__.endswith(".triton"):
        return None
    from qqtools.plugins.qneighbor import _knn_pbc
    from qqtools.plugins.qneighbor.cuda.triton import knn_pbc

    starts = set()
    launch = knn_pbc._launch

    def record(delta, center, images, cell, first_target, first_source):
        starts.add(first_source)
        return launch(delta, center, images, cell, first_target, first_source)

    monkeypatch.setattr(knn_pbc, "_launch", record)
    monkeypatch.setattr(_knn_pbc, "_TILE_CANDIDATES", 23)
    return starts


def test_source_tile_merge(knn_backend, source_tiles):
    api, device = knn_backend
    pos = torch.zeros(4, 3, device=device)
    cell = torch.eye(3, device=device)
    mask = torch.tensor([True, False, False], device=device)
    # A short nonperiodic axis routes Triton through its tiled fallback.
    cell[2, 2] = 0.001
    ids, shifts, counts = api.knn_matrix_pbc(pos, 5, cell=cell, pbc=mask)
    if source_tiles is not None:
        assert source_tiles == {0, 2}
    assert counts.tolist() == [5] * 4
    assert ids[0].tolist() == [1, 2, 3, 0, 0]
    assert shifts[0, :, 0].tolist() == [0, 0, 0, -1, 1]


def test_image_tiles_with_interleaved_partial_cells(knn_backend, source_tiles):
    api, device = knn_backend
    x = torch.tensor([[0.0, 0, 0], [0, 0, 0], [0.5, 1, 0], [1, 0, 0], [4, 0, 0], [2, 0, 0]], device=device)
    labels = torch.arange(6, device=device) % 2
    masks = torch.tensor([[True, False, False], [False, True, False]], device=device)
    cell = torch.tensor([[2.0, 0, 0], [1, 3, 0], [0, 0, 4]], device=device).T
    k = 7
    cell[2, 2] = 0.001
    edges, offsets = api.knn_list_pbc(x, k, labels, cell=cell, pbc=masks)
    if source_tiles is not None:
        assert source_tiles == {0, 2}
    points = x.cpu().numpy()
    lattice = cell.cpu().numpy()
    expected = []
    for target in range(len(x)):
        candidates = []
        for source in range(target % 2, len(x), 2):
            for image in range(-10, 11):
                if source == target and image == 0:
                    continue
                offset = (image, 0, 0) if target % 2 == 0 else (0, image, 0)
                delta = points[target] - points[source] + offset @ lattice
                candidates.append((delta @ delta, source, offset))
        expected.extend((src, target, *offset) for _, src, offset in sorted(candidates)[:k])
    assert torch.cat((edges.T, offsets), 1).tolist() == [list(row) for row in expected]


@pytest.mark.parametrize("dtype,h", [(torch.float32, 1e-8), (torch.float64, 1e-17)])
def test_neighbors_across_zero_keep_small_displacements(knn_backend, dtype, h):
    api, device = knn_backend
    pos = torch.tensor([[0, 0, 0], [-2 * h, 0, 0], [h, 0, 0]], dtype=dtype, device=device)
    cell = torch.eye(3, device=device, dtype=dtype)
    ids, shifts, counts = api.knn_matrix_pbc(pos, 1, cell=cell)
    assert ids.tolist() == [[2], [0], [0]]
    assert counts.tolist() == [1, 1, 1]
    assert not shifts.any()
    edges, offsets = api.knn_list_pbc(pos, 1, cell=cell)
    assert edges.tolist() == [[2, 0, 0], [0, 1, 2]]
    assert not offsets.any()


def test_translated_self_image_ties(knn_backend):
    api, device = knn_backend
    pos = torch.tensor([[0, 0.4, 0]], dtype=torch.float64, device=device)
    cell = torch.eye(3, device=device, dtype=pos.dtype)
    _, offsets = api.knn_list_pbc(pos, 1, cell=cell)
    assert offsets.tolist() == [[-1, 0, 0]]
    _, shifts, _ = api.knn_matrix_pbc(pos, 6, cell=cell)
    assert shifts[0].tolist() == [[-1, 0, 0], [0, -1, 0], [0, 0, -1], [0, 0, 1], [0, 1, 0], [1, 0, 0]]


def test_tiny_cell_reaches_third_shell(knn_backend):
    api, device = knn_backend
    pos = torch.zeros(1, 3, dtype=torch.float64, device=device)
    cell = torch.eye(3, device=device, dtype=pos.dtype) * 1e-40
    _, offsets = api.knn_list_pbc(pos, 120, cell=cell)
    expected = sorted(sum(v * v for v in shift) for shift in product(range(-3, 4), repeat=3) if any(shift))
    assert offsets.square().sum(1).tolist() == expected[:120]


def test_empty_graph_cell_is_ignored(knn_backend):
    api, device = knn_backend
    pos = torch.zeros(2, 3, device=device)
    cells = torch.eye(3, device=device).repeat(3, 1, 1)
    cells[1].zero_()
    batch = torch.tensor([0, 2], device=device)
    for mask in (True, torch.ones(3, dtype=torch.bool, device=device)):
        edges, offsets = api.knn_list_pbc(pos, 1, batch, cell=cells, pbc=mask)
        assert edges.tolist() == [[0, 1], [0, 1]]
        assert offsets.tolist() == [[-1, 0, 0], [-1, 0, 0]]


@pytest.mark.parametrize("k", [16, 128, 257, 1024])
def test_ranked_periodic_shells(knn_backend, k):
    api, device = knn_backend
    pos = torch.zeros(1, 3, dtype=torch.float64, device=device)
    cell = torch.eye(3, device=device, dtype=pos.dtype)
    ids, shifts, counts = api.knn_matrix_pbc(pos, k, cell=cell)
    expected = sorted((sum(v * v for v in s), s) for s in product(range(-7, 8), repeat=3) if any(s))
    assert counts.tolist() == [k] and not ids.any()
    assert shifts[0].tolist() == [list(s) for _, s in expected[:k]]


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("triton") is None, reason="CUDA and Triton required"
)
@pytest.mark.parametrize("k", [16, 128, 257])
def test_triton_complete_probe_does_not_compact_edges(k):
    from torch.utils._python_dispatch import TorchDispatchMode

    from qqtools.plugins.qneighbor.cuda.triton import knn_matrix_pbc

    class CheckFixedRows(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            # A single occupied graph with a sufficient probe needs neither
            # dynamic slot enumeration nor a histogram of COO targets.
            assert func not in (torch.ops.aten.nonzero.default, torch.ops.aten.bincount.default)
            return func(*args, **(kwargs or {}))

    pos = torch.zeros(1, 3, device="cuda", dtype=torch.float64)
    cell = torch.eye(3, device="cuda", dtype=pos.dtype)
    with CheckFixedRows():
        _, _, counts = knn_matrix_pbc(pos, k, cell=cell)
    assert counts.tolist() == [k]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_neighbors_straddling_half_cell(knn_backend, dtype, axis):
    api, device = knn_backend
    h = torch.finfo(dtype).eps / 4
    cell = torch.eye(3, device=device, dtype=dtype)
    pos = cell.new_zeros(3, 3)
    for sign in (-1, 1):
        for steps in ([-1, -5, 2], [-3, 2, -7]):
            pos[:, axis] = sign * (0.5 + h * cell.new_tensor(steps))
            # The farther source has a lower ID, so a spurious tie changes the result.
            ids, shifts, counts = api.knn_matrix_pbc(pos, 1, cell=cell)
            assert ids.tolist() == [[2], [0], [0]]
            assert counts.tolist() == [1, 1, 1]
            assert not shifts.any()
            edges, offsets = api.knn_list_pbc(pos, 1, cell=cell)
            assert edges.tolist() == [[2, 0, 0], [0, 1, 2]]
            assert not offsets.any()


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("tiled", [False, True])
def test_large_winding_keeps_distinct_candidates(knn_backend, k, tiled):
    api, device = knn_backend
    pos = torch.zeros(k + 2, 3, dtype=torch.float64, device=device)
    pos[0, 0] = 1e6
    pos[-2:, 0] = 1e-11
    cell = torch.eye(3, device=device, dtype=pos.dtype)
    # A short inactive axis exercises Triton's tiled search with absolute offsets.
    if tiled:
        cell[2, 2] = 0.001
    mask = torch.tensor([True, False, False], device=device) if tiled else True
    ids, shifts, counts = api.knn_matrix_pbc(pos, k, cell=cell, pbc=mask)
    assert counts.tolist() == [k] * len(pos)
    assert ids[0].tolist() == list(range(1, k + 1))
    assert shifts[0].tolist() == [[-1000000, 0, 0]] * k
    edges, offsets = api.knn_list_pbc(pos, k, cell=cell, pbc=mask)
    torch.testing.assert_close(edges[0], ids.flatten().long())
    torch.testing.assert_close(offsets, shifts.reshape(-1, 3).long())


@pytest.mark.parametrize("tensor_mask", [False, True])
def test_fp32_large_image_rank_prefix(knn_backend, tensor_mask):
    api, device = knn_backend
    pos = torch.tensor([[0, 0, 0], [524288, 0, 0]], dtype=torch.float32, device=device)
    cell = torch.eye(3, dtype=pos.dtype, device=device) / 64
    mask = torch.ones(3, dtype=torch.bool, device=device) if tensor_mask else True
    # In units of the cell each source has an integer coordinate. Enumerate
    # the nearest two shells in integer arithmetic before restoring windings.
    winding = [0, 2**25]
    expected = []
    for target in range(2):
        row = []
        for source, step in product(range(2), product(range(-1, 2), repeat=3)):
            if source == target and not any(step):
                continue
            shift = (step[0] + winding[source] - winding[target], *step[1:])
            row.append((sum(x * x for x in step), source, shift))
        expected.append(sorted(row)[:8])
    for k in (1, 3, 8):
        ids, shifts, counts = api.knn_matrix_pbc(pos, k, cell=cell, pbc=mask)
        assert counts.tolist() == [k, k]
        assert ids.tolist() == [[src for _, src, _ in row[:k]] for row in expected]
        assert shifts.tolist() == [[list(offset) for _, _, offset in row[:k]] for row in expected]
        edges, offsets = api.knn_list_pbc(pos, k, cell=cell, pbc=mask)
        torch.testing.assert_close(edges[0], ids.flatten().long())
        torch.testing.assert_close(offsets, shifts.reshape(-1, 3).long())
    unchecked = api.knn_matrix_pbc(pos, k, cell=cell, pbc=mask, validate=False)
    torch.testing.assert_close(unchecked, (ids, shifts, counts))


@pytest.mark.parametrize("length", [1e-150, 1e-110, 1e110, 1e150])
def test_cell_scale_preserves_self_image_order(knn_backend, length):
    api, device = knn_backend
    pos = torch.zeros(1, 3, dtype=torch.float64, device=device)
    cell = torch.eye(3, dtype=pos.dtype, device=device) * length
    edges, shifts = api.knn_list_pbc(pos, 1, cell=cell)
    assert edges.tolist() == [[0], [0]]
    assert shifts.tolist() == [[-1, 0, 0]]
    ids, offsets, counts = api.knn_matrix_pbc(pos, 6, cell=cell)
    assert not ids.any() and counts.tolist() == [6]
    assert offsets[0].tolist() == [[-1, 0, 0], [0, -1, 0], [0, 0, -1], [0, 0, 1], [0, 1, 0], [1, 0, 0]]


@pytest.mark.parametrize("length", [1e-151, 1e151])
def test_cell_scale_outside_distance_range(knn_backend, length):
    api, device = knn_backend
    pos = torch.zeros(1, 3, dtype=torch.float64, device=device)
    with pytest.raises(OverflowError, match="distance range"):
        api.knn_list_pbc(pos, 1, cell=torch.eye(3, dtype=pos.dtype, device=device) * length)


def test_interleaved_graphs_use_their_own_cell_scale(knn_backend):
    api, device = knn_backend
    lengths = torch.tensor([1e-110, 1.0, 1e110], dtype=torch.float64, device=device)
    cells = torch.eye(3, dtype=lengths.dtype, device=device) * lengths[:, None, None]
    pos = lengths.new_zeros(6, 3)
    pos[3:, 0] = lengths * 0.25
    batch = torch.arange(3, device=device).repeat(2)
    for mask in (True, torch.tensor([True, False, False], device=device)):
        ids, shifts, counts = api.knn_matrix_pbc(pos, 2, batch, cell=cells, pbc=mask)
        assert counts.tolist() == [2] * 6
        assert ids.tolist() == [[i, i] for i in (3, 4, 5, 0, 1, 2)]
        assert shifts[:, :, 0].tolist() == [[0, 1]] * 3 + [[0, -1]] * 3
        assert not shifts[:, :, 1:].any()


@pytest.mark.parametrize("large", [2e5, 1e9])
def test_large_k_mixed_cell_scales_match_individual_graphs(knn_backend, large):
    api, device = knn_backend
    pos = torch.zeros(3, 3, dtype=torch.float64, device=device)
    batch = torch.arange(3, device=device)
    cells = torch.eye(3, dtype=pos.dtype, device=device) * pos.new_tensor([1, large, large])[:, None, None]
    # The shared probe exceeds the small graph's int64 volume or int32 axis
    # range. Every individual graph has a small, valid neighborhood.
    k = 257
    ids, shifts, counts = api.knn_matrix_pbc(pos, k, batch, cell=cells)
    assert counts.tolist() == [k] * 3
    for graph in range(3):
        local, offsets, degree = api.knn_matrix_pbc(pos[graph : graph + 1], k, cell=cells[graph])
        torch.testing.assert_close(ids[graph], local[0] + graph)
        torch.testing.assert_close(shifts[graph], offsets[0])
        torch.testing.assert_close(counts[graph], degree[0])
    edges, offsets = api.knn_list_pbc(pos, k, batch, cell=cells)
    torch.testing.assert_close(edges[0], ids.flatten().long())
    torch.testing.assert_close(offsets, shifts.reshape(-1, 3).long())


@pytest.mark.parametrize("length", [1.0, 1.25e-12, 1e-110])
def test_rotated_partial_cell_scale_invariance(knn_backend, length):
    api, device = knn_backend
    pos = torch.zeros(1, 3, dtype=torch.float64, device=device)
    mask = torch.tensor([True, True, False], device=device)
    cell = pos.new_tensor([[1, 1, 0], [-1, 1, 0], [0, 0, 1]]) * length
    edges, offsets = api.knn_list_pbc(pos, 1, cell=cell, pbc=mask)
    assert edges.tolist() == [[0], [0]]
    assert offsets.tolist() == [[-1, 0, 0]]
    ids, shifts, counts = api.knn_matrix_pbc(pos, 4, cell=cell, pbc=mask)
    assert not ids.any() and counts.tolist() == [4]
    assert shifts[0].tolist() == [[-1, 0, 0], [0, -1, 0], [0, 1, 0], [1, 0, 0]]


@pytest.mark.parametrize("pbc_mode", ["full_multibin", "1d_boundary", "skew_nonpow2"])
def test_large_periodic_offset_preserves_prefix_order(knn_backend, pbc_mode):
    api, device = knn_backend
    base = float(3 * (1 << 44))
    if pbc_mode == "full_multibin":
        # Two neighbors round to exact zero in original-frame arithmetic while sitting
        # across a spatial-grid bin boundary farther away than the 2^-9 candidate.
        pos = torch.cat(
            (
                torch.tensor(
                    [
                        [-0.0025, 0.0, 0.0],
                        [base, 0.0, 0.0],
                        [base, 0.0, 0.0],
                        [-0.0025, 0.001953125, 0.0],
                    ],
                    dtype=torch.float64,
                ),
                torch.full((250, 3), -0.25, dtype=torch.float64),
            ),
            dim=0,
        ).to(device)
        cell = torch.eye(3, dtype=torch.float64, device=device)
        mask: bool | torch.Tensor = True
    elif pbc_mode == "1d_boundary":
        # Partial 1D PBC yields a tight initial probe where wrapped images cross the cell boundary.
        pos = torch.tensor(
            [
                [base + 0.5, 0.0, 0.0],
                [0.5 + 0.003, 0.0, 0.0],
                [0.5 + 0.003, 0.0, 0.0],
                [base + 0.5, 0.001953125, 0.0],
            ],
            dtype=torch.float64,
            device=device,
        )
        cell = torch.eye(3, dtype=torch.float64, device=device)
        mask = torch.tensor([True, False, False], device=device)
    else:
        cell = torch.tensor(
            [[1.1, 0.3, 0.0], [0.2, 0.9, 0.1], [0.0, 0.15, 1.3]],
            dtype=torch.float64,
            device=device,
        )
        p0 = float(1 << 42) * cell[0]
        filler = (torch.rand((250, 3), generator=torch.Generator().manual_seed(7), dtype=torch.float64) - 0.5).to(
            device
        ) @ cell
        pos = torch.cat(
            (
                torch.stack(
                    (
                        p0,
                        torch.tensor([1e-4, 0.0, 0.0], dtype=torch.float64, device=device),
                        torch.tensor([-1e-4, 0.0, 0.0], dtype=torch.float64, device=device),
                        p0 + torch.tensor([0.0, 0.001953125, 0.0], dtype=torch.float64, device=device),
                    )
                ),
                filler,
            ),
            dim=0,
        )
        mask = True

    e1, s1 = api.knn_list_pbc(pos, 1, cell=cell, pbc=mask)
    e2, s2 = api.knn_list_pbc(pos, 2, cell=cell, pbc=mask)
    n = len(pos)
    torch.testing.assert_close(e2[0].view(n, 2)[:, :1], e1[0].view(n, 1))
    torch.testing.assert_close(s2.view(n, 2, 3)[:, :1], s1.view(n, 1, 3))
    if pbc_mode in ("full_multibin", "1d_boundary"):
        m1 = e1[1] == 0
        m2 = e2[1] == 0
        assert e1[0, m1].tolist() == [1]
        assert e2[0, m2].tolist() == [1, 2]
        d2 = (pos[0] - pos[e2[0, m2]] + s2[m2].double() @ cell).square().sum(-1)
        assert d2.tolist() == [0.0, 0.0]


@pytest.mark.gpu
@pytest.mark.parametrize("backend_name", ["warp", "triton"])
def test_cuda_spatial_bins_large_periodic_offset_prefix(backend_name):
    if not torch.cuda.is_available() or importlib.util.find_spec(backend_name) is None:
        pytest.skip(f"CUDA and {backend_name} required")
    api = importlib.import_module(f"qqtools.plugins.qneighbor.cuda.{backend_name}")
    base = float(3 * (1 << 44))
    pos = torch.cat(
        (
            torch.tensor(
                [
                    [base + 0.5, 0.0, 0.0],
                    [0.5 + 0.003, 0.0, 0.0],
                    [0.5 + 0.003, 0.0, 0.0],
                    [base + 0.5, 0.001953125, 0.0],
                ],
                dtype=torch.float64,
            ),
            torch.full((2500, 3), -0.25, dtype=torch.float64),
        ),
        dim=0,
    ).cuda()
    cell = torch.eye(3, dtype=torch.float64, device="cuda")
    mask = torch.tensor([True, False, False], device="cuda")
    e1, s1 = api.knn_list_pbc(pos, 1, cell=cell, pbc=mask)
    e2, s2 = api.knn_list_pbc(pos, 2, cell=cell, pbc=mask)
    m1 = e1[1] == 0
    m2 = e2[1] == 0
    assert e1[0, m1].tolist() == [1]
    assert e2[0, m2].tolist() == [1, 2]
    d2 = (pos[0] - pos[e2[0, m2]] + s2[m2].double() @ cell).square().sum(-1)
    assert d2.tolist() == [0.0, 0.0]


@pytest.mark.parametrize(
    "cell_rows",
    [
        [[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.3, 0.2], [0.1, 1.0, 0.4], [0.5, -0.3, 1.0]],
    ],
)
def test_nonperiodic_translation_preserves_results(knn_backend, cell_rows):
    api, device = knn_backend
    cell = torch.tensor(cell_rows, dtype=torch.float64, device=device)
    mask = torch.tensor([True, True, False], device=device)
    ref_ids, ref_shifts, ref_counts = api.knn_matrix_pbc(
        torch.zeros((1, 3), dtype=torch.float64, device=device), 8, cell=cell, pbc=mask
    )
    for shift_mag in (1e6, 1e9, 1e12, -1e12):
        pos = shift_mag * cell[2:3]
        ids, shifts, counts = api.knn_matrix_pbc(pos, 8, cell=cell, pbc=mask)
        torch.testing.assert_close(ids, ref_ids)
        torch.testing.assert_close(shifts, ref_shifts)
        torch.testing.assert_close(counts, ref_counts)


def test_slab_translation_and_flat_sheet_large_inactive_axis(knn_backend):
    api, device = knn_backend
    g = torch.Generator().manual_seed(42)
    mask = torch.tensor([True, True, False], device=device)
    cell_slab = torch.tensor([[10.0, 2.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 20.0]], dtype=torch.float64, device=device)
    slab_base = (torch.rand((64, 3), generator=g, dtype=torch.float64) * torch.tensor([10.0, 10.0, 5.0])).to(device)
    slab_shifted = slab_base + torch.tensor([0.0, 0.0, 1e12], dtype=torch.float64, device=device)
    ref = api.knn_matrix_pbc(slab_base, 8, cell=cell_slab, pbc=mask)
    got = api.knn_matrix_pbc(slab_shifted, 8, cell=cell_slab, pbc=mask)
    torch.testing.assert_close(got, ref)

    # Zero span on the nonperiodic axis with a huge inactive cell height must not distort grid sizing.
    sheet = (torch.rand((64, 3), generator=g, dtype=torch.float64) * torch.tensor([10.0, 10.0, 0.0])).to(device)
    cell_small = torch.diag(torch.tensor([10.0, 10.0, 1.0], dtype=torch.float64, device=device))
    cell_huge = torch.diag(torch.tensor([10.0, 10.0, 1e12], dtype=torch.float64, device=device))
    torch.testing.assert_close(
        api.knn_matrix_pbc(sheet, 8, cell=cell_huge, pbc=mask),
        api.knn_matrix_pbc(sheet, 8, cell=cell_small, pbc=mask),
    )


def test_near_image_box_limit_survives_rounding_margin(knn_backend):
    api, device = knn_backend
    # Self-image radius is floor(32767 - 5e-11 + 1) = 32767 (65535 <= 65536 images).
    h = 1.0 / math.sqrt((32767.0 - 5e-11) ** 2 - 1.0)
    cell = torch.tensor([[1.0, 0.0, 0.0], [1.0, h, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64, device=device)
    pos = torch.zeros((1, 3), dtype=torch.float64, device=device)
    mask = torch.tensor([True, False, False], device=device)
    edges, offsets = api.knn_list_pbc(pos, 1, cell=cell, pbc=mask)
    assert edges.tolist() == [[0], [0]]
    assert offsets.tolist() == [[-1, 0, 0]]


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("warp") is None,
    reason="CUDA and Warp required",
)
def test_warp_grid_dims_and_translation_bounds_stay_tight():
    from qqtools.plugins.qneighbor.cuda._knn_pbc import _batched_inv3, _build_prepared
    from qqtools.plugins.qneighbor.cuda.warp import knn_matrix_pbc
    from qqtools.plugins.qneighbor.cuda.warp._pbc_knn import _compute_grid_dims

    # Thin positive FP32 nonperiodic spans must not underflow volume to [33, 33, 33].
    n = 4096
    extent = torch.tensor([[1.0, 1e-25, 1e-25]], dtype=torch.float32, device="cuda")
    heights = torch.ones((1, 3), dtype=torch.float32, device="cuda")
    active = torch.ones((1, 3), dtype=torch.bool, device="cuda")
    occupied = torch.tensor([n], dtype=torch.long, device="cuda")
    dims = _compute_grid_dims(extent, heights, active, occupied)
    assert dims.tolist() == [[33, 1, 1]]

    # Execute end-to-end on the thin FP32 configuration.
    pos = torch.zeros((n, 3), dtype=torch.float32, device="cuda")
    pos[:, 0] = torch.arange(n, dtype=torch.float32, device="cuda") / n
    pos[-1, 1:] = 1e-25
    cell = torch.eye(3, dtype=torch.float32, device="cuda")
    mask = torch.tensor([True, False, False], device="cuda")
    ids, shifts, counts = knn_matrix_pbc(pos, 2, cell=cell, pbc=mask)
    assert counts.tolist() == [2] * n
    assert ids[0].tolist() == [1, n - 1]
    assert shifts[0].tolist() == [[0, 0, 0], [1, 0, 0]]

    # Deterministic check against the nonperiodic translation latency cliff:
    # translated single-atom bounds on rotated and triclinic cells stay at O(eps * cell).
    for cell_rows in (
        [[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.3, 0.2], [0.1, 1.0, 0.4], [0.5, -0.3, 1.0]],
    ):
        c64 = torch.tensor([cell_rows], dtype=torch.float64, device="cuda")
        inv, _ = _batched_inv3(c64)
        inv_norms = inv.norm(dim=1)
        h64 = 1.0 / inv_norms
        p_pos = 1e12 * c64[0, 2:3]
        p_batch = torch.zeros(1, dtype=torch.long, device="cuda")
        p_masks = torch.tensor([[True, True, False]], device="cuda")
        p_occ = torch.tensor([1], dtype=torch.long, device="cuda")
        frac = torch.einsum("ni,nij->nj", p_pos, inv[p_batch])
        prep = _build_prepared(
            torch.float64, p_pos, p_batch, c64, inv, p_masks, p_occ, inv_norms, h64, frac, False, False, False, False
        )
        assert float(prep.bounds.plane_abs.max()) < 1e-12
        assert float(prep.bounds.box_abs.max()) < 1e-12


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("warp") is None,
    reason="CUDA and Warp required",
)
def test_warp_multi_bin_near_image_box_limit():
    from qqtools.plugins.qneighbor.cuda.warp import knn_matrix_pbc
    from qqtools.plugins.qneighbor.cuda.warp._pbc_knn import _compute_grid_dims

    # Thin positive nonperiodic y span must water-fill instead of over-binning a short skewed x axis.
    dims = _compute_grid_dims(
        torch.tensor([[1.0, 1e-25, 2.0]], dtype=torch.float64, device="cuda"),
        torch.tensor([[1.0 / 30000.0, 1.0, 1.0]], dtype=torch.float64, device="cuda"),
        torch.ones((1, 3), dtype=torch.bool, device="cuda"),
        torch.tensor([8192], dtype=torch.long, device="cuda"),
    )
    assert dims.tolist() == [[1, 1, 41]]

    pbc = torch.tensor([True, False, False], device="cuda")
    cell_thin = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 1.0 / 30000.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
        device="cuda",
    )
    pos_thin = torch.empty((2048, 3), dtype=torch.float64, device="cuda")
    pos_thin[0] = 0.0
    pos_thin[1:, 0] = 0.25
    pos_thin[1:, 1] = 1e-25
    pos_thin[1:, 2] = torch.linspace(2.0, 2.5, 2047, dtype=torch.float64, device="cuda")
    ids, shifts, counts = knn_matrix_pbc(pos_thin, 1, cell=cell_thin, pbc=pbc)
    assert counts[0].item() == 1
    assert ids[0].tolist() == [0]
    assert shifts[0].tolist() == [[-1, 0, 0]]

    # Genuine multi-bin skewed 1D PBC (dims=[41, 1, 1], > 577k rings) must converge via dynamic max_rings.
    n = 8192
    cell_multi = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 1.0 / 32000.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
        device="cuda",
    )
    pos_multi = torch.zeros((n, 3), dtype=torch.float64, device="cuda")
    pos_multi[1:, 0] = torch.linspace(0.44, 0.54, n - 1, dtype=torch.float64, device="cuda")
    ids_m, shifts_m, counts_m = knn_matrix_pbc(pos_multi, 1, cell=cell_multi, pbc=pbc)
    assert counts_m[0].item() == 1
    assert ids_m[0].tolist() == [1]
    assert shifts_m[0].tolist() == [[0, 0, 0]]

    # Skewed FP32 cell inside `_fp32_safe` near the image-box limit whose `plane_rel * rad`
    # pushes convergence > 100 images past `_MAX_IMAGES // 2`.
    cell_fp32 = torch.tensor(
        [[3275.0 / 256.0, 3275.0 / 256.0, 0.0], [3275.0 / 256.0, 3277.0 / 256.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device="cuda",
    )
    pos_fp32 = torch.zeros((1, 3), dtype=torch.float32, device="cuda")
    ids_f, shifts_f, counts_f = knn_matrix_pbc(pos_fp32, 20, cell=cell_fp32, pbc=pbc)
    assert counts_f.tolist() == [20]
    assert ids_f[0].tolist() == [0] * 20
    expected_shifts = [[s, 0, 0] for r in range(1, 11) for s in (-r, r)]
    assert shifts_f[0].tolist() == expected_shifts


def test_periodic_error_bounds_decouple_axes_and_scale():
    from qqtools.plugins.qneighbor._knn_pbc import _U64, periodic_error_bounds

    # Rotated 2D cell: large nonperiodic z coordinate must not leak into periodic x/y plane bounds.
    cell = torch.tensor([[[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], dtype=torch.float64)
    inv = torch.linalg.inv(cell)
    inv_norms = inv.norm(dim=1)
    heights = 1.0 / inv_norms
    masks = torch.tensor([[True, True, False]])
    zeros = torch.zeros((1, 3), dtype=torch.float64)
    bounds = periodic_error_bounds(
        cells_f64=cell,
        inv=inv,
        inv_norms=inv_norms,
        heights_f64=heights,
        masks=masks,
        base_shift_bound=torch.ones((1, 3), dtype=torch.float64),
        max_winding=zeros,
        max_wrapped=torch.tensor([[0.0, 0.0, 1e9]], dtype=torch.float64),
        frac_abs_max=torch.tensor([[0.5, 0.5, 1e9]], dtype=torch.float64),
        anchor_span=zeros,
        is_wrapped_modified=torch.zeros((1, 3), dtype=torch.bool),
        frac_overshoot=zeros,
        unit_roundoff=_U64,
    )
    assert float(bounds.plane_abs[0, 0]) < 1e-12
    assert float(bounds.plane_abs[0, 1]) < 1e-12
    assert float(bounds.wrap_abs[0, 2]) == 0.0

    # Large winding along x only widens x bounds and leaves y/z tight.
    eye = torch.eye(3, dtype=torch.float64)[None]
    w_big = torch.tensor([[float(3 * (1 << 44)), 0.0, 0.0]], dtype=torch.float64)
    bounds_w = periodic_error_bounds(
        cells_f64=eye,
        inv=eye,
        inv_norms=torch.ones((1, 3), dtype=torch.float64),
        heights_f64=torch.ones((1, 3), dtype=torch.float64),
        masks=torch.ones((1, 3), dtype=torch.bool),
        base_shift_bound=2.0 * w_big + 1.0,
        max_winding=w_big,
        max_wrapped=torch.full((1, 3), 0.5, dtype=torch.float64),
        frac_abs_max=torch.ones((1, 3), dtype=torch.float64),
        anchor_span=zeros,
        is_wrapped_modified=torch.tensor([[True, False, False]]),
        frac_overshoot=zeros,
        unit_roundoff=_U64,
    )
    assert float(bounds_w.plane_abs[0, 0]) > 0.004
    assert float(bounds_w.plane_abs[0, 1]) < 1e-12
    assert float(bounds_w.plane_abs[0, 2]) < 1e-12


def test_cpu_large_periodic_offset_and_nonperiodic_translation():
    from qqtools.plugins.qneighbor import cpu

    base = float(3 * (1 << 44))
    pos = torch.tensor(
        [
            [-0.0025, 0.0, 0.0],
            [base, 0.0, 0.0],
            [base, 0.0, 0.0],
            [-0.0025, 0.001953125, 0.0],
        ],
        dtype=torch.float64,
    )
    cell = torch.eye(3, dtype=torch.float64)
    e1, s1 = cpu.knn_list_pbc(pos, 1, cell=cell)
    e2, s2 = cpu.knn_list_pbc(pos, 2, cell=cell)
    assert e1[0, e1[1] == 0].tolist() == [1]
    assert e2[0, e2[1] == 0].tolist() == [1, 2]
    assert (pos[0] - pos[e2[0, e2[1] == 0]] + s2[e2[1] == 0].double() @ cell).square().sum(-1).tolist() == [0.0, 0.0]

    rot = torch.tensor([[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    mask = torch.tensor([True, True, False])
    ref = cpu.knn_matrix_pbc(torch.zeros((1, 3), dtype=torch.float64), 4, cell=rot, pbc=mask)
    shifted = cpu.knn_matrix_pbc(torch.tensor([[0.0, 0.0, 1e12]], dtype=torch.float64), 4, cell=rot, pbc=mask)
    torch.testing.assert_close(shifted, ref)


def test_cpu_pbc_ignores_non_cpu_default_device():
    from qqtools.plugins.qneighbor import cpu

    pos = torch.zeros((1, 3), dtype=torch.float32)
    cell = torch.eye(3, dtype=torch.float32)
    with torch.device("meta"):
        edges, offsets = cpu.knn_list_pbc(pos, 1, cell=cell)
    assert edges.device.type == "cpu" and offsets.device.type == "cpu"
    assert edges.tolist() == [[0], [0]]
    assert offsets.tolist() == [[-1, 0, 0]]


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
    reason="CUDA and Triton required",
)
@pytest.mark.parametrize("cap", [32, 257])
def test_triton_periodic_translated_fp32_matches_origin_bounded_and_whole(cap):
    from qqtools.plugins.qneighbor.cuda.triton import neighbor_list_pbc

    cell = torch.eye(3, device="cuda", dtype=torch.float32)
    origin = torch.zeros((1, 3), device="cuda", dtype=torch.float32)
    translated = torch.full((1, 3), float(2**24), device="cuda", dtype=torch.float32)
    expected = neighbor_list_pbc(origin, 0.5, max_neighbors=cap, cell=cell, pbc=True)
    actual = neighbor_list_pbc(translated, 0.5, max_neighbors=cap, cell=cell, pbc=True)
    assert expected[0].shape == (2, 0) and expected[1].shape == (0, 3)
    assert actual[0].shape == (2, 0) and actual[1].shape == (0, 3)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
    reason="CUDA and Triton required",
)
def test_triton_periodic_spatial_bins_translated_fp64_preserves_nonempty_neighbors():
    from qqtools.plugins.qneighbor.cuda.triton import neighbor_list_pbc

    base = float(2**52)
    cell = torch.diag(torch.tensor([3.375, 1.0, 1.0], dtype=torch.float64, device="cuda"))
    pbc = torch.tensor([True, False, False], device="cuda")
    pos = torch.empty((2051, 3), dtype=torch.float64, device="cuda")
    pos[0] = torch.tensor([base + 2.0, 0.0, 0.0], dtype=torch.float64, device="cuda")
    pos[1] = torch.tensor([base + 6.0, 0.0, 0.0], dtype=torch.float64, device="cuda")
    pos[2:] = torch.tensor([base, 1e6, 0.0], dtype=torch.float64, device="cuda")

    edges, offsets = neighbor_list_pbc(pos, 0.7, max_neighbors=32, cell=cell, pbc=pbc)
    pair_0 = (edges[0] == 1) & (edges[1] == 0)
    pair_1 = (edges[0] == 0) & (edges[1] == 1)
    assert int(pair_0.sum()) == 1 and offsets[pair_0][0].tolist() == [1, 0, 0]
    assert int(pair_1.sum()) == 1 and offsets[pair_1][0].tolist() == [-1, 0, 0]


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
    reason="CUDA and Triton required",
)
@pytest.mark.parametrize("cap", [32, 257, 2049])
def test_triton_periodic_radius_bounds_stay_within_image_budget(cap):
    from qqtools.plugins.qneighbor.cuda.triton import neighbor_list_pbc

    pos = torch.zeros((1, 3), dtype=torch.float32, device="cuda")
    pbc_x = torch.tensor([True, False, False], device="cuda")
    eye = torch.eye(3, dtype=torch.float32, device="cuda")
    skew = torch.tensor(
        [[1.0, 1.0, 0.0], [1.0, 1.0 + 2.0**-19, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device="cuda",
    )

    edges_eye, offsets_eye = neighbor_list_pbc(pos, 32767.9921875, max_neighbors=cap, cell=eye, pbc=pbc_x)
    assert edges_eye.shape == (2, cap) and offsets_eye.shape == (cap, 3)

    edges_skew, offsets_skew = neighbor_list_pbc(pos, 0.04, max_neighbors=cap, cell=skew, pbc=pbc_x)
    assert edges_skew.shape == (2, 0) and offsets_skew.shape == (0, 3)

    # Extreme FP32 skew (base ~38k, padded ~2.47M) must succeed via the chunked GPU fallback.
    d = 2.0**-13
    skew_extreme = torch.tensor(
        [[1.0, 1.0 + d, 0.0], [1.0 - d, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device="cuda",
    )
    edges_ext, offsets_ext = neighbor_list_pbc(pos, 0.0002, max_neighbors=cap, cell=skew_extreme, pbc=pbc_x)
    assert edges_ext.shape == (2, 0) and offsets_ext.shape == (0, 3)

    # Atom far along an original inactive cell vector keeps small periodic fractional span.
    skew_inactive = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device="cuda"
    )
    pos_inactive = torch.tensor(
        [[0.0, 0.0, 0.0], [0.125, 0.0, 0.0], [70000.0, 70000.0, 0.0]], dtype=torch.float32, device="cuda"
    )
    edges_in, offsets_in = neighbor_list_pbc(pos_inactive, 0.25, max_neighbors=cap, cell=skew_inactive, pbc=pbc_x)
    assert edges_in.tolist() == [[1, 0], [0, 1]]
    assert offsets_in.tolist() == [[0, 0, 0], [0, 0, 0]]

    with pytest.raises(ValueError, match="image tile budget"):
        neighbor_list_pbc(pos, 32768.5, max_neighbors=cap, cell=eye, pbc=pbc_x)

    # Genuinely 2D skewed FP32 cell where base_atom_max <= 65536 (~56k) but padded_atom_max > 1,048,576 (~1.39M)
    # plus FP64 cancellation-sensitive FMA cutoff membership under large cap (chunked fallback).
    if cap == 32:
        pbc_xy = torch.tensor([True, True, False], device="cuda")
        d2 = 2.0**-11
        skew_2d = torch.tensor(
            [[1.0, 1.0 + d2, 0.0], [1.0 - d2, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device="cuda",
        )
        edges_2d, offsets_2d = neighbor_list_pbc(pos, 2e-5, max_neighbors=cap, cell=skew_2d, pbc=pbc_xy)
        assert edges_2d.shape[0] == 2 and offsets_2d.shape == (edges_2d.shape[1], 3)

        df = 2.0**-52
        cell_fma = torch.tensor(
            [[1.0, 0.0, 0.0], [1.0 + df, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=torch.float64,
            device="cuda",
        )
        pos_fma = torch.tensor([[0.0, 0.0, 0.0], [3.0 * df, 3.0, 0.0]], dtype=torch.float64, device="cuda")
        edges_fma, offsets_fma = neighbor_list_pbc(pos_fma, 1e-17, max_neighbors=65537, cell=cell_fma, pbc=pbc_xy)
        assert edges_fma.tolist() == [[1, 0], [0, 1]]
        assert offsets_fma.tolist() == [[-3, 3, 0], [3, -3, 0]]

        # Padded width overflowing int32 must fail explicitly rather than running with sentinel low=0.
        d_ovf = 2.0**-19
        cell_ovf = (
            torch.tensor([[1.0, 1.0 + d_ovf, 0.0], [1.0 - d_ovf, 1.0, 0.0], [0.0, 0.0, 1.0]], device="cuda") * 2.0**27
        )
        pos_ovf = torch.stack([cell_ovf[0] * 0.0, cell_ovf[0]])
        with pytest.raises(ValueError, match="image tile budget"):
            neighbor_list_pbc(pos_ovf, 4.0, max_neighbors=32, cell=cell_ovf, pbc=pbc_x)
