"""Independent brute-force oracle verification for uncapped radius search."""

from __future__ import annotations

import importlib
import importlib.util
from collections import Counter
from itertools import product

import numpy as np
import pytest
import torch

from qqtools.plugins.qneighbor._boundary import cutoff_squared_scalar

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


def _available_backends() -> list[tuple[str, str]]:
    found = [("cpu", "cpu")]
    if torch.cuda.is_available():
        for backend in ("warp", "triton"):
            if importlib.util.find_spec(backend) is not None:
                found.append((f"cuda.{backend}", "cuda"))
    return found


def _csr_to_coo(row_ptr: torch.Tensor, edge_src: torch.Tensor) -> torch.Tensor:
    n = row_ptr.shape[0] - 1
    dst = torch.repeat_interleave(
        torch.arange(n, device=row_ptr.device, dtype=torch.long),
        row_ptr[1:] - row_ptr[:-1],
    )
    return torch.stack((edge_src, dst))


def _row_multisets_from_coo(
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


def _row_multisets_from_csr(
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


def _oracle_obc(pos: torch.Tensor, batch: torch.Tensor | None, cutoff: float) -> list[Counter[tuple[int, ...]]]:
    pts = pos.detach().double().cpu().numpy()
    n = len(pts)
    ids = np.zeros(n, dtype=np.int64) if batch is None else batch.detach().cpu().numpy()
    cutoff2 = cutoff_squared_scalar(cutoff, torch.float64)
    rows: list[Counter[tuple[int, ...]]] = [Counter() for _ in range(n)]
    for target in range(n):
        g = ids[target]
        for source in range(n):
            if source == target or ids[source] != g:
                continue
            delta = pts[target] - pts[source]
            d2 = float(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
            if d2 < cutoff2:
                rows[target][(source,)] += 1
    return rows


def _oracle_pbc(
    pos: torch.Tensor,
    batch: torch.Tensor | None,
    cell: torch.Tensor | None,
    pbc: torch.Tensor | bool,
    cutoff: float,
) -> list[Counter[tuple[int, ...]]]:
    """Independent reciprocal-face lattice shell oracle in float64."""
    pts = pos.detach().double().cpu().numpy()
    n = len(pts)
    ids = np.zeros(n, dtype=np.int64) if batch is None else batch.detach().cpu().numpy()
    if isinstance(pbc, bool):
        masks = np.full((1, 3), pbc, dtype=bool)
    else:
        masks = pbc.detach().bool().cpu().numpy().reshape(-1, 3)
    cells = None if cell is None else cell.detach().double().cpu().numpy().reshape(-1, 3, 3)
    cutoff2 = cutoff_squared_scalar(cutoff, torch.float64)
    rows: list[Counter[tuple[int, ...]]] = [Counter() for _ in range(n)]
    if n == 0:
        return rows

    for g in np.unique(ids):
        idx = np.flatnonzero(ids == g)
        flags = masks[0 if len(masks) == 1 else g]
        if not np.any(flags):
            for t_local in idx:
                for s_local in idx:
                    if s_local == t_local:
                        continue
                    delta = pts[t_local] - pts[s_local]
                    d2 = float(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
                    if d2 < cutoff2:
                        rows[int(t_local)][(int(s_local), 0, 0, 0)] += 1
            continue
        lattice = cells[0 if len(cells) == 1 else g]
        inv = np.linalg.inv(lattice)
        g_pts = pts[idx]
        pos_lo = g_pts.min(axis=0)
        pos_hi = g_pts.max(axis=0)
        anchor = np.maximum(pos_lo, 0.0) + np.minimum(pos_hi, 0.0)
        anchored = g_pts - anchor
        winding = np.where(flags, np.floor(anchored @ inv), 0).astype(np.int64)
        eps = np.finfo(float).eps
        c_abs = np.abs(lattice)
        b_abs = np.abs(inv)
        inv_norms = np.linalg.norm(inv, axis=0)
        max_w = np.where(flags, np.abs(winding).max(axis=0), 0.0)
        anchor_err = np.where(anchor != 0.0, 2.0 * eps * np.maximum(pos_hi - pos_lo, 0.0), 0.0)
        plane_pad_frac = 8.0 * eps * (max_w @ (c_abs @ b_abs)) + (anchor_err @ b_abs) + 16.0 * eps * cutoff * inv_norms
        extent = np.where(flags, np.ceil(cutoff * inv_norms + plane_pad_frac) + 1, 0).astype(np.int64)
        axis_lens = [2 * int(e) + 1 if flag else 1 for e, flag in zip(extent, flags)]
        if max(axis_lens) > 16_777_216 or int(np.prod(axis_lens, dtype=object)) > 16_777_216:
            raise ValueError("Oracle periodic image range exceeds supported image budget")
        ranges = [range(-int(e), int(e) + 1) if flag else (0,) for e, flag in zip(extent, flags)]
        for t_i, t_global in enumerate(idx):
            for s_i, s_global in enumerate(idx):
                base_orig = g_pts[t_i] - g_pts[s_i]
                for img in product(*ranges):
                    shift = (
                        int(img[0] + winding[s_i, 0] - winding[t_i, 0]),
                        int(img[1] + winding[s_i, 1] - winding[t_i, 1]),
                        int(img[2] + winding[s_i, 2] - winding[t_i, 2]),
                    )
                    if s_global == t_global and shift == (0, 0, 0):
                        continue
                    delta = base_orig + np.asarray(shift, dtype=np.float64) @ lattice
                    d2 = float(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
                    if d2 < cutoff2:
                        rows[int(t_global)][(int(s_global), shift[0], shift[1], shift[2])] += 1
    return rows


def _assert_obc_matches_oracle(backend, pos, batch, cutoff):
    expected = _oracle_obc(pos, batch, cutoff)
    ptr, src = backend.neighbor_csr_obc(pos, cutoff, batch, max_neighbors=None)
    edges = backend.neighbor_list_obc(pos, cutoff, batch, max_neighbors=None)
    assert ptr.shape == (len(pos) + 1,) and ptr.dtype == torch.long and ptr.device == pos.device
    assert src.dtype == torch.long and src.device == pos.device
    assert torch.equal(_csr_to_coo(ptr, src), edges)
    assert _row_multisets_from_csr(ptr, src) == expected
    assert _row_multisets_from_coo(edges, len(pos)) == expected


def _assert_pbc_matches_oracle(backend, pos, batch, cell, pbc, cutoff):
    expected = _oracle_pbc(pos, batch, cell, pbc, cutoff)
    ptr, src, off = backend.neighbor_csr_pbc(pos, cutoff, batch, max_neighbors=None, cell=cell, pbc=pbc)
    edges, edge_off = backend.neighbor_list_pbc(pos, cutoff, batch, max_neighbors=None, cell=cell, pbc=pbc)
    assert ptr.shape == (len(pos) + 1,) and ptr.dtype == torch.long and ptr.device == pos.device
    assert src.dtype == torch.long and off.dtype == torch.long
    assert torch.equal(_csr_to_coo(ptr, src), edges)
    assert torch.equal(off, edge_off)
    assert _row_multisets_from_csr(ptr, src, off) == expected
    assert _row_multisets_from_coo(edges, len(pos), edge_off) == expected


@pytest.mark.parametrize("namespace,device", _BACKENDS)
@pytest.mark.parametrize("n", [0, 1, 12, 48, 64, 65, 96])
def test_uncapped_obc_small_and_large_match_oracle(namespace, device, n):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    g = torch.Generator().manual_seed(101 + n)
    pos = (torch.randn((n, 3), generator=g, dtype=torch.float64) * 1.1).to(device)
    _assert_obc_matches_oracle(backend, pos, None, 2.5)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
def test_uncapped_obc_coincident_collapsed_and_isolated(namespace, device):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    # 50 coincident atoms (degree 49 > 32), plus 2 isolated atoms and 1 strict-cutoff atom.
    coincident = torch.zeros((50, 3), dtype=torch.float64, device=device)
    extras = torch.tensor([[1.0, 0.0, 0.0], [100.0, 0.0, 0.0], [-50.0, 0.0, 0.0]], dtype=torch.float64, device=device)
    pos = torch.cat((coincident, extras), dim=0)
    _assert_obc_matches_oracle(backend, pos, None, 1.0)

    # Collapsed/anisotropic line along X axis with > 64 points (cKDTree path).
    line = torch.zeros((72, 3), dtype=torch.float64, device=device)
    line[:, 0] = torch.linspace(0.0, 5.0, 72, dtype=torch.float64, device=device)
    _assert_obc_matches_oracle(backend, line, None, 3.0)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
def test_uncapped_obc_strict_cutoff_and_batches(namespace, device):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64, device=device)
    assert backend.neighbor_list_obc(pos, 1.0, max_neighbors=None).shape == (2, 0)
    assert backend.neighbor_list_obc(pos, float(np.nextafter(1.0, 2.0)), max_neighbors=None).shape == (2, 2)

    # Interleaved and non-contiguous nonnegative batch IDs.
    g = torch.Generator().manual_seed(202)
    pos_b = (torch.randn((80, 3), generator=g, dtype=torch.float64) * 1.4).to(device)
    batch_interleaved = torch.tensor(([7, 2, 7, 9] * 20), dtype=torch.long, device=device)
    batch_grouped = torch.tensor(([2] * 25 + [9] * 30 + [15] * 25), dtype=torch.long, device=device)
    _assert_obc_matches_oracle(backend, pos_b, batch_interleaved, 2.8)
    _assert_obc_matches_oracle(backend, pos_b, batch_grouped, 2.8)

    # N > 0, E = 0.
    far = torch.tensor([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]], dtype=torch.float64, device=device)
    ptr0, src0 = backend.neighbor_csr_obc(far, 1.0, max_neighbors=None)
    assert ptr0.tolist() == [0, 0, 0] and src0.shape == (0,)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
def test_uncapped_pbc_repeated_images_skewed_and_self_images(namespace, device):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    # Single atom in unit cube with cutoff 2.5 -> 56 nonzero-offset self images (> 32).
    pos_one = torch.zeros((1, 3), dtype=torch.float64, device=device)
    cell_one = torch.eye(3, dtype=torch.float64, device=device)
    _assert_pbc_matches_oracle(backend, pos_one, None, cell_one, True, 2.5)
    ptr, _, _ = backend.neighbor_csr_pbc(pos_one, 2.5, max_neighbors=None, cell=cell_one, pbc=True)
    assert int(ptr[-1]) > 32

    # Strongly skewed cell with unwrapped coordinates and cutoff exceeding cell lengths.
    g = torch.Generator().manual_seed(303)
    cell_skew = torch.tensor(
        [[2.2, 0.0, 0.0], [1.4, 1.9, 0.0], [-0.7, 0.8, 2.5]],
        dtype=torch.float64,
        device=device,
    )
    frac = torch.rand((8, 3), generator=g, dtype=torch.float64).to(device)
    winding = torch.randint(-3, 4, (8, 3), generator=g).to(device)
    pos_skew = (frac + winding.double()) @ cell_skew
    _assert_pbc_matches_oracle(backend, pos_skew, None, cell_skew, True, 3.8)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
def test_uncapped_pbc_partial_mixed_batches_and_empty(namespace, device):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    g = torch.Generator().manual_seed(404)
    cells = torch.tensor(
        [
            [[3.0, 0.5, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
            [[2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 2.5]],
            [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        ],
        dtype=torch.float64,
        device=device,
    )
    flags = torch.tensor(
        [
            [True, False, False],
            [True, True, False],
            [False, False, False],
            [True, True, True],
        ],
        device=device,
    )
    batch = torch.tensor([3, 0, 1, 2, 3, 1, 0, 2, 3, 0, 1, 3], dtype=torch.long, device=device)
    pos = (torch.randn((len(batch), 3), generator=g, dtype=torch.float64) * 1.5).to(device)
    _assert_pbc_matches_oracle(backend, pos, batch, cells, flags, 3.2)

    # Empty PBC input.
    empty = torch.empty((0, 3), dtype=torch.float64, device=device)
    _assert_pbc_matches_oracle(backend, empty, None, cells[0], True, 2.0)

    # Strict cutoff in PBC.
    pair = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64, device=device)
    big_cell = torch.eye(3, dtype=torch.float64, device=device) * 20.0
    assert backend.neighbor_list_pbc(pair, 1.0, max_neighbors=None, cell=big_cell, pbc=True)[0].shape == (2, 0)
    assert backend.neighbor_list_pbc(pair, float(np.nextafter(1.0, 2.0)), max_neighbors=None, cell=big_cell, pbc=True)[
        0
    ].shape == (2, 2)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
def test_uncapped_determinism(namespace, device):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    g = torch.Generator().manual_seed(505)
    pos = (torch.randn((40, 3), generator=g, dtype=torch.float64) * 1.2).to(device)
    cell = torch.eye(3, dtype=torch.float64, device=device) * 4.0

    r1 = backend.neighbor_csr_obc(pos, 2.5, max_neighbors=None)
    r2 = backend.neighbor_csr_obc(pos, 2.5, max_neighbors=None)
    assert torch.equal(r1[0], r2[0]) and torch.equal(r1[1], r2[1])

    p1 = backend.neighbor_csr_pbc(pos, 2.8, max_neighbors=None, cell=cell, pbc=True)
    p2 = backend.neighbor_csr_pbc(pos, 2.8, max_neighbors=None, cell=cell, pbc=True)
    assert torch.equal(p1[0], p2[0]) and torch.equal(p1[1], p2[1]) and torch.equal(p1[2], p2[2])


def _assert_well_margined_obc(pos: torch.Tensor, batch: torch.Tensor | None, cutoff: float, margin: float = 1e-3):
    pts = pos.detach().double().cpu().numpy()
    ids = np.zeros(len(pts), dtype=np.int64) if batch is None else batch.detach().cpu().numpy()
    for t in range(len(pts)):
        for s in range(len(pts)):
            if s != t and ids[s] == ids[t]:
                d = float(np.linalg.norm(pts[t] - pts[s]))
                assert abs(d - cutoff) > margin, f"pair ({s},{t}) too close to cutoff: d={d}, cutoff={cutoff}"


def test_cross_backend_parity_obc_and_pbc():
    backends = _available_backends()
    assert len(backends) >= 1
    mods = [(ns, dev, importlib.import_module(f"qqtools.plugins.qneighbor.{ns}")) for ns, dev in backends]
    g = torch.Generator().manual_seed(707)

    # 1. OBC fixtures: coincident (>32), collapsed/anisotropic axis, isolated targets, interleaved batches.
    coincident = torch.zeros((44, 3), dtype=torch.float64)
    extras = torch.tensor([[100.0, 0.0, 0.0], [-50.0, 0.0, 0.0]], dtype=torch.float64)
    pos_coin = torch.cat((coincident, extras), dim=0)
    _assert_well_margined_obc(pos_coin, None, 1.0)

    line = torch.zeros((72, 3), dtype=torch.float64)
    line[:, 0] = torch.arange(72, dtype=torch.float64) * 0.1
    _assert_well_margined_obc(line, None, 3.55)

    pos_inter = (torch.randn((60, 3), generator=g, dtype=torch.float64) * 1.1).contiguous()
    batch_inter = torch.tensor([2, 0, 1, 2, 1, 0] * 10, dtype=torch.long)
    # Use a well-margined cutoff against exact float64 distances.
    cutoff_inter = 2.35
    pts = pos_inter.numpy()
    bids = batch_inter.numpy()
    for t in range(len(pts)):
        for s in range(len(pts)):
            if s != t and bids[s] == bids[t]:
                if abs(float(np.linalg.norm(pts[t] - pts[s])) - cutoff_inter) <= 1e-3:
                    cutoff_inter += 0.01

    obc_fixtures = [
        ("coincident", pos_coin, None, 1.0),
        ("collapsed_line", line, None, 3.55),
        ("interleaved", pos_inter, batch_inter, cutoff_inter),
        ("large_translation", pos_coin + torch.tensor([1e5, -2e5, 3e5], dtype=torch.float64), None, 1.0),
    ]
    for label, pos, batch, cutoff in obc_fixtures:
        expected = _oracle_obc(pos, batch, cutoff)
        ref_rows = None
        for ns, dev, mod in mods:
            p_d = pos.to(device=dev)
            b_d = None if batch is None else batch.to(device=dev)
            ptr, src = mod.neighbor_csr_obc(p_d, cutoff, b_d, max_neighbors=None)
            edges = mod.neighbor_list_obc(p_d, cutoff, b_d, max_neighbors=None)
            assert torch.equal(_csr_to_coo(ptr, src), edges), f"{ns} OBC COO!=CSR on {label}"
            rows = _row_multisets_from_csr(ptr, src)
            assert rows == expected, f"{ns} OBC != oracle on {label}"
            if ref_rows is None:
                ref_rows = rows
            else:
                assert rows == ref_rows, f"{ns} OBC != ref on {label}"

    # 2. PBC fixtures: nonzero self-images (>32), large rigid translation, skewed cell, partial PBC, interleaved batches.
    pos_one = torch.zeros((1, 3), dtype=torch.float64)
    cell_one = torch.eye(3, dtype=torch.float64)
    pos_one_shifted = pos_one + torch.tensor([1e6, -1e6, 5e5], dtype=torch.float64)

    cell_skew = torch.tensor(
        [[2.2, 0.0, 0.0], [1.4, 1.9, 0.0], [-0.7, 0.8, 2.5]],
        dtype=torch.float64,
    )
    frac = torch.rand((10, 3), generator=g, dtype=torch.float64)
    winding = torch.randint(-3, 4, (10, 3), generator=g)
    pos_skew = (frac + winding.double()) @ cell_skew

    cells_mix = torch.tensor(
        [
            [[3.0, 0.5, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
            [[2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 2.5]],
            [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        ],
        dtype=torch.float64,
    )
    flags_mix = torch.tensor([[True, False, False], [True, True, False], [False, False, False], [True, True, True]])
    batch_mix = torch.tensor([3, 0, 1, 2, 3, 1, 0, 2, 3, 0, 1, 3], dtype=torch.long)
    pos_mix = (torch.randn((len(batch_mix), 3), generator=g, dtype=torch.float64) * 1.4).contiguous()

    pbc_fixtures = [
        ("self_images", pos_one, None, cell_one, True, 2.55),
        ("large_translation_pbc", pos_one_shifted, None, cell_one, True, 2.55),
        ("skewed_cell", pos_skew, None, cell_skew, True, 3.85),
        ("partial_mixed_interleaved", pos_mix, batch_mix, cells_mix, flags_mix, 3.25),
    ]
    for label, pos, batch, cell, pbc, cutoff in pbc_fixtures:
        expected = _oracle_pbc(pos, batch, cell, pbc, cutoff)
        ref_rows = None
        for ns, dev, mod in mods:
            p_d = pos.to(device=dev)
            b_d = None if batch is None else batch.to(device=dev)
            c_d = cell.to(device=dev)
            f_d = pbc if isinstance(pbc, bool) else pbc.to(device=dev)
            ptr, src, off = mod.neighbor_csr_pbc(p_d, cutoff, b_d, max_neighbors=None, cell=c_d, pbc=f_d)
            edges, edge_off = mod.neighbor_list_pbc(p_d, cutoff, b_d, max_neighbors=None, cell=c_d, pbc=f_d)
            assert torch.equal(_csr_to_coo(ptr, src), edges), f"{ns} PBC COO!=CSR on {label}"
            assert torch.equal(off, edge_off), f"{ns} PBC off mismatch on {label}"
            rows = _row_multisets_from_csr(ptr, src, off)
            assert rows == expected, f"{ns} PBC != oracle on {label}"
            if ref_rows is None:
                ref_rows = rows
            else:
                assert rows == ref_rows, f"{ns} PBC != ref on {label}"


def test_pbc_rigid_translation_oracle_and_cpu_parity():
    """Both _oracle_pbc and CPU PBC must remain invariant under 2**54 rigid translations."""
    cpu_mod = importlib.import_module("qqtools.plugins.qneighbor.cpu")
    cell = torch.eye(3, dtype=torch.float64) * 10.0

    for x0, x1, expected_rows, expected_ptr in (
        (0.0, 4.0, [Counter(), Counter()], [0, 0, 0]),
        (float(2**54), float(2**54 + 4), [Counter(), Counter()], [0, 0, 0]),
        (-float(2**54 + 4), -float(2**54), [Counter(), Counter()], [0, 0, 0]),
        (0.0, 2.0, [Counter({(1, 0, 0, 0): 1}), Counter({(0, 0, 0, 0): 1})], [0, 1, 2]),
        (float(2**53), float(2**53 + 2), [Counter({(1, 0, 0, 0): 1}), Counter({(0, 0, 0, 0): 1})], [0, 1, 2]),
    ):
        pos = torch.tensor([[x0, 0.0, 0.0], [x1, 0.0, 0.0]], dtype=torch.float64)
        assert _oracle_pbc(pos, None, cell, True, 3.0) == expected_rows
        _assert_pbc_matches_oracle(cpu_mod, pos, None, cell, True, 3.0)
        ptr_c, src_c, off_c = cpu_mod.neighbor_csr_pbc(pos, 3.0, max_neighbors=32, cell=cell, pbc=True)
        edges_c, edge_off_c = cpu_mod.neighbor_list_pbc(pos, 3.0, max_neighbors=32, cell=cell, pbc=True)
        assert ptr_c.tolist() == expected_ptr
        assert torch.equal(_csr_to_coo(ptr_c, src_c), edges_c)
        assert torch.equal(off_c, edge_off_c)

    # P1-3: Large open-axis coordinates must not blow up periodic image enumeration.
    eye = torch.eye(3, dtype=torch.float64)
    pbc_xy = torch.tensor([True, True, False], dtype=torch.bool)
    for z_mag in (1e20, 1e25):
        pos_open = torch.tensor([[0.0, 0.0, -z_mag], [0.0, 0.0, z_mag]], dtype=torch.float64)
        assert _oracle_pbc(pos_open, None, eye, pbc_xy, 0.1) == [Counter(), Counter()]
        _assert_pbc_matches_oracle(cpu_mod, pos_open, None, eye, pbc_xy, 0.1)

    # Skewed partial-PBC ghost construction at 2**53 must retain periodic self-images.
    a = float(2**53)
    pos_skew_large = torch.tensor([[a, -a, 0.0], [-a, a, 0.0]], dtype=torch.float64)
    cell_skew_large = torch.tensor([[1.25, 1.25, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    pbc_x = torch.tensor([True, False, False], dtype=torch.bool)
    _assert_pbc_matches_oracle(cpu_mod, pos_skew_large, None, cell_skew_large, pbc_x, 2.0)
    ptr_sl, _, _ = cpu_mod.neighbor_csr_pbc(pos_skew_large, 2.0, max_neighbors=32, cell=cell_skew_large, pbc=pbc_x)
    assert ptr_sl.tolist() == [0, 2, 4]

    # P3-1: Exact 3D cutoff boundaries (0.48^2+0.60^2+0.64^2 == 1.0 and (11^2+12^2+24^2)/29^2 == 1.0)
    # must agree between CPU and oracle.
    for vec in ([0.48, 0.60, 0.64], [11.0 / 29.0, 12.0 / 29.0, 24.0 / 29.0]):
        boundary_pos = torch.tensor([[0.0, 0.0, 0.0], vec], dtype=torch.float64)
        assert _oracle_pbc(boundary_pos, None, cell, True, 1.0) == [Counter(), Counter()]
        _assert_pbc_matches_oracle(cpu_mod, boundary_pos, None, cell, True, 1.0)
        ptr_b, _, _ = cpu_mod.neighbor_csr_pbc(boundary_pos, 1.0, max_neighbors=32, cell=cell, pbc=True)
        assert ptr_b.tolist() == [0, 0, 0]
