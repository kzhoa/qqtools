"""Real-boundary regression tests for Warp adaptive count-first cap tightening."""

from __future__ import annotations

import importlib.util

import pytest
import torch
from test_unbounded_radius import _row_multisets_from_coo, _row_multisets_from_csr

from qqtools.plugins.qneighbor.cuda import warp
from qqtools.plugins.qneighbor.cuda.warp import _pbc_grid

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("warp") is None,
    reason="CUDA and warp required",
)


def _record_launches(monkeypatch, fn):
    """Run ``fn`` while recording ``_query_kernel`` specs and ``wp.launch`` metadata."""
    import warp as wp

    query_specs: list[dict] = []
    pack_dims: list[tuple[str, object]] = []
    query_launches: list[dict] = []
    desc_to_tensor: dict[int, torch.Tensor] = {}
    orig_query = _pbc_grid._query_kernel
    orig_desc = _pbc_grid._wp_descriptor
    orig_launch = wp.launch

    def spy_desc(wp_mod, tensor, warp_dtype=None):
        desc = orig_desc(wp_mod, tensor, warp_dtype)
        desc_to_tensor[desc.data] = tensor
        return desc

    def spy_query(
        dtype,
        periodic_images: bool,
        full_pbc: bool = False,
        sort_output: bool = False,
        packed_img: bool = True,
        use_hash: bool = False,
        count_only: bool = False,
    ):
        kernel = orig_query(dtype, periodic_images, full_pbc, sort_output, packed_img, use_hash, count_only)
        query_specs.append(
            {
                "kernel": kernel,
                "dtype": dtype,
                "periodic_images": periodic_images,
                "full_pbc": full_pbc,
                "sort_output": sort_output,
                "packed_img": packed_img,
                "use_hash": use_hash,
                "count_only": count_only,
            }
        )
        return kernel

    def spy_launch(kernel, *args, **kwargs):
        dim = kwargs.get("dim")
        outputs = kwargs.get("outputs")
        name = getattr(kernel, "key", getattr(kernel, "__name__", str(kernel)))
        if name.startswith("pack_"):
            pack_dims.append((name, dim))
        spec = next((s for s in reversed(query_specs) if s["kernel"] is kernel), None)
        ret = orig_launch(kernel, *args, **kwargs)
        if spec is not None:
            idx_out = outputs[0] if outputs else None
            heap_k = idx_out.shape[0] if idx_out is not None and hasattr(idx_out, "shape") else None
            entry = {**spec, "dim": dim, "heap_k": heap_k, "counts": None}
            if spec["count_only"]:
                cnt_desc = outputs[-1] if outputs else None
                cnt_tensor = desc_to_tensor.get(cnt_desc.data) if cnt_desc is not None else None
                assert cnt_tensor is not None, "failed to capture count_only counts tensor"
                entry["counts"] = cnt_tensor.clone()
            query_launches.append(entry)
        return ret

    with monkeypatch.context() as mp:
        mp.setattr(_pbc_grid, "_wp_descriptor", spy_desc)
        mp.setattr(_pbc_grid, "_query_kernel", spy_query)
        mp.setattr(wp, "launch", spy_launch)
        result = fn()
    return result, query_launches, pack_dims


def _assert_outputs_equal(a, b) -> None:
    if isinstance(a, tuple):
        assert isinstance(b, tuple) and len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            assert x.dtype == y.dtype and x.shape == y.shape
            assert torch.equal(x, y)
    else:
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a, b)


def _assert_on_vs_off(
    monkeypatch,
    fn,
    *,
    expect_hash: bool | None = None,
    expect_packed: bool | None = None,
    expect_zero_degree: bool = False,
    expected_k_eff: int | None = None,
):
    monkeypatch.setattr(_pbc_grid, "_ADAPTIVE_MIN_CAP", 0)
    monkeypatch.setattr(_pbc_grid, "_ADAPTIVE_MIN_HEAP_BYTES", 0)
    out_on, q_on, pack_on = _record_launches(monkeypatch, fn)

    count_on = [q for q in q_on if q["count_only"]]
    ranked_on = [q for q in q_on if not q["count_only"]]
    assert len(count_on) == 1, f"expected 1 count_only launch, got {len(count_on)}"
    if expect_hash is not None:
        assert count_on[0]["use_hash"] is expect_hash
    if expect_packed is not None:
        assert count_on[0]["packed_img"] is expect_packed

    if expect_zero_degree:
        assert ranked_on == [], "d_max == 0 must skip ranked launch"
        assert pack_on == [], "d_max == 0 must skip packing launch"
    else:
        assert len(ranked_on) == 1, f"expected 1 ranked launch, got {len(ranked_on)}"
        if expect_hash is not None:
            assert ranked_on[0]["use_hash"] is expect_hash
        if expect_packed is not None:
            assert ranked_on[0]["packed_img"] is expect_packed
        k_eff = ranked_on[0]["heap_k"]
        assert k_eff is not None
        if expected_k_eff is not None:
            assert k_eff == expected_k_eff
        for name, dim in pack_on:
            assert isinstance(dim, tuple) and dim[1] == k_eff, f"{name} dim={dim} != k_eff={k_eff}"

    monkeypatch.setattr(_pbc_grid, "_ADAPTIVE_MIN_CAP", 1 << 62)
    monkeypatch.setattr(_pbc_grid, "_ADAPTIVE_MIN_HEAP_BYTES", 1 << 62)
    out_off, q_off, _ = _record_launches(monkeypatch, fn)
    assert [q for q in q_off if q["count_only"]] == []

    _assert_outputs_equal(out_on, out_off)
    counts_on = count_on[0]["counts"]
    assert counts_on is not None
    n = counts_on.shape[0]
    if isinstance(out_off, torch.Tensor):
        expected_deg = torch.bincount(out_off[1], minlength=n).to(torch.int32)
    elif out_off[0].ndim == 2:
        expected_deg = torch.bincount(out_off[0][1], minlength=n).to(torch.int32)
    else:
        expected_deg = (out_off[0][1:] - out_off[0][:-1]).to(torch.int32)
    assert torch.equal(counts_on, expected_deg)
    return out_on


def test_fp32_pruning_counterexample_exact_parity(monkeypatch):
    """Astra's FP32 counterexample where uncapped margins differ from _query_kernel pruning."""
    pos = torch.tensor(
        [[16777216.0, 0.0, 0.0], [16777218.0, 0.0, 0.0], [16777216.0, 2.0, 0.0]],
        device="cuda",
        dtype=torch.float32,
    )
    cell = torch.eye(3, device="cuda", dtype=torch.float32) * 5.0
    _assert_on_vs_off(
        monkeypatch,
        lambda: warp.neighbor_list_pbc(pos, 2.49995, max_neighbors=257, cell=cell, bin_width=1.2),
        expected_k_eff=2,
    )
    _assert_on_vs_off(
        monkeypatch,
        lambda: warp.neighbor_csr_pbc(pos, 2.49995, max_neighbors=257, cell=cell, bin_width=1.2),
        expected_k_eff=2,
    )


@pytest.mark.parametrize("site", ["ring0", "dz_loop", "neg_z", "pos_z"])
def test_saturation_early_exit_all_four_visit_bin_sites(monkeypatch, site: str):
    """Verify count_only early exit matches adaptive OFF at all four visit_bin call sites."""
    cell = torch.eye(3, device="cuda", dtype=torch.float32) * 12.0
    g = torch.Generator().manual_seed(17)
    noise = (torch.rand((270, 3), generator=g, dtype=torch.float32) - 0.5).cuda() * 0.2
    if site == "ring0":
        target = torch.tensor([[5.5, 5.5, 5.5]], device="cuda", dtype=torch.float32)
        cluster = target + noise
    elif site == "dz_loop":
        target = torch.tensor([[5.5, 5.5, 5.5]], device="cuda", dtype=torch.float32)
        cluster = torch.tensor([[6.5, 5.5, 5.5]], device="cuda", dtype=torch.float32) + noise
    elif site == "neg_z":
        target = torch.tensor([[5.5, 5.5, 5.5]], device="cuda", dtype=torch.float32)
        cluster = torch.tensor([[5.5, 5.5, 4.5]], device="cuda", dtype=torch.float32) + noise
    else:
        target = torch.tensor([[5.5, 5.5, 5.5]], device="cuda", dtype=torch.float32)
        cluster = torch.tensor([[5.5, 5.5, 6.5]], device="cuda", dtype=torch.float32) + noise
    pos = torch.cat([target, cluster], dim=0)

    _assert_on_vs_off(
        monkeypatch,
        lambda: warp.neighbor_list_pbc(pos, 2.0, max_neighbors=257, cell=cell, bin_width=1.0),
        expected_k_eff=257,
    )
    _assert_on_vs_off(
        monkeypatch,
        lambda: warp.neighbor_csr_pbc(pos, 2.0, max_neighbors=257, cell=cell, bin_width=1.0),
        expected_k_eff=257,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("k", [257, 512, 1024])
def test_on_vs_off_pbc_mixed_obc_and_hash_csr(monkeypatch, dtype, k: int):
    g = torch.Generator().manual_seed(42)
    pos = (torch.rand((320, 3), generator=g, dtype=dtype) * 10.0).cuda()
    cell = torch.eye(3, device="cuda", dtype=dtype) * 10.0

    # Full PBC
    _assert_on_vs_off(
        monkeypatch,
        lambda: warp.neighbor_list_pbc(pos, 3.0, max_neighbors=k, cell=cell, pbc=True),
        expect_hash=False,
        expect_packed=True,
    )
    _assert_on_vs_off(
        monkeypatch,
        lambda: warp.neighbor_csr_pbc(pos, 3.0, max_neighbors=k, cell=cell, pbc=True),
        expect_hash=False,
        expect_packed=True,
    )

    # Partial PBC
    pbc_partial = torch.tensor([True, False, True], device="cuda", dtype=torch.bool)
    _assert_on_vs_off(
        monkeypatch,
        lambda: warp.neighbor_list_pbc(pos, 3.0, max_neighbors=k, cell=cell, pbc=pbc_partial),
        expect_hash=False,
    )

    # Batched mixed PBC
    batch = torch.cat(
        [torch.zeros(160, device="cuda", dtype=torch.long), torch.ones(160, device="cuda", dtype=torch.long)]
    )
    cells_b = cell.unsqueeze(0).repeat(2, 1, 1)
    pbc_b = torch.tensor([[True, True, True], [False, False, False]], device="cuda", dtype=torch.bool)
    _assert_on_vs_off(
        monkeypatch,
        lambda: warp.neighbor_csr_pbc(pos, 3.0, batch=batch, max_neighbors=k, cell=cells_b, pbc=pbc_b),
        expect_hash=False,
    )

    # OBC COO & hash-backed OBC CSR
    _assert_on_vs_off(
        monkeypatch,
        lambda: warp.neighbor_list_obc(pos, 3.0, max_neighbors=k),
        expect_hash=False,
    )
    _assert_on_vs_off(
        monkeypatch,
        lambda: warp.neighbor_csr_obc(pos, 3.0, max_neighbors=k),
        expect_hash=True,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_on_vs_off_unpacked_periodic_images(monkeypatch, dtype):
    """Force 500 * h <= cutoff so use_packed=False (vec3i shift arrays) is exercised."""
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0]], device="cuda", dtype=dtype)
    cell = torch.diag(torch.tensor([1.0, 20.0, 20.0], device="cuda", dtype=dtype))
    pbc = torch.tensor([True, False, False], device="cuda", dtype=torch.bool)
    _assert_on_vs_off(
        monkeypatch,
        lambda: warp.neighbor_list_pbc(pos, 505.0, max_neighbors=1024, cell=cell, pbc=pbc),
        expect_packed=False,
    )
    _assert_on_vs_off(
        monkeypatch,
        lambda: warp.neighbor_csr_pbc(pos, 505.0, max_neighbors=1024, cell=cell, pbc=pbc),
        expect_packed=False,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_on_vs_off_exact_distance_ties_and_true_truncation(monkeypatch, dtype):
    # 7x7x7 simple cubic lattice = 343 atoms with massive exact distance ties.
    axis = torch.arange(7, device="cuda", dtype=dtype)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)
    cell = torch.eye(3, device="cuda", dtype=dtype) * 7.0
    _assert_on_vs_off(
        monkeypatch,
        lambda: warp.neighbor_list_pbc(grid, 4.5, max_neighbors=257, cell=cell),
        expected_k_eff=257,
    )
    _assert_on_vs_off(
        monkeypatch,
        lambda: warp.neighbor_csr_pbc(grid, 4.5, max_neighbors=257, cell=cell),
        expected_k_eff=257,
    )


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("return_offsets", [False, True])
def test_zero_degree_short_circuit_coo_and_csr(monkeypatch, periodic: bool, return_offsets: bool):
    n = 16
    pos = torch.arange(n, device="cuda", dtype=torch.float32).unsqueeze(1).repeat(1, 3) * 100.0
    batch = torch.zeros(n, device="cuda", dtype=torch.long)
    cell = torch.eye(3, device="cuda", dtype=torch.float32) * 1600.0 if periodic else None
    pbc = None if periodic else False

    out_coo = _assert_on_vs_off(
        monkeypatch,
        lambda: _pbc_grid.grid_neighbors(pos, cell, pbc, batch, 1.0, 257, return_offsets=return_offsets),
        expect_zero_degree=True,
    )
    if periodic or return_offsets:
        edges, offsets = out_coo
        assert edges.shape == (2, 0) and edges.dtype == torch.long
        assert offsets.shape == (0, 3) and offsets.dtype == torch.long
    else:
        assert out_coo.shape == (2, 0) and out_coo.dtype == torch.long

    out_csr = _assert_on_vs_off(
        monkeypatch,
        lambda: _pbc_grid.grid_csr(pos, cell, pbc, batch, 1.0, 257, return_offsets=return_offsets),
        expect_zero_degree=True,
    )
    if periodic or return_offsets:
        row_ptr, edge_src, offsets = out_csr
        assert row_ptr.shape == (n + 1,) and torch.equal(row_ptr, torch.zeros(n + 1, device="cuda", dtype=torch.long))
        assert edge_src.shape == (0,) and edge_src.dtype == torch.long
        assert offsets.shape == (0, 3) and offsets.dtype == torch.long
    else:
        row_ptr, edge_src = out_csr
        assert row_ptr.shape == (n + 1,) and torch.equal(row_ptr, torch.zeros(n + 1, device="cuda", dtype=torch.long))
        assert edge_src.shape == (0,) and edge_src.dtype == torch.long


@pytest.mark.parametrize("k_big", [99_999_999, 3_000_000_000])
def test_oversized_cap_sparse_pbc_and_obc_bounded_memory(monkeypatch, k_big: int):
    g = torch.Generator().manual_seed(99)
    pos = (torch.rand((200, 3), generator=g, dtype=torch.float32) * 20.0).cuda()
    cell = torch.eye(3, device="cuda", dtype=torch.float32) * 20.0

    ref_edges, ref_off = warp.neighbor_list_pbc(pos, 4.0, max_neighbors=None, cell=cell)
    ref_pbc_set = _row_multisets_from_coo(ref_edges, len(pos), ref_off)

    def _check_launch(q, p, *, expect_hash: bool = False):
        count_q = [x for x in q if x["count_only"]]
        assert len(count_q) == 1
        assert count_q[0]["use_hash"] is expect_hash
        ranked_q = [x for x in q if not x["count_only"]]
        assert len(ranked_q) == 1
        assert ranked_q[0]["use_hash"] is expect_hash
        k_eff = ranked_q[0]["heap_k"]
        assert k_eff is not None and k_eff < 200
        assert all(isinstance(dim, tuple) and dim[1] == k_eff for _, dim in p)

    torch.cuda.reset_peak_memory_stats()
    (edges, off), q_coo, p_coo = _record_launches(
        monkeypatch, lambda: warp.neighbor_list_pbc(pos, 4.0, max_neighbors=k_big, cell=cell)
    )
    assert torch.cuda.max_memory_allocated() / (1024 * 1024) < 256.0
    assert _row_multisets_from_coo(edges, len(pos), off) == ref_pbc_set
    _check_launch(q_coo, p_coo)

    torch.cuda.reset_peak_memory_stats()
    (ptr, src, csr_off), q_csr, p_csr = _record_launches(
        monkeypatch, lambda: warp.neighbor_csr_pbc(pos, 4.0, max_neighbors=k_big, cell=cell)
    )
    assert torch.cuda.max_memory_allocated() / (1024 * 1024) < 256.0
    assert _row_multisets_from_csr(ptr, src, csr_off) == ref_pbc_set
    _check_launch(q_csr, p_csr)

    # Trigger production 16 MiB adaptive threshold for OBC (2000 * 1999 * 8 = 31.98 MB).
    pos_o = (torch.rand((2000, 3), generator=g, dtype=torch.float32) * 40.0).cuda()
    ref_obc_big = _row_multisets_from_coo(warp.neighbor_list_obc(pos_o, 4.0, max_neighbors=None), len(pos_o))

    torch.cuda.reset_peak_memory_stats()
    obc_edges, q_o, p_o = _record_launches(monkeypatch, lambda: warp.neighbor_list_obc(pos_o, 4.0, max_neighbors=k_big))
    assert torch.cuda.max_memory_allocated() / (1024 * 1024) < 256.0
    assert _row_multisets_from_coo(obc_edges, len(pos_o)) == ref_obc_big
    _check_launch(q_o, p_o, expect_hash=False)

    torch.cuda.reset_peak_memory_stats()
    (o_ptr, o_src), q_ocsr, p_ocsr = _record_launches(
        monkeypatch, lambda: warp.neighbor_csr_obc(pos_o, 4.0, max_neighbors=k_big)
    )
    assert torch.cuda.max_memory_allocated() / (1024 * 1024) < 256.0
    assert _row_multisets_from_csr(o_ptr, o_src) == ref_obc_big
    _check_launch(q_ocsr, p_ocsr, expect_hash=True)


def test_fail_closed_overflow_guard(monkeypatch):
    pos_dense = torch.zeros((16, 3), device="cuda", dtype=torch.float32)
    pos_sparse = torch.zeros((6, 3), device="cuda", dtype=torch.float32)
    cell = torch.eye(3, device="cuda", dtype=torch.float32) * 10.0

    # (a) Saturated count at reduced _MAX_RANKED_CAP=8 raises OverflowError.
    monkeypatch.setattr(_pbc_grid, "_MAX_RANKED_CAP", 8)
    monkeypatch.setattr(_pbc_grid, "_ADAPTIVE_MIN_CAP", 0)
    monkeypatch.setattr(_pbc_grid, "_ADAPTIVE_MIN_HEAP_BYTES", 0)
    with pytest.raises(OverflowError, match="Neighbor degree exceeds supported Warp ranked heap capacity"):
        warp.neighbor_list_pbc(pos_dense, 2.0, max_neighbors=12, cell=cell)

    # Strictly below _MAX_RANKED_CAP=8 (degree 5 < 8) succeeds with exact k_eff=5.
    out_on, q_on, p_on = _record_launches(
        monkeypatch, lambda: warp.neighbor_list_pbc(pos_sparse, 2.0, max_neighbors=12, cell=cell)
    )
    assert any(q["count_only"] for q in q_on)
    ranked_on = [q for q in q_on if not q["count_only"]]
    assert len(ranked_on) == 1 and ranked_on[0]["heap_k"] == 5
    assert all(dim[1] == 5 for _, dim in p_on)

    # (b) Non-triggered oversized cap raises OverflowError.
    monkeypatch.setattr(_pbc_grid, "_ADAPTIVE_MIN_HEAP_BYTES", 1 << 62)
    with pytest.raises(OverflowError, match="Neighbor cap exceeds supported Warp ranked heap capacity"):
        warp.neighbor_list_pbc(pos_sparse, 2.0, max_neighbors=9, cell=cell)

    # Restore default _MAX_RANKED_CAP and verify exact bit-for-bit equality against adaptive OFF.
    monkeypatch.undo()
    monkeypatch.setattr(_pbc_grid, "_ADAPTIVE_MIN_CAP", 1 << 62)
    monkeypatch.setattr(_pbc_grid, "_ADAPTIVE_MIN_HEAP_BYTES", 1 << 62)
    out_off = warp.neighbor_list_pbc(pos_sparse, 2.0, max_neighbors=12, cell=cell)
    _assert_outputs_equal(out_on, out_off)


@pytest.mark.parametrize("validate", [True, False])
def test_matrix_isolation_and_cuda_graph_capture(monkeypatch, validate: bool):
    n, k = 4096, 512
    g = torch.Generator().manual_seed(123)
    pos = (torch.rand((n, 3), generator=g, dtype=torch.float32) * 20.0).cuda()
    cell = torch.eye(3, device="cuda", dtype=torch.float32) * 20.0
    batch = torch.zeros(n, device="cuda", dtype=torch.long)

    # Verify above threshold (4096 * 512 * 8 >= 16MB for OBC, * 12 >= 16MB for PBC).
    assert n * k * 8 >= _pbc_grid._ADAPTIVE_MIN_HEAP_BYTES

    (idx_p, sh_p, cnt_p), q_p, _ = _record_launches(
        monkeypatch,
        lambda: warp.neighbor_matrix_pbc(
            pos, 2.5, batch=batch, max_neighbors=k, cell=cell, num_graphs=1, validate=validate
        ),
    )
    assert [q for q in q_p if q["count_only"]] == []
    assert idx_p.shape == (n, k) and sh_p.shape == (n, k, 3) and cnt_p.shape == (n,)

    (idx_o, cnt_o), q_o, _ = _record_launches(
        monkeypatch,
        lambda: warp.neighbor_matrix_obc(pos, 2.5, batch=batch, max_neighbors=k, num_graphs=1, validate=validate),
    )
    assert [q for q in q_o if q["count_only"]] == []
    assert idx_o.shape == (n, k) and cnt_o.shape == (n,)

    if not validate:
        # Warmup and capture zero-sync PBC and OBC matrix calls in CUDA Graphs.
        for _ in range(2):
            warp.neighbor_matrix_pbc(pos, 2.5, batch=batch, max_neighbors=k, cell=cell, num_graphs=1, validate=False)
            warp.neighbor_matrix_obc(pos, 2.5, batch=batch, max_neighbors=k, num_graphs=1, validate=False)
        torch.cuda.synchronize()

        gp = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gp):
            cap_idx_p, cap_sh_p, cap_cnt_p = warp.neighbor_matrix_pbc(
                pos, 2.5, batch=batch, max_neighbors=k, cell=cell, num_graphs=1, validate=False
            )
        gp.replay()
        torch.cuda.synchronize()
        assert torch.equal(cap_idx_p, idx_p) and torch.equal(cap_sh_p, sh_p) and torch.equal(cap_cnt_p, cnt_p)

        go = torch.cuda.CUDAGraph()
        with torch.cuda.graph(go):
            cap_idx_o, cap_cnt_o = warp.neighbor_matrix_obc(
                pos, 2.5, batch=batch, max_neighbors=k, num_graphs=1, validate=False
            )
        go.replay()
        torch.cuda.synchronize()
        assert torch.equal(cap_idx_o, idx_o) and torch.equal(cap_cnt_o, cnt_o)


@pytest.mark.parametrize("k", [32, 255, 256])
def test_threshold_boundary_no_count_at_or_below_min_cap(monkeypatch, k: int):
    # Ensure n * k * 12 >= 16MB even for k=32 (n=50_000 -> 50000*32*12 = 19.2MB).
    n = 50_000
    pos = torch.rand((n, 3), device="cuda", dtype=torch.float32) * 80.0
    cell = torch.eye(3, device="cuda", dtype=torch.float32) * 80.0
    _, q, _ = _record_launches(monkeypatch, lambda: warp.neighbor_list_pbc(pos, 2.5, max_neighbors=k, cell=cell))
    assert [x for x in q if x["count_only"]] == []


def test_threshold_boundary_k_257_heap_bytes_gate(monkeypatch):
    cell = torch.eye(3, device="cuda", dtype=torch.float32) * 50.0
    # Below 16MB: n=5000, k=257, 12 B/slot -> 15.42 MB < 16 MB -> no count pass.
    pos_below = torch.rand((5000, 3), device="cuda", dtype=torch.float32) * 50.0
    _, q_below, _ = _record_launches(
        monkeypatch, lambda: warp.neighbor_list_pbc(pos_below, 2.5, max_neighbors=257, cell=cell)
    )
    assert [x for x in q_below if x["count_only"]] == []

    # Above 16MB: n=6000, k=257, 12 B/slot -> 18.50 MB >= 16 MB -> triggers count pass.
    pos_above = torch.rand((6000, 3), device="cuda", dtype=torch.float32) * 50.0
    _, q_above, _ = _record_launches(
        monkeypatch, lambda: warp.neighbor_list_pbc(pos_above, 2.5, max_neighbors=257, cell=cell)
    )
    assert len([x for x in q_above if x["count_only"]]) == 1
