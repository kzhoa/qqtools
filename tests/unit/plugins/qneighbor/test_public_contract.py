"""Common function contracts across the explicit CPU and CUDA namespaces."""

import importlib
import importlib.util
import inspect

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


@pytest.mark.parametrize("namespace,device", _BACKENDS)
def test_default_periodic_cap_is_32(namespace, device):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    positions = torch.zeros((40, 3), device=device)
    cell = torch.eye(3, device=device) * 10
    batch = torch.zeros(40, device=device, dtype=torch.long)
    edges, offsets = backend.neighbor_list_pbc(positions, 1.0, batch, cell=cell, pbc=True)
    assert torch.equal(torch.bincount(edges[1], minlength=40), batch.new_full((40,), 32))
    assert not bool(offsets.any())
    assert not bool((edges[0] == edges[1]).any())
    explicit, explicit_offsets = backend.neighbor_list_pbc(positions, 1.0, batch, 32, cell=cell, pbc=True)
    torch.testing.assert_close(edges, explicit)
    torch.testing.assert_close(offsets, explicit_offsets)
    capped_edges, _ = backend.neighbor_list_pbc(positions, 1.0, batch, max_neighbors=1, cell=cell)
    assert torch.equal(torch.bincount(capped_edges[1], minlength=40), batch.new_ones(40))


@pytest.mark.parametrize("namespace,device", _BACKENDS)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_singleton_open_graph_still_validates_coordinates(namespace, device, value):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    positions = torch.tensor([[value, 0, 0]], device=device)
    with pytest.raises(ValueError, match="finite positions"):
        backend.neighbor_list_obc(positions, 1.0)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize("flags", [False, [False, False, False], [[False, False, False]], True, [True, False, False]])
def test_unified_return_structure_and_device(namespace, device, count, flags):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    # Exercise a non-current GPU when available, including empty-result allocation.
    if device == "cuda" and torch.cuda.device_count() > 1:
        device = f"cuda:{(torch.cuda.current_device() + 1) % torch.cuda.device_count()}"
    positions = torch.zeros((count, 3), device=device, dtype=torch.float64)
    cell = torch.eye(3, device=device, dtype=positions.dtype)
    pbc = flags if isinstance(flags, bool) else torch.tensor(flags, device=device)
    result = backend.neighbor_list(positions, 1.1, max_neighbors=32, cell=cell, pbc=pbc)
    assert isinstance(result, tuple) and len(result) == 2
    edges, offsets = result
    assert edges.shape[0] == 2
    assert offsets.shape == (edges.shape[1], 3)
    assert edges.dtype == offsets.dtype == torch.long
    assert edges.device == offsets.device == positions.device
    is_periodic = flags if isinstance(flags, bool) else bool(pbc.any())
    if is_periodic:
        expected = backend.neighbor_list_pbc(positions, 1.1, max_neighbors=32, cell=cell, pbc=pbc)
        torch.testing.assert_close(result, expected)
        if count:
            assert bool(offsets.any())
    else:
        torch.testing.assert_close(edges, backend.neighbor_list_obc(positions, 1.1, max_neighbors=32))
        assert not bool(offsets.any())


@pytest.mark.parametrize("namespace,device", _BACKENDS)
def test_shared_signature_and_single_structure_pbc_defaults(namespace, device):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    obc_parameters = list(inspect.signature(backend.neighbor_list_obc).parameters.values())
    assert [parameter.name for parameter in obc_parameters] == ["positions", "cutoff", "batch", "max_neighbors"]
    for search in (backend.neighbor_list, backend.neighbor_list_pbc):
        parameters = list(inspect.signature(search).parameters.values())
        assert [parameter.name for parameter in parameters[:4]] == [parameter.name for parameter in obc_parameters]
        assert parameters[2].default is None
        assert parameters[3].default == 32
        assert [parameter.name for parameter in parameters[4:6]] == ["cell", "pbc"]
        assert all(parameter.kind == inspect.Parameter.KEYWORD_ONLY for parameter in parameters[4:])

    positions = torch.zeros((1, 3), device=device)
    cell = torch.eye(3, device=device)
    edges, offsets = backend.neighbor_list_pbc(positions, 1.1, cell=cell)
    assert edges.shape == (2, 6)
    torch.testing.assert_close(offsets.abs().sum(1), torch.ones(6, device=device, dtype=torch.long))
    explicit_batch = torch.zeros(1, device=device, dtype=torch.long)
    expected = backend.neighbor_list_pbc(positions, 1.1, explicit_batch, 32, cell=cell, pbc=True)
    torch.testing.assert_close((edges, offsets), expected)
    assert backend.neighbor_list(positions, 1.1)[0].shape == (2, 0)
    with pytest.raises(ValueError, match="[Cc]ell"):
        backend.neighbor_list_pbc(positions, 1.1)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("warp") is None,
    reason="CUDA and Warp required",
)
def test_public_warp_pbc_forwards_grid_width():
    from qqtools.plugins.qneighbor.cuda.warp import neighbor_list_pbc

    positions = torch.zeros((1, 3), device="cuda")
    cell = torch.eye(3, device="cuda")
    expected = neighbor_list_pbc(positions, 1.1, cell=cell)
    torch.testing.assert_close(neighbor_list_pbc(positions, 1.1, cell=cell, bin_width=2.0), expected)
    with pytest.raises(ValueError, match="bin_width"):
        neighbor_list_pbc(positions, 1.1, cell=cell, bin_width=0)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
def test_csr_default_periodic_cap_is_32(namespace, device):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    positions = torch.zeros((40, 3), device=device)
    cell = torch.eye(3, device=device) * 10
    batch = torch.zeros(40, device=device, dtype=torch.long)
    row_ptr, edge_src, offsets = backend.neighbor_csr_pbc(positions, 1.0, batch, cell=cell, pbc=True)
    assert row_ptr.shape == (41,) and row_ptr.dtype == torch.long
    assert edge_src.shape == (40 * 32,) and edge_src.dtype == torch.long
    assert offsets.shape == (40 * 32, 3) and offsets.dtype == torch.long
    assert torch.equal(row_ptr[1:] - row_ptr[:-1], batch.new_full((40,), 32))
    assert not bool(offsets.any())
    explicit = backend.neighbor_csr_pbc(positions, 1.0, batch, 32, cell=cell, pbc=True)
    torch.testing.assert_close((row_ptr, edge_src, offsets), explicit)
    capped_ptr, capped_src, _ = backend.neighbor_csr_pbc(positions, 1.0, batch, max_neighbors=1, cell=cell)
    assert torch.equal(capped_ptr[1:] - capped_ptr[:-1], batch.new_ones(40))
    assert capped_src.shape == (40,)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_csr_singleton_open_graph_still_validates_coordinates(namespace, device, value):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    positions = torch.tensor([[value, 0, 0]], device=device)
    with pytest.raises(ValueError, match="finite positions"):
        backend.neighbor_csr_obc(positions, 1.0)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize("flags", [False, [False, False, False], [[False, False, False]], True, [True, False, False]])
def test_csr_unified_return_structure_and_device(namespace, device, count, flags):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    if device == "cuda" and torch.cuda.device_count() > 1:
        device = f"cuda:{(torch.cuda.current_device() + 1) % torch.cuda.device_count()}"
    positions = torch.zeros((count, 3), device=device, dtype=torch.float64)
    cell = torch.eye(3, device=device, dtype=positions.dtype)
    pbc = flags if isinstance(flags, bool) else torch.tensor(flags, device=device)
    result = backend.neighbor_csr(positions, 1.1, max_neighbors=32, cell=cell, pbc=pbc)
    assert isinstance(result, tuple) and len(result) == 3
    row_ptr, edge_src, offsets = result
    assert row_ptr.shape == (count + 1,)
    assert edge_src.ndim == 1
    assert offsets.shape == (edge_src.shape[0], 3)
    assert row_ptr.dtype == edge_src.dtype == offsets.dtype == torch.long
    assert row_ptr.device == edge_src.device == offsets.device == positions.device
    assert int(row_ptr[0]) == 0 and int(row_ptr[-1]) == edge_src.shape[0]
    is_periodic = flags if isinstance(flags, bool) else bool(pbc.any())
    if is_periodic:
        expected = backend.neighbor_csr_pbc(positions, 1.1, max_neighbors=32, cell=cell, pbc=pbc)
        torch.testing.assert_close(result, expected)
        if count:
            assert bool(offsets.any())
    else:
        exp_ptr, exp_src = backend.neighbor_csr_obc(positions, 1.1, max_neighbors=32)
        torch.testing.assert_close(row_ptr, exp_ptr)
        torch.testing.assert_close(edge_src, exp_src)
        assert not bool(offsets.any())


@pytest.mark.parametrize("namespace,device", _BACKENDS)
def test_csr_shared_signature_and_validation_before_empty_return(namespace, device):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    obc_parameters = list(inspect.signature(backend.neighbor_csr_obc).parameters.values())
    assert [parameter.name for parameter in obc_parameters] == ["positions", "cutoff", "batch", "max_neighbors"]
    for search in (backend.neighbor_csr, backend.neighbor_csr_pbc):
        parameters = list(inspect.signature(search).parameters.values())
        assert [parameter.name for parameter in parameters[:4]] == [parameter.name for parameter in obc_parameters]
        assert parameters[2].default is None
        assert parameters[3].default == 32
        assert [parameter.name for parameter in parameters[4:6]] == ["cell", "pbc"]
        assert all(parameter.kind == inspect.Parameter.KEYWORD_ONLY for parameter in parameters[4:])
    # Generic dispatch intentionally omits backend-specific bin_width.
    assert "bin_width" not in inspect.signature(backend.neighbor_csr).parameters

    empty = torch.zeros((0, 3), device=device)
    with pytest.raises(ValueError, match="[Cc]ell"):
        backend.neighbor_csr_pbc(empty, 1.1, pbc=True)
    with pytest.raises(ValueError, match="[Cc]ell"):
        backend.neighbor_csr_pbc(empty, 1.1, pbc=torch.tensor([True, False, False], device=device))
    # Multi-row PBC mask with periodic rows after graph 0 must also require cell on empty input.
    with pytest.raises(ValueError, match="[Cc]ell"):
        backend.neighbor_csr_pbc(
            empty,
            1.1,
            pbc=torch.tensor([[False, False, False], [True, True, True]], device=device),
        )
    # Empty periodic CSR must still reject singular/NaN cells, broadcast singular cells, and short cell tables.
    with pytest.raises(ValueError, match="[Cc]ell"):
        backend.neighbor_csr_pbc(empty, 1.1, cell=torch.zeros((3, 3), device=device), pbc=True)
    nan_cell = torch.eye(3, device=device)
    nan_cell[0, 0] = float("nan")
    with pytest.raises(ValueError, match="[Cc]ell"):
        backend.neighbor_csr_pbc(empty, 1.1, cell=nan_cell, pbc=torch.tensor([True, False, False], device=device))
    with pytest.raises(ValueError, match="[Cc]ell"):
        backend.neighbor_csr_pbc(
            empty,
            1.1,
            cell=torch.stack((torch.eye(3, device=device), torch.zeros((3, 3), device=device))),
            pbc=True,
        )
    with pytest.raises(ValueError, match="[Cc]ell"):
        backend.neighbor_csr_pbc(
            empty,
            1.1,
            cell=torch.stack((torch.eye(3, device=device), torch.eye(3, device=device))),
            pbc=torch.tensor([[False, False, False], [False, False, False], [True, True, True]], device=device),
        )
    # Open graph row's cell does not need to be nonsingular when only the periodic row is valid.
    ok_ptr, ok_src, ok_off = backend.neighbor_csr_pbc(
        empty,
        1.1,
        cell=torch.stack((torch.zeros((3, 3), device=device), torch.eye(3, device=device))),
        pbc=torch.tensor([[False, False, False], [True, True, True]], device=device),
    )
    assert ok_ptr.tolist() == [0] and ok_src.shape == (0,) and ok_off.shape == (0, 3)
    # All-false PBC does not require cell even on empty input.
    row_ptr, edge_src, offsets = backend.neighbor_csr(empty, 1.1, pbc=False)
    assert row_ptr.tolist() == [0] and edge_src.shape == (0,) and offsets.shape == (0, 3)

    if device == "cpu":
        # CPU empty CSR outputs must stay on CPU regardless of global default device context.
        with torch.device("meta"):
            m_ptr, m_src, m_off = backend.neighbor_csr(empty, 1.1, pbc=False)
            assert m_ptr.device == m_src.device == m_off.device == torch.device("cpu")
            m_ptr_o, m_src_o = backend.neighbor_csr_obc(empty, 1.1)
            assert m_ptr_o.device == m_src_o.device == torch.device("cpu")

    # Negative batch IDs must be rejected consistently across CPU, Warp, and Triton OBC CSR.
    for pos_n, bad_batch in (
        (torch.zeros((1, 3), device=device), torch.tensor([-1], dtype=torch.long, device=device)),
        (torch.zeros((2, 3), device=device), torch.tensor([-1, -1], dtype=torch.long, device=device)),
        (torch.zeros((2, 3), device=device), torch.tensor([0, -1], dtype=torch.long, device=device)),
    ):
        with pytest.raises(ValueError, match="nonnegative"):
            backend.neighbor_csr_obc(pos_n, 1.0, bad_batch)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("warp") is None,
    reason="CUDA and Warp required",
)
def test_public_warp_csr_pbc_forwards_grid_width():
    from qqtools.plugins.qneighbor.cuda.warp import neighbor_csr, neighbor_csr_pbc

    positions = torch.zeros((1, 3), device="cuda")
    cell = torch.eye(3, device="cuda")
    expected = neighbor_csr_pbc(positions, 1.1, cell=cell)
    torch.testing.assert_close(neighbor_csr_pbc(positions, 1.1, cell=cell, bin_width=2.0), expected)
    with pytest.raises(ValueError, match="bin_width"):
        neighbor_csr_pbc(positions, 1.1, cell=cell, bin_width=0)
    with pytest.raises(TypeError, match="bin_width"):
        neighbor_csr(positions, 1.1, cell=cell, pbc=True, bin_width=2.0)

    # Empty tensor-mask inputs must still enforce CUDA device and supported dtype checks.
    with pytest.raises(ValueError, match="CUDA"):
        neighbor_csr_pbc(
            torch.empty((0, 3), device="cpu"),
            1.0,
            cell=torch.eye(3),
            pbc=torch.tensor([True, False, False]),
        )
    with pytest.raises(ValueError, match="CUDA"):
        neighbor_csr_pbc(
            torch.empty((0, 3), device="cpu"),
            1.0,
            pbc=torch.tensor([False, False, False]),
        )
    with pytest.raises(ValueError, match="float32 or float64"):
        neighbor_csr_pbc(
            torch.empty((0, 3), device="cuda", dtype=torch.float16),
            1.0,
            cell=torch.eye(3, device="cuda"),
            pbc=torch.tensor([True, False, False], device="cuda"),
        )
    with pytest.raises(ValueError, match="float32 or float64"):
        neighbor_csr_pbc(
            torch.empty((0, 3), device="cuda", dtype=torch.float16),
            1.0,
            pbc=torch.tensor([False, False, False], device="cuda"),
            bin_width=1.0,
        )
    fp16_ptr, fp16_src, fp16_off = neighbor_csr_pbc(
        torch.empty((0, 3), device="cuda", dtype=torch.float16),
        1.0,
        pbc=torch.tensor([False, False, False], device="cuda"),
    )
    assert fp16_ptr.device.type == "cuda" and fp16_src.shape == (0,) and fp16_off.shape == (0, 3)


@pytest.mark.parametrize("namespace", ["", "cuda", "cpu", "cuda.warp", "cuda.triton"])
def test_exact_exports(namespace):
    if namespace == "cuda.triton" and importlib.util.find_spec("triton") is None:
        pytest.skip("Triton unavailable")
    api = importlib.import_module("qqtools.plugins.qneighbor" + ("." + namespace if namespace else ""))
    expected = sorted(
        [
            f"{family}_{layout}{boundary}"
            for family in ("knn", "neighbor")
            for layout in ("list", "matrix")
            for boundary in ("", "_obc", "_pbc")
        ]
        + [f"neighbor_csr{boundary}" for boundary in ("", "_obc", "_pbc")]
    )
    assert sorted(api.__all__) == expected


def test_cutoff_squared_scalar_matches_working_precision():
    from qqtools.plugins.qneighbor._boundary import cutoff_squared_scalar

    # FP32 0.7: fp32(0.7) * fp32(0.7) is 1 ULP below fp32(0.7 ** 2).
    fp32_c = torch.tensor(0.7, dtype=torch.float32)
    assert cutoff_squared_scalar(0.7, torch.float32) == float((fp32_c * fp32_c).item())
    assert cutoff_squared_scalar(0.7, torch.float16) == float((fp32_c * fp32_c).item())
    assert cutoff_squared_scalar(0.7, torch.bfloat16) == float((fp32_c * fp32_c).item())
    assert cutoff_squared_scalar(0.7, torch.float32) < float(torch.tensor(0.7**2, dtype=torch.float32).item())

    # FP64 12.457: matches IEEE-754 float64 multiplication without C pow() rounding variance.
    assert cutoff_squared_scalar(12.457, torch.float64) == 12.457 * 12.457

    # Large cutoffs that overflow float32 square cleanly return +inf without OverflowError.
    assert cutoff_squared_scalar(1e30, torch.float32) == float("inf")
    assert cutoff_squared_scalar(1e40, torch.float32) == float("inf")

    with torch.device("meta"):
        assert cutoff_squared_scalar(0.7, torch.float32) == float((fp32_c * fp32_c).item())


@pytest.mark.parametrize("namespace,device", _BACKENDS)
@pytest.mark.parametrize("dtype,cutoff", [(torch.float32, 0.7), (torch.float64, 0.7), (torch.float64, 12.457)])
def test_radius_exact_cutoff_boundary_excluded(namespace, device, dtype, cutoff):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    pos = torch.tensor([[0.0, 0.0, 0.0], [cutoff, 0.0, 0.0]], device=device, dtype=dtype)
    cell = torch.eye(3, device=device, dtype=dtype) * 100.0

    # CPU always computes distances in float64 working precision, where float32(0.7) < 0.7 is strictly inside.
    if namespace == "cpu" and dtype == torch.float32:
        assert backend.neighbor_list_obc(pos, cutoff).shape == (2, 2)
        assert backend.neighbor_list_obc(pos, cutoff, max_neighbors=None).shape == (2, 2)
        ptr_o, src_o = backend.neighbor_csr_obc(pos, cutoff)
        assert ptr_o.tolist() == [0, 1, 2] and src_o.shape == (2,)
        ptr_u, src_u = backend.neighbor_csr_obc(pos, cutoff, max_neighbors=None)
        assert ptr_u.tolist() == [0, 1, 2] and src_u.shape == (2,)
        return

    # OBC: list, csr, matrix all strictly exclude exact d == cutoff in working precision.
    assert backend.neighbor_list_obc(pos, cutoff).shape == (2, 0)
    assert backend.neighbor_list_obc(pos, cutoff, max_neighbors=None).shape == (2, 0)
    ptr_o, src_o = backend.neighbor_csr_obc(pos, cutoff)
    assert ptr_o.tolist() == [0, 0, 0] and src_o.shape == (0,)
    ptr_u, src_u = backend.neighbor_csr_obc(pos, cutoff, max_neighbors=None)
    assert ptr_u.tolist() == [0, 0, 0] and src_u.shape == (0,)
    _, cnt_o = backend.neighbor_matrix_obc(pos, cutoff, max_neighbors=4)
    assert cnt_o.tolist() == [0, 0]

    # PBC: list, csr, matrix all strictly exclude exact d == cutoff in working precision.
    edges_p, off_p = backend.neighbor_list_pbc(pos, cutoff, cell=cell, pbc=True)
    assert edges_p.shape == (2, 0) and off_p.shape == (0, 3)
    edges_pu, off_pu = backend.neighbor_list_pbc(pos, cutoff, max_neighbors=None, cell=cell, pbc=True)
    assert edges_pu.shape == (2, 0) and off_pu.shape == (0, 3)
    ptr_p, src_p, off_cp = backend.neighbor_csr_pbc(pos, cutoff, cell=cell, pbc=True)
    assert ptr_p.tolist() == [0, 0, 0] and src_p.shape == (0,) and off_cp.shape == (0, 3)
    ptr_pu, src_pu, off_cpu = backend.neighbor_csr_pbc(pos, cutoff, max_neighbors=None, cell=cell, pbc=True)
    assert ptr_pu.tolist() == [0, 0, 0] and src_pu.shape == (0,) and off_cpu.shape == (0, 3)
    _, _, cnt_p = backend.neighbor_matrix_pbc(pos, cutoff, max_neighbors=4, cell=cell, pbc=True)
    assert cnt_p.tolist() == [0, 0]


_MATRIX_NONE_ERROR = (
    "neighbor_matrix requires a positive integer max_neighbors. "
    "Use neighbor_csr or neighbor_list for uncapped radius search."
)


@pytest.mark.parametrize("namespace,device", _BACKENDS)
def test_uncapped_public_contract_and_validation(namespace, device):
    backend = importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}")
    for name in (
        "neighbor_list",
        "neighbor_list_obc",
        "neighbor_list_pbc",
        "neighbor_csr",
        "neighbor_csr_obc",
        "neighbor_csr_pbc",
        "neighbor_matrix",
        "neighbor_matrix_obc",
        "neighbor_matrix_pbc",
    ):
        assert inspect.signature(getattr(backend, name)).parameters["max_neighbors"].default == 32

    positions = torch.zeros((40, 3), device=device, dtype=torch.float32)
    cell = torch.eye(3, device=device, dtype=torch.float32) * 10.0

    # OBC: degree 39 > default cap 32; expanded CSR matches COO identically.
    ptr, src = backend.neighbor_csr_obc(positions, 1.0, max_neighbors=None)
    edges = backend.neighbor_list_obc(positions, 1.0, max_neighbors=None)
    assert torch.equal(ptr[1:] - ptr[:-1], torch.full((40,), 39, device=device, dtype=torch.long))
    dst = torch.repeat_interleave(torch.arange(40, device=device, dtype=torch.long), ptr[1:] - ptr[:-1])
    assert torch.equal(torch.stack((src, dst)), edges)

    # PBC & unified dispatch.
    p_ptr, p_src, p_off = backend.neighbor_csr_pbc(positions, 1.0, max_neighbors=None, cell=cell, pbc=True)
    p_edges, p_edge_off = backend.neighbor_list_pbc(positions, 1.0, max_neighbors=None, cell=cell, pbc=True)
    assert torch.equal(p_ptr[1:] - p_ptr[:-1], torch.full((40,), 39, device=device, dtype=torch.long))
    p_dst = torch.repeat_interleave(torch.arange(40, device=device, dtype=torch.long), p_ptr[1:] - p_ptr[:-1])
    assert torch.equal(torch.stack((p_src, p_dst)), p_edges)
    assert torch.equal(p_off, p_edge_off)

    u_ptr, u_src, u_off = backend.neighbor_csr(positions, 1.0, max_neighbors=None, cell=cell, pbc=True)
    assert torch.equal(u_ptr, p_ptr) and torch.equal(u_src, p_src) and torch.equal(u_off, p_off)

    # Matrix family rejects None with consistent TypeError.
    for fn, kwargs in (
        (backend.neighbor_matrix, {"pbc": False}),
        (backend.neighbor_matrix, {"cell": cell, "pbc": True}),
        (backend.neighbor_matrix_obc, {}),
        (backend.neighbor_matrix_pbc, {"cell": cell, "pbc": True}),
    ):
        with pytest.raises(TypeError) as exc:
            fn(positions, 1.0, max_neighbors=None, **kwargs)
        assert str(exc.value) == _MATRIX_NONE_ERROR

    # Cap validation across variable-length entry points (0, -1, False, True, 3.0).
    for fn, kwargs in (
        (backend.neighbor_list_obc, {}),
        (backend.neighbor_list_pbc, {"cell": cell, "pbc": True}),
        (backend.neighbor_csr_obc, {}),
        (backend.neighbor_csr_pbc, {"cell": cell, "pbc": True}),
    ):
        for bad in (0, -1, False):
            with pytest.raises(ValueError, match="positive neighbor cap"):
                fn(positions, 1.0, max_neighbors=bad, **kwargs)
        with pytest.raises(TypeError):
            fn(positions, 1.0, max_neighbors=3.0, **kwargs)
        res_true = fn(positions, 1.0, max_neighbors=True, **kwargs)
        res_one = fn(positions, 1.0, max_neighbors=1, **kwargs)
        if isinstance(res_true, tuple):
            for t_true, t_one in zip(res_true, res_one):
                assert torch.equal(t_true, t_one)
        else:
            assert torch.equal(res_true, res_one)

    # Empty-input periodic metadata validation still runs with max_neighbors=None.
    empty = torch.zeros((0, 3), device=device, dtype=torch.float32)
    with pytest.raises(ValueError, match="[Cc]ell"):
        backend.neighbor_csr_pbc(empty, 1.0, max_neighbors=None, pbc=True)
    with pytest.raises(ValueError, match="[Cc]ell"):
        backend.neighbor_list_pbc(empty, 1.0, max_neighbors=None, pbc=True)
    e_ptr, e_src, e_off = backend.neighbor_csr(empty, 1.0, max_neighbors=None, pbc=False)
    assert e_ptr.tolist() == [0] and e_src.shape == (0,) and e_off.shape == (0, 3)
