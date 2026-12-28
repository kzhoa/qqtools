"""Unit contract tests for uncapped radius search helpers and CPU backend."""

from __future__ import annotations

import pytest
import torch

from qqtools.plugins.qneighbor import cpu
from qqtools.plugins.qneighbor._boundary import checked_uncapped_row_ptr, normalize_max_neighbors

_INT64_MAX = (1 << 63) - 1
_MATRIX_TYPE_ERROR = (
    "neighbor_matrix requires a positive integer max_neighbors. "
    "Use neighbor_csr or neighbor_list for uncapped radius search."
)


class _IndexLike:
    def __init__(self, value: int) -> None:
        self._value = value

    def __index__(self) -> int:
        return self._value


def _csr_to_coo(row_ptr: torch.Tensor, edge_src: torch.Tensor) -> torch.Tensor:
    n = row_ptr.shape[0] - 1
    dst = torch.repeat_interleave(
        torch.arange(n, device=row_ptr.device, dtype=torch.long),
        row_ptr[1:] - row_ptr[:-1],
    )
    return torch.stack((edge_src, dst))


def test_normalize_max_neighbors_valid_and_none():
    assert normalize_max_neighbors(None, allow_none=True) is None
    assert normalize_max_neighbors(1, allow_none=True) == 1
    assert normalize_max_neighbors(1, allow_none=False) == 1
    assert normalize_max_neighbors(32, allow_none=False) == 32
    assert normalize_max_neighbors(True, allow_none=True) == 1
    assert normalize_max_neighbors(True, allow_none=False) == 1
    assert normalize_max_neighbors(_IndexLike(7), allow_none=True) == 7

    with pytest.raises(TypeError, match=r"^neighbor_matrix requires a positive integer max_neighbors\.") as exc:
        normalize_max_neighbors(None, allow_none=False)
    assert str(exc.value) == _MATRIX_TYPE_ERROR


@pytest.mark.parametrize("bad_value", [False, 0, -1, -100, _IndexLike(0), _IndexLike(-3)])
def test_normalize_max_neighbors_rejects_nonpositive(bad_value):
    with pytest.raises(ValueError, match="positive neighbor cap"):
        normalize_max_neighbors(bad_value, allow_none=True)
    with pytest.raises(ValueError, match="positive neighbor cap"):
        normalize_max_neighbors(bad_value, allow_none=False)


@pytest.mark.parametrize("bad_type", [3.0, 1.5, "32", object()])
def test_normalize_max_neighbors_rejects_non_indexable(bad_type):
    with pytest.raises(TypeError):
        normalize_max_neighbors(bad_type, allow_none=True)


def test_checked_uncapped_row_ptr_basic_and_validation():
    empty = torch.empty(0, dtype=torch.int32)
    row_ptr, total = checked_uncapped_row_ptr(empty, has_offsets=False)
    assert row_ptr.tolist() == [0] and row_ptr.dtype == torch.long and total == 0

    zeros = torch.zeros(5, dtype=torch.int32)
    row_ptr, total = checked_uncapped_row_ptr(zeros, has_offsets=True)
    assert row_ptr.tolist() == [0, 0, 0, 0, 0, 0] and total == 0

    counts = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
    row_ptr, total = checked_uncapped_row_ptr(counts, has_offsets=False)
    assert row_ptr.tolist() == [0, 2, 2, 5, 6] and row_ptr.dtype == torch.long and total == 6

    with pytest.raises(ValueError, match="nonnegative"):
        checked_uncapped_row_ptr(torch.tensor([1, -1, 2], dtype=torch.int64), has_offsets=False)

    with pytest.raises(ValueError, match="1D integer"):
        checked_uncapped_row_ptr(torch.zeros((2, 2), dtype=torch.int64), has_offsets=False)

    with pytest.raises(ValueError, match="1D integer"):
        checked_uncapped_row_ptr(torch.zeros(3, dtype=torch.float32), has_offsets=False)

    with pytest.raises(ValueError, match="nonnegative max_edges"):
        checked_uncapped_row_ptr(counts, has_offsets=False, max_edges=-1)
    with pytest.raises(ValueError, match="nonnegative max_edges"):
        checked_uncapped_row_ptr(empty, has_offsets=False, max_edges=-1)
    with pytest.raises(TypeError):
        checked_uncapped_row_ptr(empty, has_offsets=False, max_edges=3.0)


@pytest.mark.parametrize(
    "has_offsets,limit",
    [
        (False, _INT64_MAX // 16),
        (True, _INT64_MAX // 24),
    ],
)
def test_checked_uncapped_row_ptr_int64_boundary_and_slow_path(has_offsets, limit):
    # Single element above effective limit fails immediately.
    with pytest.raises(OverflowError):
        checked_uncapped_row_ptr(torch.tensor([limit + 1], dtype=torch.long), has_offsets=has_offsets)

    # n * max_c > limit enters the exact chunked sum path and succeeds when exact sum == limit.
    fit = torch.tensor([limit, 0], dtype=torch.long)
    row_ptr, total = checked_uncapped_row_ptr(fit, has_offsets=has_offsets)
    assert total == limit and row_ptr.tolist() == [0, limit, limit]

    # Same slow path raises OverflowError when exact sum exceeds limit by 1.
    over = torch.tensor([limit, 1], dtype=torch.long)
    with pytest.raises(OverflowError):
        checked_uncapped_row_ptr(over, has_offsets=has_offsets)


def test_checked_uncapped_row_ptr_max_edges_slow_path():
    # n * max_c = 12 > max_edges = 10 -> chunked exact check.
    row_ptr, total = checked_uncapped_row_ptr(torch.tensor([6, 4], dtype=torch.long), has_offsets=False, max_edges=10)
    assert row_ptr.tolist() == [0, 6, 10] and total == 10

    with pytest.raises(OverflowError):
        checked_uncapped_row_ptr(torch.tensor([6, 6], dtype=torch.long), has_offsets=False, max_edges=10)


def test_cpu_neighbor_matrix_rejects_none():
    pos = torch.zeros((4, 3), dtype=torch.float64)
    cell = torch.eye(3, dtype=torch.float64) * 5.0

    for fn, kwargs in (
        (cpu.neighbor_matrix_obc, {}),
        (cpu.neighbor_matrix_pbc, {"cell": cell, "pbc": True}),
        (cpu.neighbor_matrix, {"pbc": False}),
        (cpu.neighbor_matrix, {"cell": cell, "pbc": True}),
    ):
        with pytest.raises(TypeError) as exc:
            fn(pos, 1.5, max_neighbors=None, **kwargs)
        assert str(exc.value) == _MATRIX_TYPE_ERROR


def test_cpu_uncapped_contract_coo_equals_csr_and_meta_safe_empty():
    pos = torch.zeros((40, 3), dtype=torch.float64)
    cell = torch.eye(3, dtype=torch.float64) * 10.0

    # OBC: degree 39 > default cap 32.
    ptr, src = cpu.neighbor_csr_obc(pos, 1.0, max_neighbors=None)
    edges = cpu.neighbor_list_obc(pos, 1.0, max_neighbors=None)
    assert torch.equal(ptr[1:] - ptr[:-1], torch.full((40,), 39, dtype=torch.long))
    assert torch.equal(_csr_to_coo(ptr, src), edges)
    # Deterministic across repeated calls.
    ptr2, src2 = cpu.neighbor_csr_obc(pos, 1.0, max_neighbors=None)
    assert torch.equal(ptr, ptr2) and torch.equal(src, src2)

    # PBC & unified dispatch.
    p_ptr, p_src, p_off = cpu.neighbor_csr_pbc(pos, 1.0, max_neighbors=None, cell=cell, pbc=True)
    p_edges, p_edge_off = cpu.neighbor_list_pbc(pos, 1.0, max_neighbors=None, cell=cell, pbc=True)
    assert torch.equal(p_ptr[1:] - p_ptr[:-1], torch.full((40,), 39, dtype=torch.long))
    assert torch.equal(_csr_to_coo(p_ptr, p_src), p_edges)
    assert torch.equal(p_off, p_edge_off)

    u_ptr, u_src, u_off = cpu.neighbor_csr(pos, 1.0, max_neighbors=None, cell=cell, pbc=True)
    u_edges, u_edge_off = cpu.neighbor_list(pos, 1.0, max_neighbors=None, cell=cell, pbc=True)
    assert torch.equal(u_ptr, p_ptr) and torch.equal(u_src, p_src) and torch.equal(u_off, p_off)
    assert torch.equal(_csr_to_coo(u_ptr, u_src), u_edges)
    assert torch.equal(u_off, u_edge_off)

    # Invalid caps consistently rejected on uncapped-capable entry points.
    for bad in (False, 0, -1):
        with pytest.raises(ValueError, match="positive neighbor cap"):
            cpu.neighbor_csr_obc(pos, 1.0, max_neighbors=bad)
        with pytest.raises(ValueError, match="positive neighbor cap"):
            cpu.neighbor_list_obc(pos, 1.0, max_neighbors=bad)
    with pytest.raises(TypeError):
        cpu.neighbor_csr_obc(pos, 1.0, max_neighbors=3.0)

    # Empty CPU uncapped outputs remain on CPU even under torch.device("meta").
    empty = torch.empty((0, 3), dtype=torch.float64)
    with torch.device("meta"):
        e_obc = cpu.neighbor_list_obc(empty, 1.0, max_neighbors=None)
        e_pbc, o_pbc = cpu.neighbor_list_pbc(empty, 1.0, max_neighbors=None, cell=cell, pbc=True)
        r_obc, s_obc = cpu.neighbor_csr_obc(empty, 1.0, max_neighbors=None)
        r_pbc, s_pbc, co_pbc = cpu.neighbor_csr_pbc(empty, 1.0, max_neighbors=None, cell=cell, pbc=True)
    assert e_obc.device == torch.device("cpu") and e_obc.shape == (2, 0)
    assert e_pbc.device == o_pbc.device == torch.device("cpu") and e_pbc.shape == (2, 0) and o_pbc.shape == (0, 3)
    assert r_obc.device == s_obc.device == torch.device("cpu") and r_obc.tolist() == [0]
    assert r_pbc.device == s_pbc.device == co_pbc.device == torch.device("cpu") and r_pbc.tolist() == [0]
