import warnings

import pytest
import torch

import qqtools as qt
from qqtools.torch import qscatter
from qqtools.torch.qscatter import (
    SoftmaxLayout,
    padded_softmax,
    scatter,
    scatter_add,
    scatter_max,
    scatter_mean,
    scatter_min,
    scatter_prod,
    scatter_softmax,
    scatter_sum,
)


def test_top_level_exports():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert qt.SoftmaxLayout is SoftmaxLayout
        assert qt.padded_softmax is padded_softmax
        assert qt.scatter is scatter
        assert qt.scatter_sum is scatter_sum
        assert qt.scatter_add is scatter_add
        assert qt.scatter_add is scatter_sum
        assert qt.scatter_mean is scatter_mean
        assert qt.scatter_min is scatter_min
        assert qt.scatter_max is scatter_max
        assert qt.scatter_prod is scatter_prod
        assert qt.scatter_softmax is scatter_softmax
    assert not [w for w in caught if issubclass(w.category, FutureWarning)]


def test_legacy_softmax_alias_warns_and_forwards():  # QQTOOLS-COMPAT-0040
    torch.manual_seed(0)
    src = torch.randn(6, 3, dtype=torch.float64)
    index = torch.tensor([0, 0, 2, 2, 2, 0], dtype=torch.long)
    expected = scatter_softmax(src, index, dim=0, dim_size=3)

    if "softmax" in qt.__dict__:
        delattr(qt, "softmax")

    with warnings.catch_warnings(record=True) as caught_import:
        warnings.simplefilter("always")
        from qqtools import softmax as top_softmax

    assert top_softmax is qscatter.softmax
    assert qt.softmax is qscatter.softmax
    assert not [w for w in caught_import if issubclass(w.category, FutureWarning)]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = qt.softmax(src, index, dim=0, dim_size=3)
    torch.testing.assert_close(out, expected)
    future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(future_warnings) == 1
    assert "1.6.0" in str(future_warnings[0].message)
    assert "qqtools.scatter_softmax" in str(future_warnings[0].message)

    with warnings.catch_warnings(record=True) as caught_mod:
        warnings.simplefilter("always")
        out_mod = qscatter.softmax(src, index, dim=0, dim_size=3)
    torch.testing.assert_close(out_mod, expected)
    mod_warnings = [w for w in caught_mod if issubclass(w.category, FutureWarning)]
    assert len(mod_warnings) == 1
    assert "1.6.0" in str(mod_warnings[0].message)
    assert "qqtools.scatter_softmax" in str(mod_warnings[0].message)

    with warnings.catch_warnings(record=True) as caught_layout:
        warnings.simplefilter("always")
        layout_out = SoftmaxLayout.from_index(index, dim_size=3, max_pad_ratio=-1.0).softmax(src)
    torch.testing.assert_close(layout_out, expected)
    assert not [w for w in caught_layout if issubclass(w.category, FutureWarning)]


def test_atomic_ops_match_scatter_dispatch():
    torch.manual_seed(0)
    ref = torch.randn(12, 4, dtype=torch.float64) + 2.0
    index = torch.tensor([0, 0, 2, 2, 2, 4, 4, 0, 2, 4, 0, 2], dtype=torch.long)
    dim_size = 5  # index 1 and 3 are empty (isolated nodes)

    for reduce, fn in [
        ("sum", scatter_sum),
        ("add", scatter_add),
        ("mean", scatter_mean),
        ("min", scatter_min),
        ("max", scatter_max),
        ("prod", scatter_prod),
    ]:
        expected = scatter(ref, index, dim=0, dim_size=dim_size, reduce=reduce)
        actual = fn(ref, index, dim=0, dim_size=dim_size)
        torch.testing.assert_close(actual, expected, equal_nan=True)

    # Verify exact numerical semantics on populated & empty slots.
    s_sum = scatter_sum(ref, index, dim=0, dim_size=dim_size)
    torch.testing.assert_close(s_sum[0], ref[index == 0].sum(dim=0))
    torch.testing.assert_close(s_sum[1], torch.zeros(4, dtype=torch.float64))

    s_mean = scatter_mean(ref, index, dim=0, dim_size=dim_size)
    torch.testing.assert_close(s_mean[2], ref[index == 2].mean(dim=0))
    torch.testing.assert_close(s_mean[3], torch.zeros(4, dtype=torch.float64))

    s_min = scatter_min(ref, index, dim=0, dim_size=dim_size)
    torch.testing.assert_close(s_min[4], ref[index == 4].min(dim=0).values)
    assert torch.isposinf(s_min[1]).all()

    s_max = scatter_max(ref, index, dim=0, dim_size=dim_size)
    torch.testing.assert_close(s_max[4], ref[index == 4].max(dim=0).values)
    assert torch.isneginf(s_max[1]).all()

    s_prod = scatter_prod(ref, index, dim=0, dim_size=dim_size)
    torch.testing.assert_close(s_prod[0], ref[index == 0].prod(dim=0))
    torch.testing.assert_close(s_prod[1], torch.ones(4, dtype=torch.float64))


def test_negative_dim_and_default_dim_size():
    ref = torch.randn(3, 6, 2, dtype=torch.float64)
    index = torch.tensor([0, 1, 0, 2, 1, 2], dtype=torch.long)

    out_pos = scatter_sum(ref, index, dim=1)
    out_neg = scatter_sum(ref, index, dim=-2)
    torch.testing.assert_close(out_pos, out_neg)
    assert out_pos.shape == (3, 3, 2)


def test_empty_index_with_explicit_dim_size_preserves_grad():
    ref = torch.empty((0, 4), dtype=torch.float64, requires_grad=True)
    index = torch.empty((0,), dtype=torch.long)

    out_sum = scatter_sum(ref, index, dim=0, dim_size=3)
    assert out_sum.shape == (3, 4)
    assert out_sum.requires_grad
    torch.testing.assert_close(out_sum, torch.zeros(3, 4, dtype=torch.float64))
    out_sum.sum().backward()
    assert ref.grad is not None and ref.grad.shape == (0, 4)

    out_mean = scatter_mean(ref, index, dim=0, dim_size=3)
    assert out_mean.shape == (3, 4)
    torch.testing.assert_close(out_mean, torch.zeros(3, 4, dtype=torch.float64))

    out_sm = scatter_softmax(ref, index, dim=0, dim_size=3)
    assert out_sm.shape == (0, 4)
    assert out_sm.requires_grad


def test_empty_index_without_dim_size_raises():
    ref = torch.empty((0, 4))
    index = torch.empty((0,), dtype=torch.long)
    with pytest.raises(ValueError, match="dim_size must be provided"):
        scatter_sum(ref, index, dim=0)


def test_invalid_dim_and_reduce_raise():
    ref = torch.randn(4, 2)
    index = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    with pytest.raises(IndexError):
        scatter_sum(ref, index, dim=3, dim_size=2)
    with pytest.raises(ValueError, match="invalid `reduce`"):
        scatter(ref, index, dim=0, dim_size=2, reduce="unknown")


def test_softmax_values_and_gradients():
    torch.manual_seed(42)
    src = torch.randn(8, 3, dtype=torch.float64, requires_grad=True)
    index = torch.tensor([0, 0, 0, 2, 2, 2, 2, 2], dtype=torch.long)

    out = scatter_softmax(src, index, dim=0, dim_size=4)
    torch.testing.assert_close(out[:3], torch.softmax(src[:3], dim=0), atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(out[3:], torch.softmax(src[3:], dim=0), atol=1e-7, rtol=1e-7)

    assert torch.autograd.gradcheck(lambda x: scatter_softmax(x, index, dim=0, dim_size=4), (src,))
    assert torch.autograd.gradcheck(lambda x: scatter_sum(x, index, dim=0, dim_size=4), (src,))
    assert torch.autograd.gradcheck(lambda x: scatter_mean(x, index, dim=0, dim_size=4), (src,))


def test_padded_softmax_values_isolated_nodes_and_gradients():
    torch.manual_seed(7)
    # Group 0: 2 items, Group 1: empty (isolated), Group 2: 3 items, Group 3: 1 item
    index = torch.tensor([2, 0, 2, 3, 0, 2], dtype=torch.long)
    slot = torch.tensor([0, 0, 1, 0, 1, 2], dtype=torch.long)
    src = torch.randn(6, 2, 3, dtype=torch.float64, requires_grad=True)

    actual = padded_softmax(src, index, slot, dim_size=4, max_degree=3)
    expected = scatter_softmax(src, index, dim=0, dim_size=4)
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-7)
    assert torch.isfinite(actual).all()
    assert torch.autograd.gradcheck(lambda x: padded_softmax(x, index, slot, dim_size=4, max_degree=3), (src,))

    # Empty input preserves shape and autograd.
    empty_src = torch.empty((0, 4), dtype=torch.float64, requires_grad=True)
    empty_idx = torch.empty((0,), dtype=torch.long)
    empty_out = padded_softmax(empty_src, empty_idx, empty_idx, dim_size=3, max_degree=2)
    assert empty_out.shape == (0, 4)
    assert empty_out.requires_grad


def test_softmax_layout_uniform_sorted_and_unsorted():
    torch.manual_seed(11)
    dst_sorted = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=torch.long)
    layout_sorted = SoftmaxLayout.from_index(dst_sorted, dim_size=3)
    assert layout_sorted.strategy == "uniform"
    assert layout_sorted.order is None
    assert layout_sorted.inverse_order is None

    src_s = torch.randn(9, 4, dtype=torch.float64, requires_grad=True)
    torch.testing.assert_close(
        layout_sorted.softmax(src_s),
        scatter_softmax(src_s, dst_sorted, dim=0, dim_size=3),
        atol=1e-7,
        rtol=1e-7,
    )
    assert torch.autograd.gradcheck(layout_sorted.softmax, (src_s,))

    perm = torch.tensor([4, 0, 7, 1, 6, 3, 8, 2, 5], dtype=torch.long)
    dst_unsorted = dst_sorted[perm]
    layout_unsorted = SoftmaxLayout.from_index(dst_unsorted, dim_size=3)
    assert layout_unsorted.strategy == "uniform"
    assert layout_unsorted.order is not None
    assert layout_unsorted.inverse_order is not None

    src_u = src_s.detach()[perm].requires_grad_(True)
    torch.testing.assert_close(
        layout_unsorted.softmax(src_u),
        scatter_softmax(src_u, dst_unsorted, dim=0, dim_size=3),
        atol=1e-7,
        rtol=1e-7,
    )
    assert torch.autograd.gradcheck(layout_unsorted.softmax, (src_u,))


def test_softmax_layout_padded_and_scatter_fallback():
    torch.manual_seed(13)
    # Non-uniform with isolated node 1; N=4, K_max=3, E=6 -> ratio = 12/6 = 2.0 <= 4.0 -> "padded"
    dst = torch.tensor([2, 0, 3, 2, 0, 2], dtype=torch.long)
    layout_pad = SoftmaxLayout.from_index(dst, dim_size=4)
    assert layout_pad.strategy == "padded"
    assert layout_pad.slot is not None

    src = torch.randn(6, 5, dtype=torch.float64, requires_grad=True)
    torch.testing.assert_close(
        layout_pad.softmax(src),
        scatter_softmax(src, dst, dim=0, dim_size=4),
        atol=1e-7,
        rtol=1e-7,
    )
    assert torch.autograd.gradcheck(layout_pad.softmax, (src,))

    # Tight max_pad_ratio forces fallback to "scatter".
    layout_scatter = SoftmaxLayout.from_index(dst, dim_size=4, max_pad_ratio=1.5)
    assert layout_scatter.strategy == "scatter"
    assert layout_scatter.slot is None
    torch.testing.assert_close(
        layout_scatter.softmax(src),
        scatter_softmax(src, dst, dim=0, dim_size=4),
        atol=1e-7,
        rtol=1e-7,
    )

    # Empty index and validation errors.
    empty_idx = torch.empty((0,), dtype=torch.long)
    layout_empty = SoftmaxLayout.from_index(empty_idx, dim_size=3)
    assert layout_empty.strategy == "scatter"
    empty_src = torch.empty((0, 4), dtype=torch.float64, requires_grad=True)
    out_empty = layout_empty.softmax(empty_src)
    assert out_empty.shape == (0, 4) and out_empty.requires_grad

    with pytest.raises(ValueError, match="dim_size must be provided"):
        SoftmaxLayout.from_index(empty_idx)
    with pytest.raises(ValueError, match="1-D index tensor"):
        SoftmaxLayout.from_index(torch.zeros((2, 2), dtype=torch.long), dim_size=2)


def test_int32_index_matches_int64_forward_and_backward():
    torch.manual_seed(21)
    idx32 = torch.tensor([2, 0, 2, 2, 0, 1], dtype=torch.int32)
    idx64 = idx32.long()
    weights = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64)

    for fn in [
        lambda x, idx: scatter_sum(x, idx, dim=0, dim_size=3),
        lambda x, idx: scatter_mean(x, idx, dim=0, dim_size=3),
        lambda x, idx: scatter_min(x, idx, dim=0, dim_size=3),
        lambda x, idx: scatter_max(x, idx, dim=0, dim_size=3),
        lambda x, idx: scatter_prod(x, idx, dim=0, dim_size=3),
    ]:
        x32 = (torch.randn(6, 2, dtype=torch.float64) + 2.0).requires_grad_(True)
        x64 = x32.detach().clone().requires_grad_(True)
        y32 = fn(x32, idx32)
        y64 = fn(x64, idx64)
        torch.testing.assert_close(y32, y64)
        (y32 * weights).sum().backward()
        (y64 * weights).sum().backward()
        torch.testing.assert_close(x32.grad, x64.grad)

    # Softmax and SoftmaxLayout scatter fallback with int32 index
    edge_w = torch.randn(6, 2, dtype=torch.float64)
    for use_layout in [False, True]:
        x32 = torch.randn(6, 2, dtype=torch.float64, requires_grad=True)
        x64 = x32.detach().clone().requires_grad_(True)
        if use_layout:
            y32 = SoftmaxLayout.from_index(idx32, dim_size=3, max_pad_ratio=0.0).softmax(x32)
            y64 = SoftmaxLayout.from_index(idx64, dim_size=3, max_pad_ratio=0.0).softmax(x64)
        else:
            y32 = scatter_softmax(x32, idx32, dim=0, dim_size=3)
            y64 = scatter_softmax(x64, idx64, dim=0, dim_size=3)
        torch.testing.assert_close(y32, y64)
        (y32 * edge_w).sum().backward()
        (y64 * edge_w).sum().backward()
        torch.testing.assert_close(x32.grad, x64.grad)


def test_softmax_layout_oob_index_and_length_mismatch_raise():
    oob = torch.tensor([0, 1, 2, 2], dtype=torch.long)
    with pytest.raises(ValueError, match="index values must be in"):
        SoftmaxLayout.from_index(oob, dim_size=2)

    empty_idx = torch.empty((0,), dtype=torch.long)
    non_empty_src = torch.randn(3, 2)
    with pytest.raises(ValueError, match="src.size"):
        scatter_softmax(non_empty_src, empty_idx, dim=0, dim_size=2)

    layout = SoftmaxLayout.from_index(empty_idx, dim_size=2)
    with pytest.raises(ValueError, match="src.shape\\[0\\]"):
        layout.softmax(non_empty_src)

    # Reject non-integer index dtypes (float / bool) instead of silently truncating.
    for bad_idx in [torch.tensor([0.2, 0.9]), torch.tensor([True, False])]:
        with pytest.raises(TypeError, match="int32 or int64"):
            scatter_sum(torch.ones(2, 2), bad_idx, dim=0, dim_size=2)
        with pytest.raises(TypeError, match="int32 or int64"):
            SoftmaxLayout.from_index(bad_idx, dim_size=2)


def test_fp16_large_group_no_overflow():
    n = 65536
    index = torch.zeros(n, dtype=torch.long)
    ones = torch.ones(n, 2, dtype=torch.float16)
    mean_out = scatter_mean(ones, index, dim=0, dim_size=1)
    assert mean_out.dtype == torch.float16
    assert torch.isfinite(mean_out).all()
    torch.testing.assert_close(mean_out, torch.ones(1, 2, dtype=torch.float16))

    zeros = torch.zeros(n, 2, dtype=torch.float16)
    sm_scatter = scatter_softmax(zeros, index, dim=0, dim_size=1)
    assert sm_scatter.dtype == torch.float16
    assert torch.isfinite(sm_scatter).all()
    torch.testing.assert_close(sm_scatter.float().sum(dim=0), torch.ones(2), atol=1e-2, rtol=1e-2)

    sm_uniform = SoftmaxLayout.from_index(index, dim_size=1).softmax(zeros)
    torch.testing.assert_close(sm_scatter, sm_uniform, atol=1e-4, rtol=1e-4)


def test_noncontiguous_and_scatter_fallback_gradcheck():
    torch.manual_seed(31)
    base = torch.randn(4, 6, 3, dtype=torch.float64).transpose(0, 1)  # (6, 4, 3) non-contiguous
    src = base.detach().requires_grad_(True)
    dst = torch.tensor([2, 0, 3, 2, 0, 2], dtype=torch.long)

    # Exact threshold boundary: dim_size * max_degree / E == 2.0 -> padded; max_pad_ratio <= 0 -> scatter
    assert SoftmaxLayout.from_index(dst, dim_size=4, max_pad_ratio=2.0).strategy == "padded"
    layout_fb = SoftmaxLayout.from_index(dst, dim_size=4, max_pad_ratio=-1.0)
    assert layout_fb.strategy == "scatter"
    assert torch.autograd.gradcheck(layout_fb.softmax, (src,))
