import warnings

import torch

import qqtools as qt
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


def test_softmax_layout_method_matches_scatter_softmax():
    torch.manual_seed(0)
    src = torch.randn(6, 3, dtype=torch.float64)
    index = torch.tensor([0, 0, 2, 2, 2, 0], dtype=torch.long)
    expected = scatter_softmax(src, index, dim=0, dim_size=3)
    layout_out = SoftmaxLayout.from_index(index, dim_size=3, max_pad_ratio=-1.0).softmax(src)
    torch.testing.assert_close(layout_out, expected)
