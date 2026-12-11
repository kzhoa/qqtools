# QQTOOLS-COMPAT-0033
import importlib
import sys
import warnings

import pytest

import qqtools as qt
from qqtools.torch.qdataset import qData, qDictDataloader, qDictDataset, qLmdbDataset, qLmdbDatasetBase
from qqtools.torch.qdataset.qbalanceddataset import _BalancedDatasetProvider


@pytest.mark.parametrize(
    "legacy_module, expected_attr, expected_obj",
    [
        ("qqtools.torch.qlmdbdataset", "qLmdbDataset", qLmdbDataset),
        ("qqtools.torch.qlmdbdataset", "qLmdbDatasetBase", qLmdbDatasetBase),
        ("qqtools.torch.qbalanceddataset", "_BalancedDatasetProvider", _BalancedDatasetProvider),
    ],
)
def test_legacy_dataset_module_shims_warn_and_forward(legacy_module, expected_attr, expected_obj):
    sys.modules.pop(legacy_module, None)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            module = importlib.import_module(legacy_module)
        assert getattr(module, expected_attr) is expected_obj
        future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
        assert future_warnings, f"Expected FutureWarning when importing {legacy_module}"
        assert "1.6.0" in str(future_warnings[0].message)
        assert "qqtools.torch.qdataset" in str(future_warnings[0].message)
    finally:
        sys.modules.pop(legacy_module, None)


def test_canonical_dataset_imports_emit_no_deprecation_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert qt.qDictDataset is qDictDataset
        assert qt.qDictDataloader is qDictDataloader
        assert qt.qData is qData
        assert qt.qLmdbDataset is qLmdbDataset
    assert not [w for w in caught if issubclass(w.category, FutureWarning)]
