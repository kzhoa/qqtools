# QQTOOLS-COMPAT-0036
import importlib
import sys
import warnings

import qqtools as qt
from qqtools.torch.nn import DoNothing, Donothing, donothing, get_nonlinear, qMLP
from qqtools.torch.qscatter import scatter, scatter_mean, scatter_sum


def _reset_nn_shim():
    sys.modules.pop("qqtools.nn", None)
    if "nn" in qt.__dict__:
        delattr(qt, "nn")


def test_qqtools_nn_import_warns_and_forwards():
    _reset_nn_shim()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            module = importlib.import_module("qqtools.nn")
        assert module.qMLP is qMLP
        assert module.DoNothing is DoNothing
        assert module.Donothing is Donothing
        assert module.donothing is donothing
        assert module.get_nonlinear is get_nonlinear
        assert module.scatter is scatter
        assert module.scatter_mean is scatter_mean
        assert module.scatter_sum is scatter_sum
        future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
        assert future_warnings, "Expected FutureWarning when importing qqtools.nn"
        assert "1.5.0" in str(future_warnings[0].message)
        assert "qqtools.torch.nn" in str(future_warnings[0].message)
    finally:
        _reset_nn_shim()


def test_root_attr_access_matches_qqtools_nn_shim():
    _reset_nn_shim()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            attr_mod = qt.nn
        import_mod = importlib.import_module("qqtools.nn")
        assert attr_mod is import_mod
        assert attr_mod.qMLP is qMLP
        assert attr_mod.scatter is scatter
        future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
        assert future_warnings, "Expected FutureWarning on qt.nn attribute access"
        assert "1.5.0" in str(future_warnings[0].message)
    finally:
        _reset_nn_shim()


def test_canonical_torch_nn_imports_emit_no_deprecation_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mod_nn = importlib.import_module("qqtools.torch.nn")
        mod_scatter = importlib.import_module("qqtools.torch.qscatter")
        assert mod_nn.qMLP is qMLP
        assert mod_nn.DoNothing is DoNothing
        assert mod_scatter.scatter is scatter
    assert not [w for w in caught if issubclass(w.category, FutureWarning)]
