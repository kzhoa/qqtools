"""Unit tests for the lazy ``qqtools.q3g`` facade."""

from __future__ import annotations

import importlib
import sys

import pytest


def test_q3g_lazy_import_does_not_eagerly_load_submodules(monkeypatch):
    for mod_name in (
        "qqtools.q3g",
        "qqtools.o3",
        "qqtools.plugins.qneighbor",
        "qqtools.torch.qscatter",
    ):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)

    q3g = importlib.import_module("qqtools.q3g")
    assert "qqtools.o3" not in sys.modules
    assert "qqtools.plugins.qneighbor" not in sys.modules
    assert "qqtools.torch.qscatter" not in sys.modules
    assert set(q3g.__all__) == {"o3", "neighbor", "scatter"}
    assert {"o3", "neighbor", "scatter"}.issubset(set(dir(q3g)))


def test_q3g_exports_resolve_to_canonical_modules():
    from qqtools import q3g
    from qqtools.q3g import neighbor, o3, scatter

    assert q3g.o3 is o3 is importlib.import_module("qqtools.o3")
    assert q3g.neighbor is neighbor is importlib.import_module("qqtools.plugins.qneighbor")
    assert q3g.scatter is scatter is importlib.import_module("qqtools.torch.qscatter")

    with pytest.raises(AttributeError, match="no attribute 'unknown_attr'"):
        _ = q3g.unknown_attr
