"""Explicit qneighbor implementations for cross-backend tests."""

import importlib
import importlib.util

import pytest
import torch


@pytest.fixture(
    params=[
        "cpu",
        *[
            pytest.param(
                name,
                marks=[
                    pytest.mark.gpu,
                    pytest.mark.skipif(
                        not torch.cuda.is_available() or importlib.util.find_spec(name) is None,
                        reason=f"CUDA and {name} required",
                    ),
                ],
            )
            for name in ("warp", "triton")
        ],
    ]
)
def knn_backend(request):
    device = "cpu" if request.param == "cpu" else "cuda"
    namespace = "cpu" if device == "cpu" else f"cuda.{request.param}"
    return importlib.import_module(f"qqtools.plugins.qneighbor.{namespace}"), device
