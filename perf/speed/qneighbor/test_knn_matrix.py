"""Fixed shape output and CUDA Graph replay."""

import importlib.util

import pytest
import torch


@pytest.mark.parametrize("n", [0, 1, 2])
def test_open_padding(knn_backend, n):
    api, device = knn_backend
    pos = torch.zeros(n, 3, device=device)
    ids, shifts, counts = api.knn_matrix(pos, 3, fill_value=42)
    assert ids.shape == (n, 3) and shifts.shape == (n, 3, 3)
    assert counts.tolist() == [n - 1] * n
    assert not shifts.any() and torch.all(ids[:, max(0, n - 1) :] == 42)
    edges, offsets = api.knn_list(pos, 3)
    assert edges.shape == (2, n * (n - 1)) and offsets.shape == (edges.shape[1], 3)
    assert not offsets.any()
    torch.testing.assert_close(edges, api.knn_list_obc(pos, 3))


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("warp") is None, reason="CUDA and Warp required"
)
@pytest.mark.parametrize("dtype,n", [(torch.float32, 40), (torch.float64, 40), (torch.float64, 8200)])
def test_warp_replay(dtype, n):
    from qqtools.plugins.qneighbor.cuda.warp import knn_matrix_obc

    x = torch.arange(3 * n, device="cuda", dtype=dtype).reshape(-1, 3)
    labels = torch.arange(2, device="cuda").repeat_interleave(n // 2)
    run = lambda: knn_matrix_obc(x, 16, labels, validate=False, num_graphs=2)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    x[0].copy_(x[15])
    graph.replay()
    torch.testing.assert_close(result, knn_matrix_obc(x, 16, labels))
