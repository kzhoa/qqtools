"""Exact open kNN against exhaustive stable ordering."""

import pytest
import torch


@pytest.mark.parametrize("k", [1, 3, 255, 256, 257, 1024])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_exhaustive(knn_backend, k, dtype):
    api, device = knn_backend
    pos = torch.randint(-3, 4, (310, 3), generator=torch.Generator().manual_seed(10)).to(dtype)
    pos[::7] = 0
    pos[1, 0] = 1e12
    labels = torch.zeros(len(pos), dtype=torch.long)
    labels[::11] = 3
    labels[-1] = 2
    d = (pos.double()[:, None] - pos.double()).square().sum(-1)
    d[labels[:, None] != labels] = torch.inf
    d.fill_diagonal_(torch.inf)
    order = d.argsort(dim=1, stable=True)[:, :k]
    dst, rank = torch.isfinite(d.gather(1, order)).nonzero(as_tuple=True)
    expected = torch.stack((order[dst, rank], dst))
    pos, labels = pos.to(device).requires_grad_(), labels.to(device)
    edges = api.knn_list_obc(pos, k, labels)
    assert edges.device == pos.device and not edges.requires_grad
    torch.testing.assert_close(edges.cpu(), expected)
    ids, counts = api.knn_matrix_obc(pos, k, labels, fill_value=0)
    assert ids.shape == (len(pos), k)
    assert ids.dtype == counts.dtype == torch.int32
    valid = torch.arange(k, device=device)[None, :] < counts[:, None]
    torch.testing.assert_close(ids[valid].long(), edges[0])
    torch.testing.assert_close(valid.nonzero()[:, 0], edges[1])
    assert not ids[~valid].any()


def test_invalid_inputs(knn_backend):
    api, device = knn_backend
    pos = torch.zeros(2, 3, device=device)
    for k in (True, 0, -1, 1025, 2.5):
        with pytest.raises((ValueError, TypeError)):
            api.knn_list_obc(pos, k)
    for bad in (pos.half(), pos[:, 1:], pos + torch.nan):
        with pytest.raises(ValueError):
            api.knn_list_obc(bad, 1)
    for batch in (torch.tensor([-1, 0]), torch.tensor([1.0, 2.0]), torch.tensor([1])):
        with pytest.raises(ValueError):
            api.knn_list_obc(pos, 1, batch.to(device))
    with pytest.raises(OverflowError):
        api.knn_list_obc(torch.arange(65, device=device, dtype=torch.float64)[:, None].expand(-1, 3) * 1e200, 1)
    with pytest.raises(OverflowError):
        api.knn_matrix_obc(pos, 1, fill_value=2**31)
    with pytest.raises(ValueError):
        api.knn_matrix_obc(pos, 1, torch.tensor([0, 2], device=device), num_graphs=2)


def test_all_coincident_tree_and_tile_ties(knn_backend):
    api, device = knn_backend
    x = torch.zeros(270, 3, device=device)
    ids, counts = api.knn_matrix_obc(x, 3)
    assert ids[:4].tolist() == [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]
    assert (ids[4:] == torch.arange(3, device=device)).all()
    assert (counts == 3).all()


def test_index_limit_before_allocation(knn_backend):
    api, device = knn_backend
    positions = torch.zeros(1, 3, device=device).expand(2**21, 3)
    with pytest.raises(OverflowError, match="indexing"):
        api.knn_matrix_obc(positions, 1024)


def test_supported_index_boundary(knn_backend, monkeypatch):
    from qqtools.plugins.qneighbor import _knn

    api, device = knn_backend
    monkeypatch.setattr(_knn, "MAX_SLOTS", 12)
    x = torch.zeros(4, 3, device=device)
    assert api.knn_matrix_obc(x, 3)[0].shape == (4, 3)
    with pytest.raises(OverflowError, match="indexing"):
        api.knn_matrix_obc(x, 4)


@pytest.mark.parametrize("n", [31, 64, 65, 128, 129, 4095, 4096, 4103])
def test_group_boundaries_and_spatial_ties(knn_backend, n):
    api, device = knn_backend
    # Block boundaries cross graphs. Ties must use original source IDs
    # even when the Morton sort visits a higher-index candidate first.
    labels = torch.zeros(n + 5, dtype=torch.long)
    labels[:: n // 4][:5] = 2
    x = torch.randint(-10, 11, (n + 5, 3), generator=torch.Generator().manual_seed(91)).double()
    x[1:7] = 0
    rows = torch.tensor([0, 1, 3, n // 2, n - 1, n + 4])
    d = (x[rows, None] - x).square().sum(2)
    d[labels[rows, None] != labels] = torch.inf
    d[torch.arange(len(rows)), rows] = torch.inf
    expected = d.argsort(dim=1, stable=True)[:, :17]
    expected[d.gather(1, expected) == torch.inf] = -1
    pos, batch = x.to(device), labels.to(device)
    ids, counts = api.knn_matrix_obc(pos, 17, batch)
    torch.testing.assert_close(ids.cpu()[rows].long(), expected)
    edges = api.knn_list_obc(pos, 17, batch)
    target, rank = (torch.arange(17, device=device) < counts[:, None]).nonzero(as_tuple=True)
    torch.testing.assert_close(edges, torch.stack((ids[target, rank].long(), target)))


@pytest.mark.parametrize("n,k", [(64, 16), (300, 32), (300, 128), (4200, 32), (4200, 128)])
def test_fp32_safe_range_obc(knn_backend, n, k):
    api, device = knn_backend
    pos_cpu = torch.randn((n, 3), generator=torch.Generator().manual_seed(77), dtype=torch.float32) * 10.0
    pos = pos_cpu.to(device)
    ids, counts = api.knn_matrix_obc(pos, k)
    assert (counts == k).all()
    rows = torch.linspace(0, n - 1, min(n, 32)).long()
    p64 = pos_cpu.double()
    d64 = (p64[rows, None] - p64[None, :]).square().sum(-1)
    d64[torch.arange(len(rows)), rows] = torch.inf
    ref_d2 = d64.topk(k, dim=1, largest=False).values
    got_d2 = (p64[rows, None] - p64[ids.cpu()[rows].long()]).square().sum(-1)
    assert float((got_d2.sqrt() - ref_d2.sqrt()).abs().max()) < 1e-5
    edges = api.knn_list_obc(pos, k)
    target = torch.arange(n, device=device).repeat_interleave(k)
    torch.testing.assert_close(edges, torch.stack((ids.reshape(-1).long(), target)))
