"""Small CPU examples for the public kNN contract."""

import pytest
import torch

from qqtools.plugins.qneighbor import cpu


def test_ranked_open_slots_and_coo():
    pos = torch.tensor([[0.0, 0, 0], [2.0, 0, 0], [0.0, 0, 0], [-2.0, 0, 0]])
    batch = torch.tensor([0, 0, 1, 0])
    ids, counts = cpu.knn_matrix_obc(pos, 3, batch, fill_value=0)
    assert ids.tolist() == [[1, 3, 0], [0, 3, 0], [0, 0, 0], [0, 1, 0]]
    assert counts.tolist() == [2, 2, 0, 2]
    edges, offsets = cpu.knn_list(pos, 3, batch)
    assert edges.tolist() == [[1, 3, 0, 3, 0, 1], [0, 0, 1, 1, 3, 3]]
    assert not offsets.any()


def test_dense_open_kth_ties_and_coordinate_overflow():
    x = torch.zeros(65, 3, dtype=torch.float64)
    assert cpu.knn_matrix_obc(x, 3)[0][0].tolist() == [1, 2, 3]
    x[:, 0] = torch.arange(65, dtype=x.dtype) * 1e200
    with pytest.raises(OverflowError):
        cpu.knn_list_obc(x, 3)


def test_periodic_self_images():
    pos = torch.zeros(1, 3)
    ids, shifts, counts = cpu.knn_matrix(pos, 3, cell=torch.eye(3), pbc=torch.tensor([True, False, False]))
    assert ids.tolist() == [[0, 0, 0]]
    assert shifts.tolist() == [[[-1, 0, 0], [1, 0, 0], [-2, 0, 0]]]
    assert counts.tolist() == [3]
