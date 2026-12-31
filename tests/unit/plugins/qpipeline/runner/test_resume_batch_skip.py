from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, IterableDataset, Sampler, SequentialSampler

import qqtools.plugins.qpipeline.runner.runner_utils.common as runner_common
from qqtools.plugins.qpipeline.runner.agent import (
    _can_skip_indices,
    _iter_training_batches,
    _SkipIndicesSampler,
    _validate_training_cursor,
)
from qqtools.plugins.qpipeline.runner.runner_utils.common import _loader_runtime_kwargs
from qqtools.torch.ddp.qbalancedsampler import BalancedBatchSampler
from qqtools.torch.qdataset import qDictDataloader, qDictDataset


class _CountingDataset(Dataset):
    def __init__(self, size: int) -> None:
        self.size = size
        self.calls: list[int] = []

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        self.calls.append(int(idx))
        return {"idx": torch.tensor(idx, dtype=torch.long)}


class _GetItemsDataset(Dataset):
    def __init__(self, size: int) -> None:
        self.size = size
        self.calls: list[list[int]] = []

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int):
        raise AssertionError("Expected __getitems__")

    def __getitems__(self, indices: list[int]) -> list[dict[str, torch.Tensor]]:
        self.calls.append(list(indices))
        return [{"idx": torch.tensor(i, dtype=torch.long)} for i in indices]


class _ListBatchSampler(Sampler[list[int]]):
    def __init__(self, batches: list[list[int]]) -> None:
        self._batches = batches

    def __iter__(self):
        return (list(b) for b in self._batches)

    def __len__(self) -> int:
        return len(self._batches)


class _SimpleIterable(IterableDataset):
    def __init__(self, n: int) -> None:
        self.n = n

    def __iter__(self):
        return ({"idx": torch.tensor([i])} for i in range(self.n))

    def __len__(self) -> int:
        return self.n


def _collate_idx(batch: list[dict[str, torch.Tensor]], calls: list[list[int]]) -> dict[str, torch.Tensor]:
    indices = [int(x["idx"].item()) for x in batch]
    calls.append(indices)
    return {"idx": torch.stack([x["idx"] for x in batch])}


def test_skip_indices_sampler_and_zero_start():
    wrapped = _SkipIndicesSampler(_ListBatchSampler([[0, 1], [2], [3, 4]]), skip=1)
    assert len(wrapped) == 2
    assert list(wrapped) == [[2], [3, 4]]
    assert list(wrapped) == [[2], [3, 4]]  # re-iterable
    assert len(_SkipIndicesSampler(_ListBatchSampler([[0]]), skip=5)) == 0

    loader = DataLoader(_CountingDataset(4), batch_size=2)
    assert [i for i, _ in _iter_training_batches(loader, 0)] == [0, 1]


def test_fast_path_skips_getitem_getitems_collate_and_preserves_boundaries():
    # Standard batched + __getitem__
    ds, collates = _CountingDataset(10), []
    loader = DataLoader(ds, batch_size=2, collate_fn=lambda b: _collate_idx(b, collates))
    assert [(i, b["idx"].tolist()) for i, b in _iter_training_batches(loader, 3)] == [(3, [6, 7]), (4, [8, 9])]
    assert ds.calls == [6, 7, 8, 9] and collates == [[6, 7], [8, 9]]

    # Vectorized __getitems__
    vds, vcollates = _GetItemsDataset(10), []
    vloader = DataLoader(vds, batch_size=2, collate_fn=lambda b: _collate_idx(b, vcollates))
    assert [(i, b["idx"].tolist()) for i, b in _iter_training_batches(vloader, 3)] == [(3, [6, 7]), (4, [8, 9])]
    assert vds.calls == [[6, 7], [8, 9]] and vcollates == [[6, 7], [8, 9]]

    # Unbatched (batch_size=None)
    uds = _CountingDataset(5)
    uloader = DataLoader(uds, batch_size=None, sampler=SequentialSampler(uds))
    assert [(i, int(b["idx"].item())) for i, b in _iter_training_batches(uloader, 3)] == [(3, 3), (4, 4)]
    assert uds.calls == [3, 4]

    # Variable-size BatchSampler & partial tail
    bds, bcollates = _CountingDataset(7), []
    bloader = DataLoader(
        bds,
        batch_sampler=_ListBatchSampler([[0], [1, 2, 3], [4, 5], [6]]),
        collate_fn=lambda b: _collate_idx(b, bcollates),
    )
    assert [(i, b["idx"].tolist()) for i, b in _iter_training_batches(bloader, 2)] == [(2, [4, 5]), (3, [6])]
    assert bds.calls == [4, 5, 6] and bcollates == [[4, 5], [6]]

    tds = _CountingDataset(7)
    tloader = DataLoader(tds, batch_size=3, drop_last=False)
    assert [(i, b["idx"].tolist()) for i, b in _iter_training_batches(tloader, 2)] == [(2, [6])]
    assert tds.calls == [6]


def test_qdictdataloader_balanced_and_distributed_sampler_parity():
    samples = [{"idx": i} for i in range(16)]
    costs = [float((i % 5) + 1) for i in range(16)]

    class _CountingDict(qDictDataset):
        def __init__(self):
            super().__init__(data_list=samples)
            self.calls: list[int] = []

        def get(self, idx):
            self.calls.append(int(idx))
            return super().get(idx)

    s_ref = BalancedBatchSampler(costs, batch_size=2, rank=0, world_size=2, shuffle=True, seed=7, pad=True)
    s_ref.set_epoch(2)
    ref = [
        (i, b["idx"].tolist())
        for i, b in _iter_training_batches(qDictDataloader(_CountingDict(), batch_sampler=s_ref), 0)
    ]

    ds_res = _CountingDict()
    s_res = BalancedBatchSampler(costs, batch_size=2, rank=0, world_size=2, shuffle=True, seed=7, pad=True)
    s_res.set_epoch(2)
    res_loader = qDictDataloader(ds_res, batch_sampler=s_res)
    assert _can_skip_indices(res_loader)
    assert [(i, b["idx"].tolist()) for i, b in _iter_training_batches(res_loader, 2)] == ref[2:]
    assert ds_res.calls == [idx for _, idxs in ref[2:] for idx in idxs]

    for rank in (0, 1):
        d_ref = DistributedSampler(_CountingDict(), num_replicas=2, rank=rank, shuffle=True, seed=42)
        d_ref.set_epoch(1)
        ref_r = [
            (i, b["idx"].tolist())
            for i, b in _iter_training_batches(qDictDataloader(_CountingDict(), batch_size=2, sampler=d_ref), 0)
        ]
        ds_r = _CountingDict()
        d_res = DistributedSampler(ds_r, num_replicas=2, rank=rank, shuffle=True, seed=42)
        d_res.set_epoch(1)
        assert [
            (i, b["idx"].tolist())
            for i, b in _iter_training_batches(qDictDataloader(ds_r, batch_size=2, sampler=d_res), 2)
        ] == ref_r[2:]
        assert ds_r.calls == [idx for _, idxs in ref_r[2:] for idx in idxs]


def test_fallback_for_unsupported_loaders_and_subclass_overrides():
    class _IterSub(DataLoader):
        def __iter__(self):
            return ({"idx": b["idx"], "tag": "iter"} for b in super().__iter__())

    class _DelegateNoDataset(DataLoader):
        def __init__(self, inner: DataLoader):
            self._inner = inner

        def __iter__(self):
            return iter(self._inner)

        def __len__(self):
            return len(self._inner)

    class _GetIterSub(DataLoader):
        def _get_iterator(self):
            return ({"idx": b["idx"], "tag": "get_iter"} for b in super()._get_iterator())

    class _ReversedIdxSub(DataLoader):
        @property
        def _index_sampler(self):
            return list(reversed(list(super()._index_sampler)))

    assert not _can_skip_indices(DataLoader(_SimpleIterable(4), batch_size=None))
    assert not _can_skip_indices([{"idx": torch.tensor([0])}, {"idx": torch.tensor([1])}])

    iter_sub = _IterSub(_CountingDataset(6), batch_size=2)
    assert not _can_skip_indices(iter_sub)
    assert [(i, b["idx"].tolist(), b["tag"]) for i, b in _iter_training_batches(iter_sub, 1)] == [
        (1, [2, 3], "iter"),
        (2, [4, 5], "iter"),
    ]

    deleg = _DelegateNoDataset(DataLoader(_CountingDataset(6), batch_size=2))
    assert not _can_skip_indices(deleg)
    assert [(i, b["idx"].tolist()) for i, b in _iter_training_batches(deleg, 1)] == [(1, [2, 3]), (2, [4, 5])]

    gi_sub = _GetIterSub(_CountingDataset(6), batch_size=2)
    assert not _can_skip_indices(gi_sub)
    assert [(i, b["idx"].tolist(), b["tag"]) for i, b in _iter_training_batches(gi_sub, 1)] == [
        (1, [2, 3], "get_iter"),
        (2, [4, 5], "get_iter"),
    ]

    rev_sub = _ReversedIdxSub(_CountingDataset(8), batch_size=2)
    assert not _can_skip_indices(rev_sub)
    assert [(i, b["idx"].tolist()) for i, b in _iter_training_batches(rev_sub, 1)] == [
        (1, [4, 5]),
        (2, [2, 3]),
        (3, [0, 1]),
    ]


@pytest.mark.parametrize("falsy_in_order", [False, 0, np.bool_(False)])
def test_unordered_workers_ineligible_and_cursor_and_kwargs_guards(monkeypatch, falsy_in_order):
    if "in_order" in runner_common._DATALOADER_INIT_PARAMS:
        assert not _can_skip_indices(
            DataLoader(_CountingDataset(4), batch_size=2, num_workers=1, in_order=falsy_in_order)
        )

    _validate_training_cursor(0, 3)
    _validate_training_cursor(2, 3)
    for bad in (3, -1, True, False, None):
        with pytest.raises(ValueError, match="Invalid training batch cursor"):
            _validate_training_cursor(bad, 3)
    with pytest.raises(ValueError, match="Invalid training batch cursor"):
        _validate_training_cursor(0, 0)

    loader = DataLoader(_CountingDataset(4), batch_size=2, num_workers=0)
    monkeypatch.setattr(
        runner_common,
        "_DATALOADER_INIT_PARAMS",
        frozenset(
            {
                "num_workers",
                "pin_memory",
                "timeout",
                "worker_init_fn",
                "multiprocessing_context",
                "generator",
                "prefetch_factor",
            }
        ),
    )
    kwargs = _loader_runtime_kwargs(loader, include_in_order=True)
    assert "pin_memory_device" not in kwargs and "in_order" not in kwargs and kwargs["prefetch_factor"] is None
