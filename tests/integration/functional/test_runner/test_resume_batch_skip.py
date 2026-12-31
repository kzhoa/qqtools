from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import lmdb
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from qqtools.plugins.qpipeline.runner.agent import RunningAgent
from qqtools.plugins.qpipeline.runner.contracts import EventListenerBindings, ObserverBindings
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig, RunMode, RunningState
from qqtools.plugins.qpipeline.task.qtask import qTaskBase
from qqtools.torch.qdataset import qLmdbDataset


class _FileLoggedDataset(Dataset):
    def __init__(self, size: int, log_path: str | Path) -> None:
        self.size = size
        self.log_path = str(log_path)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(f"get:{idx}\n")
        return {
            "idx": torch.tensor(idx, dtype=torch.long),
            "x": torch.tensor([float(idx + 1)]),
            "y": torch.tensor([float(2 * (idx + 1))]),
        }


class _FileLoggedCollate:
    def __init__(self, log_path: str | Path) -> None:
        self.log_path = str(log_path)

    def __call__(self, batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(f"collate:{json.dumps([int(x['idx'].item()) for x in batch])}\n")
        return {k: torch.stack([x[k] for x in batch]) for k in batch[0]}


class _RecordingTask(qTaskBase):
    def __init__(self, train_loader: Any) -> None:
        super().__init__()
        self.train_loader = train_loader
        self.val_loader = self.test_loader = None
        self.seen: list[list[int]] = []

    def batch_forward(self, model: nn.Module, batch_data: Any):
        self.seen.append([int(v) for v in batch_data["idx"].tolist()])
        return {"pred": model(batch_data["x"]), "target": batch_data["y"]}

    def batch_loss(self, out, batch_data, loss_fn):
        return {"loss": (loss_fn(out["pred"], out["target"]), out["pred"].shape[0])}

    def batch_metric(self, out, batch_data):
        return {"mse": (torch.nn.functional.mse_loss(out["pred"], out["target"]), out["pred"].shape[0])}

    def post_metrics_to_value(self, result):
        return result.get("mse", 0.0)


def _run_agent(loader, **kwargs) -> tuple[_RecordingTask, RunningAgent]:
    model = nn.Linear(1, 1)
    task = _RecordingTask(loader)
    agent = RunningAgent(
        model=model,
        task=task,
        loss_fn=nn.MSELoss(),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        config=RunConfig(
            run_mode=kwargs.get("run_mode", RunMode.EPOCH),
            max_epochs=kwargs.get("max_epochs", 1),
            max_steps=kwargs.get("max_steps"),
            eval_interval=999,
            print_freq=100,
            device=torch.device("cpu"),
        ),
        state=RunningState(
            epoch=kwargs.get("epoch", 0),
            batch_idx_in_epoch=kwargs.get("batch_idx_in_epoch", 0),
            global_step=kwargs.get("global_step", 0),
        ),
        event_listeners=kwargs.get("event_listeners"),
        observers=kwargs.get("observers"),
    )
    agent.run()
    return task, agent


def _read_events(log_path: Path) -> tuple[list[int], list[list[int]]]:
    lines = log_path.read_text(encoding="utf-8").splitlines() if log_path.exists() else []
    gets = [int(ln[4:]) for ln in lines if ln.startswith("get:")]
    collates = [json.loads(ln[8:]) for ln in lines if ln.startswith("collate:")]
    return gets, collates


@pytest.mark.parametrize("persistent_workers", [False, True])
def test_spawn_workers_zero_skipped_io_and_persistent_lifecycle(tmp_path, persistent_workers):
    log = tmp_path / f"events_{persistent_workers}.log"
    loader = DataLoader(
        _FileLoggedDataset(12, log),
        batch_size=2,
        num_workers=2,
        persistent_workers=persistent_workers,
        multiprocessing_context="spawn",
        collate_fn=_FileLoggedCollate(log),
    )

    task, agent = _run_agent(loader, batch_idx_in_epoch=4, max_epochs=3)
    gets, collates = _read_events(log)

    assert sorted(gets[:4]) == [8, 9, 10, 11] and len(gets) == 4 + 24
    assert sorted(collates[:2]) == [[8, 9], [10, 11]] and len(collates) == 2 + 12
    assert task.seen[:2] == [[8, 9], [10, 11]] and len(task.seen) == 14
    assert agent.state.epoch == 3
    if persistent_workers:
        assert loader._iterator is not None
        loader._iterator._shutdown_workers()


def test_qlmdbdataset_resume_skips_lmdb_reads(tmp_path):
    env = lmdb.open(str(tmp_path / "data.lmdb"), map_size=10 * 1024 * 1024, subdir=False)
    with env.begin(write=True) as txn:
        for i in range(10):
            txn.put(
                str(i).encode(),
                pickle.dumps(
                    {"idx": torch.tensor(i), "x": torch.tensor([float(i + 1)]), "y": torch.tensor([float(i)])}
                ),
            )
        txn.put(b"length", pickle.dumps(10))
    env.close()

    class _CountingLmdb(qLmdbDataset):
        def __init__(self, root_dir: Path):
            self.reads: list[int] = []
            super().__init__(root=str(root_dir), is_graph=False)

        @property
        def lmdb_files(self) -> list[str]:
            return ["data.lmdb"]

        def get(self, idx: int):
            self.reads.append(int(idx))
            return super().get(idx)

    ds = _CountingLmdb(tmp_path)
    try:
        task, _ = _run_agent(ds.to_dataloader(batch_size=2, shuffle=False, num_workers=0), batch_idx_in_epoch=3)
        assert ds.reads == [6, 7, 8, 9]
        assert task.seen == [[6, 7], [8, 9]]
    finally:
        ds.close()


def test_early_stop_mid_resumed_epoch_and_direct_invalid_cursor_guard(tmp_path):
    log = tmp_path / "early.log"
    loader = DataLoader(
        _FileLoggedDataset(12, log),
        batch_size=2,
        num_workers=2,
        persistent_workers=True,
        multiprocessing_context="spawn",
        collate_fn=_FileLoggedCollate(log),
    )
    task, agent = _run_agent(
        loader, batch_idx_in_epoch=2, global_step=2, run_mode=RunMode.STEP, max_steps=4, max_epochs=3
    )
    gets, _ = _read_events(log)
    assert all(i >= 4 for i in gets) and task.seen == [[4, 5], [6, 7]]
    assert (agent.state.epoch, agent.state.batch_idx_in_epoch, agent.state.global_step) == (0, 4, 4)
    assert loader._iterator is None

    # Direct exhausted cursor must fail before epoch_start/epoch_started AND even when run limit is already met.
    small_loader = DataLoader(_FileLoggedDataset(4, tmp_path / "bad.log"), batch_size=2)
    fired: list[str] = []
    listeners, observers = EventListenerBindings(), ObserverBindings()
    listeners.bind("epoch_start", lambda _: fired.append("listener"))
    observers.bind("epoch_started", lambda _: fired.append("observer"))
    listeners.freeze()
    observers.freeze()

    with pytest.raises(ValueError, match="Invalid training batch cursor"):
        _run_agent(small_loader, batch_idx_in_epoch=2, max_epochs=1, event_listeners=listeners, observers=observers)
    assert fired == []

    with pytest.raises(ValueError, match="Invalid training batch cursor"):
        _run_agent(small_loader, batch_idx_in_epoch=2, global_step=2, run_mode=RunMode.STEP, max_steps=2, max_epochs=1)
