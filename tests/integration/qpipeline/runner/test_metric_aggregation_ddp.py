"""Two-rank Gloo DDP integration tests for packed metric aggregation and standalone eval symmetry."""

import time
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import qqtools as qt
from qqtools.plugins.qpipeline.runner.eval_runner import evaluate_runner
from qqtools.plugins.qpipeline.runner.runner_utils.avgbank import AvgBank
from qqtools.plugins.qpipeline.runner.runner_utils.ddpdeduper import EvalDedupRuntime
from qqtools.plugins.qpipeline.task.qtask import qTaskBase
from qqtools.plugins.qpipeline.types import Stage

pytestmark = pytest.mark.integration


class _AsymmetricEvalTask(qTaskBase):
    """Task emitting rank-asymmetric metric and cache keys with equal physical batch counts."""

    def __init__(self, rank: int):
        super().__init__()
        self.rank = rank
        self.meta = {}

    @staticmethod
    def pre_batch_forward(batch_data):
        x, y = batch_data
        return {"x": x, "y": y}

    def batch_forward(self, model: nn.Module, batch_data):
        return {"pred": model(batch_data["x"])}

    def batch_loss(self, out, batch_data, loss_fn=None):
        del loss_fn
        loss = nn.MSELoss()(out["pred"], batch_data["y"])
        return {"loss": (loss, out["pred"].shape[0])}

    def batch_metric(self, out, batch_data):
        pred = out["pred"]
        count = pred.shape[0]
        if self.rank == 0:
            return {"shared": (torch.tensor(2.0), count), "only_r0": (torch.tensor(10.0), count)}
        return {"shared": (torch.tensor(6.0), count), "only_r1": (torch.tensor(30.0), count)}

    def batch_cache(self, out, batch_data):
        pred = out["pred"]
        if self.rank == 0:
            return {"cache_r0": pred.detach()}
        return {"cache_r1": pred.detach()}

    def epoch_metric(self, cached_data):
        return {
            "cached_r0_rows": float(cached_data["cache_r0"].shape[0]),
            "cached_r1_rows": float(cached_data["cache_r1"].shape[0]),
        }

    def post_metrics_to_value(self, result, *, stage: Stage = Stage.TEST) -> float:
        del stage
        return float(result["shared"])


def _metric_aggregation_ddp_worker(rank: int, root_dir: str) -> None:
    root = Path(root_dir)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'rendezvous'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )

    device = torch.device("cpu")
    original_all_reduce = dist.all_reduce
    original_all_gather_object = dist.all_gather_object
    all_reduce_calls: list[tuple[tuple[int, ...], torch.dtype, object]] = []
    all_gather_object_calls = 0

    def _traced_all_reduce(tensor, op=dist.ReduceOp.SUM, *args, **kwargs):
        all_reduce_calls.append((tuple(tensor.shape), tensor.dtype, op))
        return original_all_reduce(tensor, op=op, *args, **kwargs)

    def _traced_all_gather_object(output_list, obj, *args, **kwargs):
        nonlocal all_gather_object_calls
        all_gather_object_calls += 1
        return original_all_gather_object(output_list, obj, *args, **kwargs)

    dist.all_reduce = _traced_all_reduce
    dist.all_gather_object = _traced_all_gather_object
    try:
        # 1. AvgBank.gather_average with K=5 metrics, unequal counts, different insertion orders -> 1 all_reduce.
        bank = AvgBank()
        if rank == 0:
            entries = [("m5", 50.0, 1.0), ("m1", 2.0, 1.0), ("m3", 6.0, 2.0), ("m2", 4.0, 3.0), ("m4", 0.0, 0.0)]
        else:
            entries = [("m1", 10.0, 3.0), ("m2", 8.0, 1.0), ("m3", 12.0, 2.0), ("m4", 0.0, 0.0), ("m5", 10.0, 3.0)]
        for key, value, count in entries:
            bank.add(key, value, count)

        all_reduce_calls.clear()
        gathered = bank.gather_average(ddp=True, device=device)
        assert len(all_reduce_calls) == 1
        assert all_reduce_calls[0] == ((5, 2), torch.float64, dist.ReduceOp.SUM)
        assert gathered == pytest.approx({"m1": 8.0, "m2": 5.0, "m3": 9.0, "m4": 0.0, "m5": 20.0})

        # 2. Empty AvgBank performs 0 all_reduce calls.
        all_reduce_calls.clear()
        assert AvgBank().gather_average(ddp=True, device=device) == {}
        assert all_reduce_calls == []

        # 3. EvalDedupRuntime.gather_avg_bank with rank 0 having 3 metrics and rank 1 having 0 metrics.
        eval_bank = AvgBank()
        if rank == 0:
            eval_bank.add("c", 9.0, 3.0)
            eval_bank.add("a", 2.0, 1.0)
            eval_bank.add("b", 5.0, 2.0)

        runtime = EvalDedupRuntime(enabled=True)
        all_reduce_calls.clear()
        all_gather_object_calls = 0
        eval_gathered = runtime.gather_avg_bank(eval_bank, distributed=True, device=device)
        assert all_gather_object_calls == 1
        assert len(all_reduce_calls) == 1
        assert all_reduce_calls[0] == ((3, 2), torch.float64, dist.ReduceOp.SUM)
        assert eval_gathered == pytest.approx({"a": 2.0, "b": 5.0, "c": 9.0})

        # 4. Standalone evaluate_runner with ddp_eval_dedup=False, equal physical batch counts,
        #    asymmetric metric/cache keys, and both return_outputs=True and False.
        torch.manual_seed(7)
        model = nn.Linear(4, 1)
        x = torch.full((4, 4), float(rank + 1))
        y = torch.full((4, 1), float(rank + 1))
        loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
        task = _AsymmetricEvalTask(rank=rank)
        args = qt.qDict(
            {
                "device": device,
                "rank": rank,
                "distributed": True,
                "print_freq": 100,
                "runner": {"ddp_eval_dedup": False},
                "task": {"node_aligned_output_keys": ()},
            }
        )

        res_no_outputs = evaluate_runner(
            model=model,
            task=task,
            dataloader=loader,
            args=args,
            return_outputs=False,
            stage=Stage.TEST,
        )
        assert res_no_outputs is not None
        metrics_no_outputs = res_no_outputs.models[0].stages[0].loaders[0].metrics
        assert metrics_no_outputs["shared"] == pytest.approx(4.0)
        assert metrics_no_outputs["only_r0"] == pytest.approx(10.0)
        assert metrics_no_outputs["only_r1"] == pytest.approx(30.0)
        assert metrics_no_outputs["cached_r0_rows"] == pytest.approx(4.0)
        assert metrics_no_outputs["cached_r1_rows"] == pytest.approx(4.0)
        assert res_no_outputs.models[0].stages[0].score == pytest.approx(4.0)
        assert res_no_outputs.models[0].stages[0].loaders[0].outputs is None

        res_with_outputs = evaluate_runner(
            model=model,
            task=task,
            dataloader=loader,
            args=args,
            return_outputs=True,
            stage=Stage.TEST,
        )
        if rank == 0:
            assert res_with_outputs is not None
            loader_res = res_with_outputs.models[0].stages[0].loaders[0]
            assert loader_res.metrics["shared"] == pytest.approx(4.0)
            assert loader_res.metrics["only_r0"] == pytest.approx(10.0)
            assert loader_res.metrics["only_r1"] == pytest.approx(30.0)
            assert loader_res.outputs is not None
            assert loader_res.outputs["pred"].shape == (8, 1)
            assert loader_res.outputs["labels"].shape == (8, 1)
        else:
            assert res_with_outputs is None
    finally:
        dist.all_reduce = original_all_reduce
        dist.all_gather_object = original_all_gather_object
        dist.destroy_process_group()


def test_two_rank_packed_metric_aggregation_and_standalone_eval_symmetry(tmp_path):
    processes = mp.spawn(_metric_aggregation_ddp_worker, args=(str(tmp_path),), nprocs=2, join=False)
    deadline = time.monotonic() + 120
    try:
        while not processes.join(timeout=1):
            assert time.monotonic() < deadline, "Two-rank metric aggregation DDP test exceeded deadline"
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.kill()
            process.join(timeout=5)
