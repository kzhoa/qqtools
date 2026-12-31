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
from qqtools.plugins.qpipeline.entry_utils.loss import parse_loss_name
from qqtools.plugins.qpipeline.runner.agent import RunningAgent
from qqtools.plugins.qpipeline.runner.eval_runner import evaluate_runner
from qqtools.plugins.qpipeline.runner.runner_utils.avgbank import AvgBank
from qqtools.plugins.qpipeline.runner.runner_utils.ddpdeduper import EvalDedupRuntime
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig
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

        _check_named_training_means(rank, all_reduce_calls)
        _check_uneven_training_means(rank)
        _check_rejected_losses(rank)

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


class _LossTask(qTaskBase):
    def __init__(self, objective):
        super().__init__()
        self.train_loader = []
        self.objective = objective

    def batch_forward(self, model, batch_data):
        return model(batch_data)

    def batch_metric(self, out, batch_data):
        return {}

    def batch_loss(self, out, batch_data, loss_fn):
        return {"loss": self.objective(out, loss_fn), "aux": (100 * out.sum(), 1)}

    def post_metrics_to_value(self, result, *, stage):
        return result["loss"]


def _loss_agent(rank, objective, *, accum_grad=None, loss_fn=None):
    model = nn.Linear(1, 1, bias=False, dtype=torch.float64)
    nn.init.ones_(model.weight)
    ddp = nn.parallel.DistributedDataParallel(model, find_unused_parameters=False)
    agent = RunningAgent(
        model=ddp,
        task=_LossTask(objective),
        loss_fn=loss_fn,
        optimizer=torch.optim.SGD(ddp.parameters(), lr=0.01),
        config=RunConfig(device="cpu", rank=rank, distributed=True, accum_grad=accum_grad),
    )
    agent.state.batch_idx_in_epoch = 1
    return agent, model.weight


def _check_named_training_means(rank, calls):
    x = torch.ones(1, 1, dtype=torch.float64)
    a = (1, 3)[rank]
    b = (2, 8)[rank]
    agent, weight = _loss_agent(rank, lambda out, _: (out.sum() * (a + b), 1))
    agent._train_one_batch(x, 1)
    assert weight.grad.item() == pytest.approx(7)
    assert agent._finalize_epoch()["train_loss"] == pytest.approx(7)

    # The second head disappears globally and then returns on just one rank.
    for ca, cb in [(1, 1), (0.2, 0.8)]:

        def named(out, _):
            first = (ca * a * out.sum(), 1)
            second = (cb * b * out.sum() if n else out[:0].sum(), torch.tensor(n))
            return {"b": second, "a": first} if rank else {"a": first, "b": second}

        agent, weight = _loss_agent(rank, named, accum_grad=1)
        backwards = []
        weight.register_hook(lambda grad: backwards.append(grad.clone()))
        expected_weight = 1.0
        observed = []
        for step, (counts, mean_b) in enumerate([((1, 3), 6.5), ((0, 0), 0), ((0, 2), 8)], 1):
            n = counts[rank]
            observed.append(expected_weight)
            agent.state.batch_idx_in_epoch = step
            calls.clear()
            latest, stepped = agent._train_one_batch(x, 3)
            assert calls == [((3,), torch.float64, dist.ReduceOp.SUM)]
            assert stepped and agent.state.global_step == len(backwards) == step
            assert latest["loss"] == pytest.approx(expected_weight * (ca * a + (cb * b if n else 0)))
            expected_grad = ca * 2 + cb * mean_b
            assert weight.grad.item() == pytest.approx(expected_grad)
            expected_weight -= 0.01 * expected_grad
            assert weight.item() == pytest.approx(expected_weight)
            if step == 1:
                assert agent._gather_train_metrics(agent.train_avg_bank)["loss"] == pytest.approx(ca * 2 + cb * 6.5)
        mean_a = ca * 2 * sum(observed) / 3
        mean_b = cb * (26 * observed[0] + 16 * observed[2]) / 6
        for bank in (agent.train_avg_bank, agent.interval_avg_bank):
            assert "loss" not in bank.keys()
            metrics = agent._gather_train_metrics(bank)
            assert metrics["loss.a"] == pytest.approx(mean_a)
            assert metrics["loss.b"] == pytest.approx(mean_b)
            assert metrics["loss"] == pytest.approx(mean_a + mean_b)


def _check_uneven_training_means(rank):
    legacy = parse_loss_name("mse", dpp=True)
    x = torch.ones(2, 3)
    assert legacy(x, torch.zeros_like(x)).item() == 3
    with pytest.warns(FutureWarning, match="batch_size"):
        assert legacy(x, torch.zeros_like(x), batch_size=3).item() == 2

    class Cubic(nn.Module):
        def forward(self, x, y):
            return (x - y).abs().pow(3).mean()

    # Equal physical batches, different valid lengths. Compare to one concatenated batch.
    full = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float64)
    n = (1, 3)[rank]
    local = full[:1].expand(3, 1) if rank == 0 else full[1:]
    for name in ("mse", "mae", "huber", "smooth_l1", "bce", "l2mae", "ce", "focal", "custom"):
        if name == "huber":
            native = nn.HuberLoss(delta=0.2)
            configured = parse_loss_name("huber", dpp=True, loss_params={"delta": 0.2})
        elif name == "smooth_l1":
            native = nn.SmoothL1Loss(beta=0.25)
            configured = parse_loss_name("smooth_l1", dpp=True, loss_params={"beta": 0.25})
        elif name == "focal":
            native = parse_loss_name("focal", loss_params={"alpha": 0.25, "gamma": 0.5})
            configured = parse_loss_name("focal", dpp=True, loss_params={"alpha": 0.25, "gamma": 0.5})
        else:
            native = Cubic() if name == "custom" else parse_loss_name(name)
            configured = native if name == "custom" else parse_loss_name(name, dpp=True)

        def objective(out, loss_fn):
            pred = out.expand(-1, 3)
            if name == "bce":
                pred = pred.sigmoid()
            if name in ("ce", "focal"):
                pred = torch.cat([out, -out, out * 0], 1)
                target = torch.zeros(len(out), dtype=torch.long)
            else:
                target = torch.zeros_like(pred)
            return loss_fn(pred, target)

        ref = torch.ones((), dtype=torch.float64, requires_grad=True)
        expected = objective(ref * full, native)
        expected.backward()
        for factor in (1, 3) if name == "mse" else (1,):
            agent, weight = _loss_agent(rank, lambda out, fn: (objective(out[:n], fn), factor * n), loss_fn=configured)
            agent._train_one_batch(local, 1)
            torch.testing.assert_close(weight.grad.squeeze(), ref.grad)
            torch.testing.assert_close(weight.squeeze(), 1 - 0.01 * ref.grad)
            assert agent._finalize_epoch()["train_loss"] == pytest.approx(expected.item())

    # All-ignored targets on one rank, then probability targets on both.
    for probability in (False, True):

        def classification(out, fn):
            pred = torch.cat((out, -out), dim=1)
            if probability:
                return fn(pred[:n], torch.full_like(pred[:n], 0.5)), n
            target = torch.full((len(out),), -100 if rank == 0 else 0)
            return fn(pred, target), (target != -100).sum()

        ref = torch.ones((), dtype=torch.float64, requires_grad=True)
        data = full if probability else full[1:]
        pred = torch.cat((ref * data, -ref * data), dim=1)
        target = torch.full_like(pred, 0.5) if probability else torch.zeros(len(data), dtype=torch.long)
        nn.CrossEntropyLoss()(pred, target).backward()
        agent, weight = _loss_agent(rank, classification, loss_fn=parse_loss_name("ce", dpp=True))
        agent._train_one_batch(local, 1)
        torch.testing.assert_close(weight.grad.squeeze(), ref.grad)

    agent, weight = _loss_agent(rank, lambda out, _: out.mean())
    agent._train_one_batch(full[:1] if rank == 0 else full[1:], 1)
    assert weight.grad.item() == pytest.approx(2)
    assert agent.train_avg_bank.avgMeters["loss"].count == 1
    count = 2**24 + rank
    agent, weight = _loss_agent(rank, lambda out, _: (out.sum() * rank, count))
    agent._train_one_batch(full[:1], 1)
    assert weight.grad.item() == pytest.approx((2**24 + 1) / (2**25 + 1), abs=1e-13)


def _check_rejected_losses(rank):
    x = torch.ones(1, 1, dtype=torch.float64)
    for case in (
        "empty",
        "pair",
        "single_empty",
        "single_one",
        "single_three",
        "key",
        "missing",
        "detached",
        "nonscalar",
        "invalid",
        "zero",
        "accum",
        "change",
    ):

        def objective(out, _):
            pair = (out.sum(), 0 if case == "zero" else 1)
            if case.startswith("single_"):
                if rank == 0:
                    if case == "single_empty":
                        return ()
                    if case == "single_one":
                        return (out.sum(),)
                    return (out.sum(), 2, 3)
                return pair
            if rank == 0:
                if case == "empty":
                    return {}
                if case == "pair":
                    return {"a": out.sum()}
                if case == "key":
                    return {"": pair}
                if case == "missing" or (case == "change" and agent.state.global_step):
                    return {"a": pair, "b": pair}
                if case == "detached":
                    return {"a": (out.sum().detach(), 1)}
                if case == "nonscalar":
                    return {"a": (out.sum(), torch.ones(2))}
                if case == "invalid":
                    return {"a": (out.sum(), float("inf"))}
            return {"a": pair}

        agent, weight = _loss_agent(rank, objective, accum_grad=2 if case == "accum" else None)
        if case == "change":
            agent._train_one_batch(x, 2)
            agent.state.batch_idx_in_epoch = 2
        before = weight.detach().clone()
        with pytest.raises(ValueError, match="disable accumulation" if case == "accum" else "loss"):
            agent._train_one_batch(x, 2)
        torch.testing.assert_close(weight, before)
        assert agent.state.global_step == int(case == "change")

    # Malformed single-loss sequences also fail under gradient accumulation on one rank.
    for bad_seq in ((), (1,), (1, 2, 3)):

        def accum_bad(out, _):
            if rank == 0:
                return tuple(out.sum() if idx == 0 else val for idx, val in enumerate(bad_seq))
            return (out.sum(), 1)

        agent, weight = _loss_agent(rank, accum_bad, accum_grad=2)
        before = weight.detach().clone()
        with pytest.raises(ValueError, match="must be a \\(value, count\\) pair|disable accumulation"):
            agent._train_one_batch(x, 2)
        torch.testing.assert_close(weight, before)
        assert agent.state.global_step == 0

    # A bad numeric count has zero reporting weight before a failed tail flush.
    for bad in (float("nan"), 0):

        def tail(out, _):
            count = bad if rank == 0 or bad == 0 else 1
            return out.sum() * 0, count

        agent, weight = _loss_agent(rank, tail, accum_grad=3)
        agent._train_one_batch(x, 2)
        for bank in (agent.train_avg_bank, agent.interval_avg_bank):
            assert bank.avgMeters["loss"].count == (1 if rank and bad != 0 else 0)
            assert bank.gather_average(True, torch.device("cpu"))["loss"] == 0
        agent.state.batch_idx_in_epoch = 2
        with pytest.raises(ValueError, match="count"):
            agent._train_one_batch(x, 2)
        assert agent.state.global_step == 0
        assert weight.item() == 1
