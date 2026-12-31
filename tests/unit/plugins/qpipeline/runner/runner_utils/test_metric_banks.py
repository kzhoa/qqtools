"""Unit tests for AvgBank, reduce_weighted_averages, and TensorBank."""

import torch
import torch.distributed as dist

from qqtools.plugins.qpipeline.runner.runner_utils import avgbank as avgbank_module
from qqtools.plugins.qpipeline.runner.runner_utils.avgbank import AverageMeter, AvgBank, reduce_weighted_averages
from qqtools.plugins.qpipeline.runner.runner_utils.tensorbank import TensorBank


def test_reduce_weighted_averages_empty_keys_skips_distributed(monkeypatch):
    def _fail(*args, **kwargs):
        raise AssertionError("distributed state must not be touched for empty keys")

    monkeypatch.setattr(avgbank_module.dist, "get_backend", _fail)
    monkeypatch.setattr(avgbank_module.dist, "all_reduce", _fail)

    assert reduce_weighted_averages({}, [], device=None) == {}
    assert AvgBank().gather_average(ddp=True, device=None) == {}


def test_reduce_weighted_averages_resolves_default_device_by_backend(monkeypatch):
    seen_devices: list[torch.device] = []
    seen_ops = []

    def _fake_all_reduce(tensor, op):
        seen_devices.append(tensor.device)
        seen_ops.append(op)

    monkeypatch.setattr(avgbank_module.dist, "all_reduce", _fake_all_reduce)
    monkeypatch.setattr(avgbank_module.dist, "get_backend", lambda: "gloo")

    bank = AvgBank()
    bank.add("b", 4.0, 2.0)
    bank.add("a", 1.0, 1.0)

    out = bank.to_dict(True)
    assert out == {"a": 1.0, "b": 4.0}
    assert seen_devices == [torch.device("cpu")]
    assert seen_ops == [dist.ReduceOp.SUM]

    monkeypatch.setattr(avgbank_module.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    requested_nccl_devices: list[torch.device] = []
    real_tensor = torch.tensor

    def _capture_device_tensor(data, *, dtype=None, device=None):
        requested_nccl_devices.append(device)
        return real_tensor(data, dtype=dtype, device=torch.device("cpu"))

    monkeypatch.setattr(avgbank_module.torch, "tensor", _capture_device_tensor)
    assert bank.to_dict(True) == {"a": 1.0, "b": 4.0}
    assert requested_nccl_devices == [torch.device("cuda", 3)]


def test_avgbank_gather_average_local_stays_local_inside_initialized_dist(monkeypatch):
    def _fail(*args, **kwargs):
        raise AssertionError("ddp=False must not invoke all_reduce")

    monkeypatch.setattr(avgbank_module.dist, "all_reduce", _fail)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)

    bank = AvgBank()
    bank.add("z", 6.0, 2.0)
    bank.add("a", 1.0, 1.0)
    assert list(bank.gather_average(ddp=False).items()) == [("z", 6.0), ("a", 1.0)]


def test_average_meter_ddp_average_uses_sum_and_zero_count_guard(monkeypatch):
    calls = []

    def _fake_all_reduce(tensor, op):
        calls.append((tuple(tensor.shape), tensor.dtype, op, tensor.tolist()))
        tensor[0, 0] += 10.0
        tensor[0, 1] += 2.0

    monkeypatch.setattr(avgbank_module.dist, "all_reduce", _fake_all_reduce)

    meter = AverageMeter()
    meter.update(2.0, 3.0)
    assert meter.ddp_average(device=torch.device("cpu")) == (6.0 + 10.0) / (3.0 + 2.0)
    assert calls == [((1, 2), torch.float64, dist.ReduceOp.SUM, [[6.0, 3.0]])]

    zero_meter = AverageMeter()

    def _zero_all_reduce(tensor, op):
        del op
        assert tensor.tolist() == [[0.0, 0.0]]

    monkeypatch.setattr(avgbank_module.dist, "all_reduce", _zero_all_reduce)
    assert zero_meter.ddp_average(device=torch.device("cpu")) == 0.0


def test_tensor_bank_gather_sorts_keys_deterministically_and_resets(monkeypatch):
    gather_order: list[str] = []

    def _fake_all_gather(tensor, device):
        del device
        gather_order.append(f"{int(tensor[0].item())}")
        return tensor

    monkeypatch.setattr(
        "qqtools.plugins.qpipeline.runner.runner_utils.tensorbank.qdist.is_dist_available_and_initialized",
        lambda: True,
    )
    monkeypatch.setattr(
        "qqtools.plugins.qpipeline.runner.runner_utils.tensorbank.qdist.all_gather_tensor",
        _fake_all_gather,
    )

    bank = TensorBank()
    bank.add({"z": torch.tensor([3]), "a": torch.tensor([1]), "m": torch.tensor([2])})
    gathered = bank.gather(ddp=True, device=torch.device("cpu"))

    assert list(gathered.keys()) == ["a", "m", "z"]
    assert gather_order == ["1", "2", "3"]
    assert bank.bank == {}
