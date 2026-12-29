"""Native optimizer lifetime, peak allocations and wrapped-model checkpoint continuity."""

import weakref
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

import qqtools as qt
from qqtools.plugins.qpipeline.entry_utils.phased_optim import (
    OptimPhaseController,
    ParamGroupLayout,
    compile_optim_phase_plan,
)
from qqtools.plugins.qpipeline.entry_utils.qema import qEMA

from .test_phased_optim_runner import _args, _read, _run

pytestmark = pytest.mark.integration


def _switch_args(restore=None, momentum=0.8):
    args = _args(restore=restore)
    args.optim.phases = qt.qDict(
        {
            "first": {"scheduler": "constant", "steps": 2},
            "restart": {
                "scheduler": "constant",
                "steps": 2,
                "reset_optimizer": True,
                "optimizer_params": {"amsgrad": True},
            },
            "finish": {
                "scheduler": "cosine",
                "optimizer": "sgd",
                "optimizer_params": {"lr": 0.04, "momentum": momentum},
                "ema_decay": 0.6,
            },
        }
    )
    return args


def _compare(directory, resumed, reference, actual, step):
    task, model, ema = reference
    tail, clone, shadow = actual
    assert tail.steps == task.steps[step:]
    torch.testing.assert_close(clone.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(shadow.state_dict(), ema.state_dict(), rtol=0, atol=0)
    final, restored = [_read(root / "epoch2_step6.pt") for root in (directory, resumed)]
    assert final["optim_phase_state"] == restored["optim_phase_state"]
    torch.testing.assert_close(final["optimizer_state_dict"], restored["optimizer_state_dict"], rtol=0, atol=0)


@pytest.mark.parametrize("momentum", [0, 0.8])
def test_runner_switch_release_and_direct_resume(tmp_path, monkeypatch, momentum):
    rebuild = OptimPhaseController._rebuild_optimizer
    transitions = []

    def observe(self, phase):
        old = weakref.ref(self.optimizer)
        moments = [
            weakref.ref(t)
            for entry in self.optimizer.state.values()
            for key, t in entry.items()
            if key.startswith("exp_avg")
        ]
        rebuild(self, phase)
        assert old() is None and moments and all(ref() is None for ref in moments)
        transitions.append(type(self.optimizer))

    monkeypatch.setattr(OptimPhaseController, "_rebuild_optimizer", observe)
    reference = _run(tmp_path, _switch_args(momentum=momentum))
    assert transitions == [torch.optim.AdamW, torch.optim.SGD]
    reset = tmp_path / "best_epoch0_step2.pt"
    switch = tmp_path / "epoch1_step4.pt"
    assert _read(reset)["optimizer_state_dict"]["state"] == {}
    saved = _read(switch)["optimizer_state_dict"]
    assert saved["state"] == {} and saved["param_groups"][0]["momentum"] == momentum
    state = _read(tmp_path / "epoch2_step6.pt")["optimizer_state_dict"]["state"]
    if momentum:
        assert state and all(set(entry) == {"momentum_buffer"} for entry in state.values())
    else:
        assert not state
    dest = tmp_path / "reset"
    _compare(tmp_path, dest, reference, _run(dest, _switch_args(reset, momentum)), 2)
    dest = tmp_path / "switch"
    with patch.object(torch.optim.AdamW, "__init__", side_effect=AssertionError("unexpected AdamW")) as init:
        _compare(tmp_path, dest, reference, _run(dest, _switch_args(switch, momentum)), 4)
        init.assert_not_called()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA peak allocation measurement requires CUDA")
@pytest.mark.parametrize("target", ["adamw", "sgd"])
def test_cuda_first_step_peak(target):
    model = nn.Linear(2048, 2048, bias=False, device="cuda")
    plan = compile_optim_phase_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 0.01},
            "phases": {
                "start": {"scheduler": "constant", "steps": 1},
                "next": {
                    "scheduler": "constant",
                    "optimizer": target,
                    "reset_optimizer": target == "adamw",
                    "optimizer_params": {"lr": 0.02},
                },
            },
        },
        effective_budget=2,
    )
    c = OptimPhaseController.from_fresh(plan, ParamGroupLayout.from_model(model))
    size = model.weight.numel() * model.weight.element_size()
    baseline = torch.cuda.memory_allocated()
    model.weight.grad = torch.ones_like(model.weight)
    c.step()
    assert torch.cuda.memory_allocated() >= baseline + 3 * size
    torch.cuda.reset_peak_memory_stats()
    c.after_update()
    assert torch.cuda.memory_allocated() < baseline + size // 4
    model.weight.grad = torch.ones_like(model.weight)
    c.step()
    torch.cuda.synchronize()
    # One gradient, two moments and one AdamW scratch tensor. A second pair of moments exceeds this bound.
    peak = torch.cuda.max_memory_allocated() - baseline
    assert peak < (4.25 if target == "adamw" else 3.25) * size
    assert bool(c.optimizer.state) == (target == "adamw")


def _wrapped_resume(root, rank, wrap):
    def run(dest, restore=None):
        torch.manual_seed(47)
        model = nn.Linear(6, 1)
        ema = qEMA(model)
        wrapped = wrap(model)
        args = _switch_args(restore)
        args.rank = rank
        params = tuple(model.parameters())
        shadows = tuple(ema.module.parameters())
        step = OptimPhaseController.step
        seen = []

        def checked(self):
            active = [p for g in self.optimizer.param_groups for p in g["params"]]
            for original, live, source, shadow, current in zip(
                params, active, wrapped.parameters(), shadows, ema.module.parameters(), strict=True
            ):
                assert original is live is source
                assert current is shadow and shadow is not original
            seen.append(type(self.optimizer))
            return step(self)

        with patch.object(OptimPhaseController, "step", checked):
            result = _run(dest, args, model=wrapped, ema=ema, distributed=dist.is_initialized())
        assert seen == ([] if restore else [torch.optim.AdamW] * 4) + [torch.optim.SGD] * 2
        return result

    reference = run(root)
    dest = root / "resume"
    actual = run(dest, root / "epoch1_step4.pt")
    _compare(root, dest, reference, actual, 4)


def _worker(rank, root):
    dist.init_process_group(
        "gloo", init_method=f"file://{root / 'init'}", rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        _wrapped_resume(root, rank, DistributedDataParallel)
    finally:
        dist.destroy_process_group()


def test_ddp_switch_identity_and_restore(tmp_path):
    mp.spawn(_worker, args=(tmp_path,), nprocs=2)


def test_compile_switch_identity_and_restore(tmp_path):
    _wrapped_resume(tmp_path, 0, torch.compile)
