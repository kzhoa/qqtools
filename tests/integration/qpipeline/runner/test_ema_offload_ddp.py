"""EMA evaluation must preserve DDP gradient reduction on subsequent steps."""

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.plugins.qpipeline.runner.agent import RunningAgent
from qqtools.plugins.qpipeline.runner.contracts import BoundaryDispatchError
from qqtools.plugins.qpipeline.runner.runner_utils.ema_context import EMAOffloadContext
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig
from tests.helpers.qpipeline import TinyTask

pytestmark = pytest.mark.integration


def _train_step(ddp, optimizer, scale):
    optimizer.zero_grad()
    inputs = torch.full((2, 4), float((dist.get_rank() + 1) * scale))
    ddp(inputs).sum().backward()
    weight = ddp.module.weight
    torch.testing.assert_close(weight.grad, torch.full_like(weight, 3 * scale), rtol=0, atol=0)
    optimizer.step()
    weights = [torch.empty_like(weight) for _ in range(2)]
    dist.all_gather(weights, weight.detach())
    torch.testing.assert_close(weights[0], weights[1], rtol=0, atol=0)


def _agent(ddp, ema, enabled=True, task=None):
    return RunningAgent(
        ddp,
        task if task is not None else TinyTask(num_features=4),
        torch.nn.MSELoss(),
        ema_model=ema,
        auto_offload=enabled,
        config=RunConfig(device="cpu", distributed=True, rank=dist.get_rank(), ddp_eval_dedup=False),
    )


def _check_swap(ddp, ema, optimizer):
    agent = _agent(ddp, ema)
    reference = _agent(ddp, ema, False, task=agent.task)
    weight = ddp.module.weight
    ptr = weight.data_ptr()
    saved = weight.detach().clone()
    grad = weight.grad
    assert not torch.equal(weight, ema.module.weight)
    with patch.object(dist, "all_gather_object", wraps=dist.all_gather_object) as gather:
        expected = reference.evaluate(use_ema=True)
        baseline = gather.call_count
        gather.reset_mock()
        with patch.object(ddp.module, "_apply", wraps=ddp.module._apply) as convert:
            actual = agent.evaluate(use_ema=True)
            convert.assert_not_called()
        assert gather.call_count == baseline + 2
        assert actual.to_dict() == expected.to_dict()
        gather.reset_mock()
        with reference._evaluation_model(ddp, True) as active:
            assert active is ema
        gather.assert_not_called()
    assert weight is ddp.module.weight and weight.data_ptr() == ptr and weight.grad is grad
    assert torch.equal(weight, saved)
    _train_step(ddp, optimizer, 10)
    ema.update()
    positions = torch.randn(3, 4, requires_grad=True)
    expected_force = -torch.autograd.grad(ema(positions).sum(), positions)[0]
    with torch.no_grad(), agent._evaluation_model(ddp, True) as active:
        assert active is ddp.module and torch.equal(active.weight, ema.module.weight)
        with torch.enable_grad():
            force = -torch.autograd.grad(active(positions).sum(), positions)[0]
        torch.testing.assert_close(force, expected_force, rtol=0, atol=0)
    _train_step(ddp, optimizer, 20)


def _check_failure(ddp, ema, case):
    agent = _agent(ddp, ema)
    original = ddp.module.weight.detach().clone()
    bias = ddp.module.bias
    copy = bias.copy_

    def inject(src):
        if dist.get_rank() == 1 and (src is ema.module.bias) == (case == "installation"):
            raise RuntimeError("copy failed")
        return copy(src)

    entered = False
    with (
        patch.object(bias, "copy_", side_effect=inject),
        patch.object(dist, "all_gather_object", wraps=dist.all_gather_object) as gather,
    ):
        with pytest.raises(BoundaryDispatchError, match=f"EMA {case} failed on rank 1"):
            with agent._evaluation_model(ddp, True):
                entered = True
        assert entered == (case == "restoration")
        assert gather.call_count == (2 if entered else 1)
    assert torch.equal(ddp.module.weight, original)
    if case == "installation":
        with agent._evaluation_model(ddp, True) as active:
            assert torch.equal(active.weight, ema.module.weight)
        assert torch.equal(ddp.module.weight, original)
    else:
        with pytest.raises(RuntimeError, match="Restart"):
            agent.run()
        with pytest.raises(RuntimeError, match="Restart"):
            agent.evaluate()


def _check_rejected_entry_can_retry(ddp, ema):
    agent = _agent(ddp, ema)
    initial = {k: v.clone() for k, v in ddp.module.state_dict().items()}
    if dist.get_rank() == 1:
        ema.module.register_buffer("unexpected", torch.zeros(1))
    with pytest.raises(BoundaryDispatchError, match="EMA installation failed on rank 1.*buffers mismatch"):
        agent.evaluate(use_ema=True)
    torch.testing.assert_close(ddp.module.state_dict(), initial, rtol=0, atol=0)
    if dist.get_rank() == 1:
        del ema.module.unexpected
    assert agent.evaluate(use_ema=True).models[0].variant == "ema"
    torch.testing.assert_close(ddp.module.state_dict(), initial, rtol=0, atol=0)


def _check_exit_communication_failure(ddp, ema):
    agent = _agent(ddp, ema)
    saved = ddp.module.weight.detach().clone()
    gather = dist.all_gather_object
    exiting = False

    def fail_exit(output, value):
        if exiting:
            raise RuntimeError("exit communication failed")
        return gather(output, value)

    with patch.object(dist, "all_gather_object", side_effect=fail_exit):
        with pytest.raises(RuntimeError, match="exit communication failed"), agent._evaluation_model(ddp, True):
            exiting = True
    assert torch.equal(ddp.module.weight, saved)
    with pytest.raises(RuntimeError, match="Restart"):
        agent.evaluate()


def _ema_worker(rank, init_file):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        for bucket_view in (False, True):
            torch.manual_seed(0)
            ddp = DistributedDataParallel(torch.nn.Linear(4, 1), gradient_as_bucket_view=bucket_view)
            optimizer = torch.optim.AdamW(ddp.parameters(), lr=1e-2)
            ema = qEMA(ddp.module, device="cpu", accum_dtype=torch.float64)
            ema.update()
            _train_step(ddp, optimizer, 1)
            ema.update()
            _check_swap(ddp, ema, optimizer)

        wrapped = torch.nn.Sequential(ddp)
        wrapped_ema = qEMA(torch.nn.Sequential(ddp.module))
        ctx = EMAOffloadContext(wrapped, wrapped_ema, torch.device("cpu"), auto_offload=True)
        with patch.object(ddp.module, "_apply", wraps=ddp.module._apply) as convert:
            with pytest.raises(ValueError, match="nested DDP"), ctx(wrapped, True):
                pytest.fail("nested wrapper must fail before installation")
            convert.assert_not_called()

        _check_rejected_entry_can_retry(ddp, ema)
        _check_failure(ddp, ema, "installation")
        agent = _agent(ddp, ema)
        with patch.object(dist, "all_gather_object", wraps=dist.all_gather_object) as gather:
            with pytest.raises(ValueError, match="loader failed"), agent._evaluation_model(ddp, True):
                raise ValueError("loader failed")
            assert gather.call_count == 1
        with agent._evaluation_model(ddp, True) as active:
            assert torch.equal(active.weight, ema.module.weight)
        _check_exit_communication_failure(ddp, ema)
        _check_failure(ddp, ema, "restoration")
    finally:
        dist.destroy_process_group()


def test_ema_evaluation_preserves_ddp_gradient_sync(tmp_path):
    mp.spawn(_ema_worker, args=(str(tmp_path / "init"),), nprocs=2)


def _placement_ddp_worker(rank, init_file):
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import OptimSession, verify_ddp_startup_agreement
    from qqtools.plugins.qpipeline.runner.runner_utils.types import RunMode

    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        torch.manual_seed(0)
        ddp = DistributedDataParallel(torch.nn.Linear(4, 1))
        optimizer = torch.optim.AdamW(ddp.parameters(), lr=1e-2)
        ema = qEMA(ddp.module, device=None)
        ema.update()
        _train_step(ddp, optimizer, 1)
        ema.update()

        # Repeated independent EMA evaluations add 0 swap collectives and preserve subsequent DDP gradient sync.
        agent = _agent(ddp, ema, enabled=False)
        for step_scale in (5, 10):
            with patch.object(dist, "all_gather_object", wraps=dist.all_gather_object) as gather:
                with agent._evaluation_model(ddp, True) as active:
                    assert active is ema
                gather.assert_not_called()
            _train_step(ddp, optimizer, step_scale)
            ema.update()

        # Verify DDP startup_descriptor rejects mismatched logical placement across ranks.
        args = {"optim": {"optimizer": "adamw", "optimizer_params": {"lr": 1e-2}, "ema_params": {"ema": True}}}
        setup = OptimSession(args)
        cfg = RunConfig(
            device=torch.device("cpu"),
            distributed=True,
            rank=rank,
            use_ema=True,
            run_mode=RunMode.STEP,
            max_steps=2,
            eval_interval=1,
        )
        # Simulate rank 0 with empty EMA ("empty") vs rank 1 with non-empty CPU EMA ("cpu").
        rank_ema = qEMA(torch.nn.Identity(), device="cpu") if rank == 0 else ema
        desc = setup.startup_descriptor(
            config=cfg,
            task=TinyTask(num_features=4),
            model=ddp,
            restore_path=None,
            save_interval=1,
            completion_save=False,
            uses_epoch_suffix=False,
            inferred_steps=False,
            ema_model=rank_ema,
            auto_offload=False,
        )
        assert desc[13][-1] == (("empty", None) if rank == 0 else ("cpu", None))
        with pytest.raises(RuntimeError, match="DDP startup_descriptor mismatch"):
            verify_ddp_startup_agreement(desc, distributed=True)
    finally:
        dist.destroy_process_group()


def test_ddp_independent_ema_eval_and_placement_agreement(tmp_path):
    mp.spawn(_placement_ddp_worker, args=(str(tmp_path / "init_placement"),), nprocs=2)


def _gpu_placement_ddp_worker(rank, init_file):
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import OptimSession, verify_ddp_startup_agreement
    from qqtools.plugins.qpipeline.runner.runner_utils.types import RunMode

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{init_file}", rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        torch.manual_seed(0)
        ddp = DistributedDataParallel(torch.nn.Linear(4, 1).to(device), device_ids=[rank])
        optimizer = torch.optim.AdamW(ddp.parameters(), lr=1e-2)
        ema_gpu = qEMA(ddp.module, decay=0.5, device=None)
        assert ema_gpu.device == device

        # Startup descriptor with explicit device='model' agrees across cuda:0 and cuda:1 as logical 'model'.
        args_model = {
            "optim": {
                "optimizer": "adamw",
                "optimizer_params": {"lr": 1e-2},
                "ema_params": {"ema": True, "device": "model"},
            }
        }
        setup_model = OptimSession(args_model)
        cfg = RunConfig(
            device=device,
            distributed=True,
            rank=rank,
            use_ema=True,
            run_mode=RunMode.STEP,
            max_steps=2,
            eval_interval=1,
            ddp_eval_dedup=False,
        )
        desc_model = setup_model.startup_descriptor(
            config=cfg,
            task=TinyTask(num_features=4),
            model=ddp,
            restore_path=None,
            save_interval=1,
            completion_save=False,
            uses_epoch_suffix=False,
            inferred_steps=False,
            ema_model=ema_gpu,
            auto_offload=False,
        )
        assert desc_model[13][-1] == ("model", None)
        verify_ddp_startup_agreement(desc_model, distributed=True)

        # Train, update GPU EMA, run real independent GPU EMA evaluation (0 swap collectives), verify post-eval sync.
        ema_gpu.update()
        agent = RunningAgent(
            ddp,
            TinyTask(num_features=4),
            torch.nn.MSELoss(),
            ema_model=ema_gpu,
            auto_offload=False,
            config=cfg,
        )
        for scale in (1, 5):
            optimizer.zero_grad()
            inputs = torch.full((2, 4), float((rank + 1) * scale), device=device)
            ddp(inputs).sum().backward()
            weight = ddp.module.weight
            torch.testing.assert_close(weight.grad, torch.full_like(weight, 3 * scale), rtol=0, atol=0)
            optimizer.step()
            gathered = [torch.empty_like(weight) for _ in range(2)]
            dist.all_gather(gathered, weight.detach())
            torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
            ema_gpu.update()
            with patch.object(ema_gpu, "to", wraps=ema_gpu.to) as move:
                res = agent.evaluate(use_ema=True)
                assert res.models[0].variant == "ema"
                move.assert_not_called()

        # Verify CPU vs local GPU EMA placement disagreement fails fast across ranks.
        args_default = {"optim": {"optimizer": "adamw", "optimizer_params": {"lr": 1e-2}, "ema_params": {"ema": True}}}
        setup_default = OptimSession(args_default)
        rank_ema = qEMA(ddp.module, decay=0.5, device="cpu") if rank == 0 else ema_gpu
        desc_mismatch = setup_default.startup_descriptor(
            config=cfg,
            task=TinyTask(num_features=4),
            model=ddp,
            restore_path=None,
            save_interval=1,
            completion_save=False,
            uses_epoch_suffix=False,
            inferred_steps=False,
            ema_model=rank_ema,
            auto_offload=False,
        )
        assert desc_mismatch[13][-1] == (("cpu", None) if rank == 0 else ("model", None))
        with pytest.raises(RuntimeError, match="DDP startup_descriptor mismatch"):
            verify_ddp_startup_agreement(desc_mismatch, distributed=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="2 CUDA GPUs required")
def test_two_gpu_ddp_model_ema_agreement_eval_and_mismatch(tmp_path):
    mp.spawn(_gpu_placement_ddp_worker, args=(str(tmp_path / "init_gpu_placement"),), nprocs=2)
