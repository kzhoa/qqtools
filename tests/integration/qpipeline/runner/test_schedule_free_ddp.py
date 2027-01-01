"""Two-rank CPU/Gloo DDP integration tests for ScheduleFreeAdamW lifecycle, fork, and fault handling."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

import qqtools as qt
from qqtools.plugins.qpipeline.runner.agent import RunningAgent
from qqtools.plugins.qpipeline.runner.contracts import BoundaryDispatchError
from qqtools.plugins.qpipeline.runner.runner import train_runner
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import (
    CheckpointManager,
    CheckpointPlugin,
    CheckpointPolicy,
)
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig, RunMode, RunningState
from qqtools.torch.optim import ScheduleFreeAdamW
from tests.helpers.qpipeline import TinyTask

pytestmark = pytest.mark.integration


class _DDPSFModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 10)
        self.fc2 = nn.Linear(10, 1)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

    def no_decay(self):
        return ["fc1.bias", "fc2.bias"]


def _ddp_sf_args(
    rank: int, *, lr: float = 0.01, warmup_steps: int = 2, ckp_file: str | None = None, resume_mode: str = "resume"
):
    return qt.qDict(
        {
            "device": "cpu",
            "rank": rank,
            "ckp_file": ckp_file,
            "render_type": "plain",
            "runner": {
                "resume_mode": resume_mode,
                "checkpoint": {"regular_latest_only": False},
                "completion": {"eval": True, "save": True},
                "early_stop": {"enabled": False},
            },
            "optim": {
                "loss": "mse",
                "optimizer": "schedule_free_adamw",
                "optimizer_params": {"lr": lr, "weight_decay": 0.01, "warmup_steps": warmup_steps},
                "scheduler": None,
                "ema_params": {"ema": False},
            },
        }
    )


def _worker_train_eval_save_fork_and_backward(rank: int, store_path: str, work_dir: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(0)
        base = _DDPSFModel()
        ddp_model = DistributedDataParallel(base)
        task = TinyTask(num_samples=32, num_features=8)
        run_dir = Path(work_dir) / "parent"
        res = train_runner(
            ddp_model,
            task,
            nn.MSELoss(),
            args=_ddp_sf_args(rank),
            logger=Mock(),
            save_dir=str(run_dir),
            distributed=True,
            run_mode="step",
            max_steps=4,
            eval_interval=2,
            save_interval=2,
            log_granularity=None,
            observation_plugins=(),
        )
        assert res["final_step"] == 4

        # Equal post-fit x weights across ranks.
        w_local = ddp_model.module.fc1.weight.detach().clone()
        gathered = [torch.empty_like(w_local) for _ in range(2)]
        dist.all_gather(gathered, w_local)
        assert torch.equal(gathered[0], gathered[1])

        # Verify DDP gradient sync hooks remain intact after in-place Schedule-Free projections.
        ddp_model.zero_grad()
        x = torch.full((4, 8), float(rank + 1))
        ddp_model(x).sum().backward()
        g_local = ddp_model.module.fc1.weight.grad.detach().clone()
        gathered_g = [torch.empty_like(g_local) for _ in range(2)]
        dist.all_gather(gathered_g, g_local)
        assert torch.allclose(gathered_g[0], gathered_g[1], atol=1e-6, rtol=1e-6)

        # Fork into longer budget (4 -> 8) across both ranks and verify equal weights & moments.
        ckp_path = str(run_dir / "epoch1_step4.pt")
        torch.manual_seed(0)
        ddp_fork = DistributedDataParallel(_DDPSFModel())
        fork_dir = Path(work_dir) / "fork"
        res_fork = train_runner(
            ddp_fork,
            TinyTask(num_samples=32, num_features=8),
            nn.MSELoss(),
            args=_ddp_sf_args(rank, ckp_file=ckp_path, resume_mode="fork"),
            logger=Mock(),
            save_dir=str(fork_dir),
            distributed=True,
            run_mode="step",
            max_steps=8,
            eval_interval=4,
            save_interval=4,
            log_granularity=None,
            observation_plugins=(),
        )
        assert res_fork["final_step"] == 8
        wf_local = ddp_fork.module.fc1.weight.detach().clone()
        gathered_f = [torch.empty_like(wf_local) for _ in range(2)]
        dist.all_gather(gathered_f, wf_local)
        assert torch.equal(gathered_f[0], gathered_f[1])
    finally:
        dist.destroy_process_group()


def _worker_divergent_options_and_direct_agent_mismatch(rank: int, store_path: str, work_dir: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        # 1. Divergent warmup_steps across ranks rejected at startup agreement.
        torch.manual_seed(0)
        ddp_model = DistributedDataParallel(_DDPSFModel())
        with pytest.raises(RuntimeError, match="startup_descriptor mismatch"):
            train_runner(
                ddp_model,
                TinyTask(num_samples=32, num_features=8),
                nn.MSELoss(),
                args=_ddp_sf_args(rank, warmup_steps=2 if rank == 0 else 5),
                logger=Mock(),
                save_dir=str(Path(work_dir) / "div"),
                distributed=True,
                run_mode="step",
                max_steps=4,
                log_granularity=None,
                observation_plugins=(),
            )

        # 2. Divergent optimizer kinds across ranks (rank 0 SF, rank 1 AdamW) rejected at startup agreement.
        torch.manual_seed(0)
        ddp_mixed = DistributedDataParallel(_DDPSFModel())
        opt = (
            ScheduleFreeAdamW(ddp_mixed.parameters(), lr=0.01)
            if rank == 0
            else torch.optim.AdamW(ddp_mixed.parameters(), lr=0.01)
        )
        with pytest.raises(RuntimeError, match="startup_descriptor mismatch"):
            train_runner(
                ddp_mixed,
                TinyTask(num_samples=16, num_features=8),
                nn.MSELoss(),
                optimizer=opt,
                args=_ddp_sf_args(rank),
                logger=Mock(),
                save_dir=str(Path(work_dir) / "div_kind"),
                distributed=True,
                run_mode="step",
                max_steps=2,
                log_granularity=None,
                observation_plugins=(),
            )

        # 3. Direct RunningAgent with ScheduleFreeAdamW catches divergent evaluation-model selection across ranks.
        torch.manual_seed(0)
        ddp_eval_div = DistributedDataParallel(_DDPSFModel())
        sf_eval = ScheduleFreeAdamW(ddp_eval_div.parameters(), lr=0.01)
        agent = RunningAgent(
            ddp_eval_div,
            TinyTask(num_samples=16, num_features=8),
            nn.MSELoss(),
            optimizer=sf_eval,
            config=RunConfig(
                run_mode=RunMode.STEP,
                max_steps=2,
                distributed=True,
                rank=rank,
                device=torch.device("cpu"),
            ),
        )
        other_model = _DDPSFModel()
        with pytest.raises(BoundaryDispatchError, match="diverged across ranks"):
            agent.evaluate(model=ddp_eval_div if rank == 0 else other_model)

        # 4. Direct RunningAgent with divergent ScheduleFreeAdamW LRs rejected at train-mode entry.
        torch.manual_seed(0)
        ddp_lr_div = DistributedDataParallel(_DDPSFModel())
        sf_lr_div = ScheduleFreeAdamW(ddp_lr_div.parameters(), lr=0.01 if rank == 0 else 0.02)
        agent_lr_div = RunningAgent(
            ddp_lr_div,
            TinyTask(num_samples=16, num_features=8),
            nn.MSELoss(),
            optimizer=sf_lr_div,
            config=RunConfig(
                run_mode=RunMode.STEP,
                max_steps=2,
                distributed=True,
                rank=rank,
                device=torch.device("cpu"),
            ),
        )
        with pytest.raises(BoundaryDispatchError, match="diverged across ranks"):
            agent_lr_div.run()

        # 4b. Direct RunningAgent with equal LRs but swapped parameter-group assignments rejected at train-mode entry.
        torch.manual_seed(0)
        ddp_swap = DistributedDataParallel(_DDPSFModel())
        params_swap = list(ddp_swap.parameters())
        groups_swap = (
            [{"params": [params_swap[0], params_swap[1]]}, {"params": [params_swap[2], params_swap[3]]}]
            if rank == 0
            else [{"params": [params_swap[2], params_swap[3]]}, {"params": [params_swap[0], params_swap[1]]}]
        )
        sf_swap = ScheduleFreeAdamW(groups_swap, lr=0.01)
        agent_swap = RunningAgent(
            ddp_swap,
            TinyTask(num_samples=16, num_features=8),
            nn.MSELoss(),
            optimizer=sf_swap,
            config=RunConfig(
                run_mode=RunMode.STEP,
                max_steps=2,
                distributed=True,
                rank=rank,
                device=torch.device("cpu"),
            ),
        )
        with pytest.raises(BoundaryDispatchError, match="diverged across ranks"):
            agent_swap.run()

        # 5. Direct RunningAgent with asymmetric use_ema settles cleanly on BOTH ranks without Gloo error.
        with pytest.raises(BoundaryDispatchError, match="EMA evaluation"):
            agent.evaluate(use_ema=(rank == 0))
    finally:
        dist.destroy_process_group()


def _worker_fault_injection(rank: int, store_path: str, work_dir: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        # 1. Transition failure on rank 1 invalidates BOTH ranks cleanly (and rolls back rank 0 locally).
        torch.manual_seed(0)
        ddp_m1 = DistributedDataParallel(_DDPSFModel())
        sf1 = ScheduleFreeAdamW(ddp_m1.parameters(), lr=0.01)
        agent1 = RunningAgent(
            ddp_m1,
            TinyTask(num_samples=16, num_features=8),
            nn.MSELoss(),
            optimizer=sf1,
            config=RunConfig(run_mode=RunMode.STEP, max_steps=2, distributed=True, rank=rank),
        )
        if rank == 1:
            with patch.object(sf1, "train", side_effect=RuntimeError("rank1 transition fail")):
                with pytest.raises(BoundaryDispatchError, match="rank 1"):
                    agent1.run()
        else:
            with pytest.raises(BoundaryDispatchError, match="rank 1"):
                agent1.run()
        assert sf1.is_invalidated is True

        # 2. Owner checkpoint I/O error broadcasts cleanly and unwinds without deadlock.
        torch.manual_seed(0)
        ddp_m2 = DistributedDataParallel(_DDPSFModel())
        sf2 = ScheduleFreeAdamW(ddp_m2.parameters(), lr=0.01)
        orig_save = torch.save

        def _failing_save(*args, **kwargs):
            if rank == 0:
                raise OSError("disk full")
            return orig_save(*args, **kwargs)

        with patch("torch.save", side_effect=_failing_save):
            with pytest.raises((OSError, RuntimeError), match="disk full"):
                train_runner(
                    ddp_m2,
                    TinyTask(num_samples=32, num_features=8),
                    nn.MSELoss(),
                    optimizer=sf2,
                    args=_ddp_sf_args(rank),
                    logger=Mock(),
                    save_dir=str(Path(work_dir) / "io_fail"),
                    distributed=True,
                    run_mode="step",
                    max_steps=4,
                    eval_interval=2,
                    save_interval=2,
                    log_granularity=None,
                    observation_plugins=(),
                )
        # Body exception (I/O error) must NOT corrupt weights or mark optimizer invalidated.
        assert sf2.is_invalidated is False

        # 3. Peer failure during eval_mode restoration rolls rank 0 back locally so BOTH ranks stay in eval mode & invalidated.
        torch.manual_seed(0)
        ddp_m3 = DistributedDataParallel(_DDPSFModel())
        sf3 = ScheduleFreeAdamW(ddp_m3.parameters(), lr=0.01)
        agent3 = RunningAgent(
            ddp_m3,
            TinyTask(num_samples=16, num_features=8),
            nn.MSELoss(),
            optimizer=sf3,
            config=RunConfig(
                run_mode=RunMode.STEP,
                max_steps=2,
                distributed=True,
                rank=rank,
                device=torch.device("cpu"),
            ),
        )
        agent3._optim_runtime.enter_train_mode()
        assert sf3.is_training is True
        if rank == 1:
            with patch.object(sf3, "train", side_effect=RuntimeError("rank1 restore fail")):
                with pytest.raises(BoundaryDispatchError, match="rank 1"):
                    with agent3._optim_runtime.eval_mode():
                        pass
        else:
            with pytest.raises(BoundaryDispatchError, match="rank 1"):
                with agent3._optim_runtime.eval_mode():
                    pass
        assert sf3.is_invalidated is True
        assert sf3.is_training is False

        # 4. Direct CheckpointPlugin(..., optimizer=sf) propagates distributed=True and settles rank-1
        #    entry AND restoration projection failures cleanly across both ranks (invalidating both).
        for fail_phase in ("entry", "restore"):
            torch.manual_seed(0)
            ddp_cp = DistributedDataParallel(_DDPSFModel())
            sf_cp = ScheduleFreeAdamW(ddp_cp.parameters(), lr=0.01)
            sf_cp.train()
            cp_mgr = CheckpointManager(str(Path(work_dir) / f"cp_direct_{fail_phase}"), distributed=True, rank=rank)
            plugin = CheckpointPlugin(
                checkpoint_manager=cp_mgr,
                policy=CheckpointPolicy(
                    save_interval=1,
                    restore_path=None,
                    completion_save=False,
                    keep_only_latest_regular=False,
                ),
                model=ddp_cp,
                task=TinyTask(num_samples=16, num_features=8),
                state=RunningState(),
                optimizer=sf_cp,
            )
            if rank == 1:
                target_method = "eval" if fail_phase == "entry" else "train"
                with patch.object(sf_cp, target_method, side_effect=RuntimeError(f"rank1 {fail_phase} fail")):
                    with pytest.raises(BoundaryDispatchError, match="rank 1"):
                        plugin._save("regular", 0.5)
            else:
                with pytest.raises(BoundaryDispatchError, match="rank 1"):
                    plugin._save("regular", 0.5)
            assert sf_cp.is_invalidated is True
            assert sf_cp.is_training is (fail_phase == "entry")

        # 5. Descriptor failure inside enter_train_mode on rank 1 settles cleanly across both ranks (no Gloo timeout).
        torch.manual_seed(0)
        ddp_desc = DistributedDataParallel(_DDPSFModel())
        sf_desc = ScheduleFreeAdamW(ddp_desc.parameters(), lr=0.01)
        agent_desc = RunningAgent(
            ddp_desc,
            TinyTask(num_samples=16, num_features=8),
            nn.MSELoss(),
            optimizer=sf_desc,
            config=RunConfig(
                run_mode=RunMode.STEP,
                max_steps=2,
                distributed=True,
                rank=rank,
                device=torch.device("cpu"),
            ),
        )
        if rank == 1:
            del sf_desc.param_groups[0]["k"]
        with pytest.raises(BoundaryDispatchError, match="rank 1"):
            agent_desc.run()
        assert sf_desc.is_invalidated is True
    finally:
        dist.destroy_process_group()


def test_ddp_schedule_free_train_eval_save_fork_and_backward(tmp_path: Path) -> None:
    store = str(tmp_path / "gloo_main")
    mp.spawn(_worker_train_eval_save_fork_and_backward, args=(store, str(tmp_path)), nprocs=2, join=True)


def test_ddp_schedule_free_divergent_options_and_mixed_direct_agent(tmp_path: Path) -> None:
    store = str(tmp_path / "gloo_div")
    mp.spawn(_worker_divergent_options_and_direct_agent_mismatch, args=(store, str(tmp_path)), nprocs=2, join=True)


def test_ddp_schedule_free_fault_injection(tmp_path: Path) -> None:
    store = str(tmp_path / "gloo_fault")
    mp.spawn(_worker_fault_injection, args=(store, str(tmp_path)), nprocs=2, join=True)
