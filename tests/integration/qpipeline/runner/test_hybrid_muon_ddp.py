"""Two-rank CPU/Gloo DDP integration tests for HybridMuon standard, phased, and qEMA flows."""

from __future__ import annotations

import copy
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

import qqtools as qt
from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.plugins.qpipeline.runner.runner import train_runner
from tests.helpers.qpipeline import TinyTask

pytestmark = pytest.mark.integration


class _DDPHybridModel(nn.Module):
    def __init__(self, *, exclude_fc1: bool = False):
        super().__init__()
        self.fc1 = nn.Linear(8, 12)
        self.norm = nn.LayerNorm(12)
        self.fc2 = nn.Linear(12, 1)
        self._exclude_fc1 = exclude_fc1

    def forward(self, x):
        return self.fc2(torch.relu(self.norm(self.fc1(x))))

    def no_muon(self):
        return ["fc1.weight"] if self._exclude_fc1 else []

    def no_decay(self):
        return ["fc1.bias", "norm.weight", "norm.bias", "fc2.bias"]


def _worker_standard_ema_and_resume(rank: int, store_path: str, work_dir: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(0)
        base = _DDPHybridModel()
        ema_model = qEMA(base, decay=0.9, device="cpu")
        ddp_model = DistributedDataParallel(base)
        task = TinyTask(num_samples=32, num_features=8)
        args = qt.qDict(
            {
                "device": "cpu",
                "rank": rank,
                "ckp_file": None,
                "render_type": "plain",
                "runner": {"checkpoint": {"regular_latest_only": False}},
                "optim": {
                    "loss": "mse",
                    "optimizer": "hybrid_muon",
                    "optimizer_params": {"lr": 1e-2, "weight_decay": 0.01, "adamw_lr_scale": 0.5},
                    "scheduler": "cosine",
                    "scheduler_params": {"T_max": 4, "eta_min": 1e-4},
                    "ema_params": {"ema": True, "ema_decay": 0.9, "auto_offload": True},
                },
            }
        )
        run_dir = Path(work_dir) / "std"
        train_runner(
            ddp_model,
            task,
            nn.MSELoss(),
            args=args,
            logger=Mock(),
            save_dir=str(run_dir),
            distributed=True,
            run_mode="step",
            max_steps=4,
            eval_interval=2,
            save_interval=2,
            ema_model=ema_model,
            auto_offload=True,
            log_granularity=None,
            observation_plugins=(),
        )
        # Verify post-EMA-evaluation weights stay identical across ranks.
        w_local = ddp_model.module.fc1.weight.detach().clone()
        gathered = [torch.empty_like(w_local) for _ in range(2)]
        dist.all_gather(gathered, w_local)
        assert torch.allclose(gathered[0], gathered[1], atol=1e-6, rtol=1e-6)

        # Verify subsequent backward still synchronizes gradients via DDP hooks after auto_offload EMA eval.
        ddp_model.zero_grad()
        x = torch.full((4, 8), float(rank + 1))
        ddp_model(x).sum().backward()
        g_local = ddp_model.module.fc1.weight.grad.detach().clone()
        gathered_g = [torch.empty_like(g_local) for _ in range(2)]
        dist.all_gather(gathered_g, g_local)
        assert torch.allclose(gathered_g[0], gathered_g[1], atol=1e-6, rtol=1e-6)
    finally:
        dist.destroy_process_group()


def _worker_phased_switch_and_resume(rank: int, store_path: str, work_dir: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(10)
        ddp_model = DistributedDataParallel(_DDPHybridModel())
        task = TinyTask(num_samples=32, num_features=8)
        args = qt.qDict(
            {
                "device": "cpu",
                "rank": rank,
                "ckp_file": None,
                "render_type": "plain",
                "runner": {"checkpoint": {"regular_latest_only": False}},
                "optim": {
                    "loss": "mse",
                    "optimizer": "hybrid_muon",
                    "optimizer_params": {"lr": 1e-2, "weight_decay": 0.01},
                    "scheduler": "",
                    "ema_params": {"ema": False, "auto_offload": False},
                    "phases": {
                        "muon": {"steps": 2, "scheduler": "constant"},
                        "polish": {
                            "steps": 2,
                            "optimizer": "adamw",
                            "optimizer_params": {"lr": 5e-3},
                            "scheduler": "cosine",
                            "scheduler_params": {"eta_min": 1e-4},
                        },
                    },
                },
            }
        )
        run_dir = Path(work_dir) / "phased"
        train_runner(
            ddp_model,
            task,
            nn.MSELoss(),
            args=args,
            logger=Mock(),
            save_dir=str(run_dir),
            distributed=True,
            run_mode="step",
            max_steps=4,
            eval_interval=99,
            save_interval=2,
            log_granularity=None,
            observation_plugins=(),
        )
        # Resume from step 2 checkpoint on both ranks.
        ckp_step2 = run_dir / "epoch0_step2.pt"
        if not ckp_step2.exists():
            ckp_step2 = sorted(run_dir.glob("epoch*_step2.pt"))[0]
        resume_args = copy.deepcopy(args)
        resume_args.ckp_file = str(ckp_step2)
        torch.manual_seed(10)
        ddp_resumed = DistributedDataParallel(_DDPHybridModel())
        train_runner(
            ddp_resumed,
            TinyTask(num_samples=32, num_features=8),
            nn.MSELoss(),
            args=resume_args,
            logger=Mock(),
            save_dir=str(Path(work_dir) / "phased_resumed"),
            distributed=True,
            run_mode="step",
            max_steps=4,
            eval_interval=99,
            save_interval=2,
            log_granularity=None,
            observation_plugins=(),
        )
        for p1, p2 in zip(ddp_model.module.parameters(), ddp_resumed.module.parameters(), strict=True):
            assert torch.allclose(p1.detach(), p2.detach(), atol=1e-6, rtol=1e-6)
    finally:
        dist.destroy_process_group()


def _worker_divergent_startup_rejected(rank: int, store_path: str, work_dir: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(0)
        # Rank 0 excludes fc1.weight from Muon; rank 1 includes it -> divergent layout!
        ddp_model = DistributedDataParallel(_DDPHybridModel(exclude_fc1=(rank == 0)))
        args = qt.qDict(
            {
                "device": "cpu",
                "rank": rank,
                "ckp_file": None,
                "render_type": "plain",
                "runner": {"checkpoint": {"regular_latest_only": False}},
                "optim": {
                    "loss": "mse",
                    "optimizer": "hybrid_muon",
                    "optimizer_params": {"lr": 1e-2, "adamw_lr_scale": 1.0 if rank == 0 else 0.5},
                    "scheduler": "",
                    "ema_params": {"ema": False, "auto_offload": False},
                },
            }
        )
        with pytest.raises(RuntimeError, match="startup_descriptor mismatch"):
            train_runner(
                ddp_model,
                TinyTask(num_samples=32, num_features=8),
                nn.MSELoss(),
                args=args,
                logger=Mock(),
                save_dir=str(Path(work_dir) / "divergent"),
                distributed=True,
                run_mode="step",
                max_steps=2,
                eval_interval=99,
                save_interval=2,
                log_granularity=None,
                observation_plugins=(),
            )
    finally:
        dist.destroy_process_group()


def _worker_non_owner_foreign_param_guard_blocks_save(rank: int, store_path: str, work_dir: str) -> None:
    from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer
    from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import (
        CheckpointManager,
        CheckpointPlugin,
        CheckpointPolicy,
    )
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_setup import StandardOptimRuntime
    from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(0)
        ddp_model = DistributedDataParallel(_DDPHybridModel())
        args = qt.qDict({"optim": {"optimizer": "hybrid_muon", "optimizer_params": {"lr": 1e-2, "weight_decay": 0.01}}})
        opt = prepare_optimizer(args, ddp_model)
        save_dir = Path(work_dir) / "foreign_guard"
        mgr = CheckpointManager(str(save_dir), rank=rank, distributed=True)
        runtime = StandardOptimRuntime(opt, None)
        plugin = CheckpointPlugin.from_runtime(
            optim_runtime=runtime,
            checkpoint_manager=mgr,
            model=ddp_model,
            task=TinyTask(num_samples=16, num_features=8),
            state=RunningState(global_step=0),
            policy=CheckpointPolicy(
                save_interval=1,
                restore_path=None,
                completion_save=False,
                keep_only_latest_regular=False,
            ),
            optimizer=opt,
        )
        # Corrupt ONLY non-owner rank 1 with a foreign same-shaped parameter.
        if rank == 1:
            opt.param_groups[0]["params"][0] = nn.Parameter(torch.randn_like(opt.param_groups[0]["params"][0]))

        with pytest.raises(RuntimeError, match="rank 1.*not belonging to model"):
            plugin._save("regular", 0.5)

        dist.barrier()
        # Rank 0 must NOT have published any checkpoint file.
        assert not save_dir.exists() or not list(save_dir.glob("*.pt"))
    finally:
        dist.destroy_process_group()


def test_ddp_hybrid_muon_standard_ema_and_gradient_sync(tmp_path):
    store = tmp_path / "store_std"
    mp.spawn(_worker_standard_ema_and_resume, args=(str(store), str(tmp_path)), nprocs=2, join=True)


def test_ddp_hybrid_muon_phased_switch_and_resume(tmp_path):
    store = tmp_path / "store_phased"
    mp.spawn(_worker_phased_switch_and_resume, args=(str(store), str(tmp_path)), nprocs=2, join=True)


def test_ddp_hybrid_muon_rejects_divergent_startup_layout_and_options(tmp_path):
    store = tmp_path / "store_div"
    mp.spawn(_worker_divergent_startup_rejected, args=(str(store), str(tmp_path)), nprocs=2, join=True)


def test_ddp_hybrid_muon_non_owner_foreign_param_blocks_checkpoint_save(tmp_path):
    store = tmp_path / "store_foreign"
    mp.spawn(_worker_non_owner_foreign_param_guard_blocks_save, args=(str(store), str(tmp_path)), nprocs=2, join=True)


def test_ddp_hybrid_muon_phased_startup_descriptor_is_name_agnostic():
    """Renaming phases in an identical HybridMuon phased plan must preserve startup_descriptor agreement."""
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_setup import OptimSetup
    from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig, RunMode

    model = _DDPHybridModel()
    task = TinyTask(num_samples=32, num_features=8)
    cfg = RunConfig(
        device="cpu",
        distributed=False,
        run_mode=RunMode.STEP,
        max_steps=4,
        max_epochs=None,
        eval_interval=2,
        accum_grad=1,
        use_ema=False,
        completion_eval=False,
    )

    def _build_desc(phase_names: tuple[str, str]):
        p0, p1 = phase_names
        args = qt.qDict(
            {
                "optim": {
                    "optimizer": "hybrid_muon",
                    "optimizer_params": {"lr": 1e-2, "weight_decay": 0.01, "ns_dtype": "auto"},
                    "scheduler": "",
                    "ema_params": {"ema": False, "auto_offload": False},
                    "phases": {
                        p0: {"steps": 2, "scheduler": "constant"},
                        p1: {"steps": 2, "scheduler": "cosine", "scheduler_params": {"eta_min": 1e-4}},
                    },
                }
            }
        )
        setup = OptimSetup(args=args)
        desc = setup.startup_descriptor(
            config=cfg,
            task=task,
            model=model,
            restore_path=None,
            save_interval=2,
            completion_save=False,
            uses_epoch_suffix=False,
            inferred_steps=False,
        )
        assert setup.plan is not None
        return setup.plan.plan_digest, desc

    digest_a, desc_a = _build_desc(("warmup_stage", "decay_stage"))
    digest_b, desc_b = _build_desc(("alpha", "beta"))
    assert digest_a == digest_b
    assert desc_a == desc_b
