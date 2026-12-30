from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import qqtools as qt
from qqtools.plugins.qpipeline import (
    OptimPhaseController,
    OptimPhaseInfo,
    ParamGroupLayout,
    TrainBatchContext,
    compile_optim_phase_plan,
    qTaskBase,
)
from qqtools.plugins.qpipeline.runner.agent import RunningAgent
from qqtools.plugins.qpipeline.runner.runner import train_runner
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig, RunMode, RunningState


def _make_dataset(size: int = 14) -> TensorDataset:
    gen = torch.Generator().manual_seed(17)
    x = torch.randn(size, 4, generator=gen, dtype=torch.double)
    y = (x @ torch.tensor([1.5, -0.7, 0.4, 2.0], dtype=torch.double)) + 0.5
    return TensorDataset(x, y)


class _PhasedLossTask(qTaskBase):
    LOSS_BY_PHASE = {
        "warmup": "smooth_l1",
        "stable": "smooth_l1",
        "decay": "l1",
    }

    def __init__(self, *, size: int = 14, batch_size: int = 2):
        super().__init__()
        ds = _make_dataset(size)
        self.train_loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        self.val_loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        self.test_loader = None
        self.records: list[tuple[TrainBatchContext, str]] = []

    def batch_forward(self, model, batch_data):
        x, _ = batch_data
        return {"pred": model(x).squeeze(-1)}

    def batch_metric(self, out, batch_data):
        _, y = batch_data
        mae = torch.nn.functional.l1_loss(out["pred"].detach(), y)
        return {"mae": (mae, y.shape[0])}

    def batch_loss(self, out, batch_data, loss_fn, *, ctx: TrainBatchContext):
        _, y = batch_data
        key = "smooth_l1" if ctx.optim_phase is None else self.LOSS_BY_PHASE[ctx.optim_phase.name]
        self.records.append((ctx, key))
        loss = loss_fn[key](out["pred"], y)
        return {"loss": (loss, y.shape[0])}

    def post_metrics_to_value(self, result, *, stage):
        return result["mae"]


def _loss_dict():
    return {
        "smooth_l1": nn.SmoothL1Loss(beta=0.5),
        "l1": nn.L1Loss(),
    }


def _args(log_dir: Path, phases=None, *, ckp_file=None, resume_mode="resume", accum_grad=None):
    optim = {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 0.05, "weight_decay": 0.0},
        "scheduler": None,
        "ema_params": {"ema": False},
    }
    if phases is not None:
        optim["phases"] = phases
    return qt.qDict(
        {
            "device": torch.device("cpu"),
            "rank": 0,
            "distributed": False,
            "log_dir": str(log_dir),
            "ckp_file": None if ckp_file is None else str(ckp_file),
            "render_type": "plain",
            "optim": optim,
            "runner": {
                "run_mode": "step",
                "resume_mode": resume_mode,
                "accum_grad": accum_grad,
                "early_stop": {"enabled": False},
                "checkpoint": {"target": "val_metric", "mode": "min", "regular_latest_only": False},
                "completion": {"eval": False, "save": True},
            },
            "task": {},
        }
    )


def _fresh_model() -> nn.Module:
    torch.manual_seed(123)
    return nn.Linear(4, 1).double()


def test_phased_loss_switching_exact_reproducibility_across_full_boundary_and_mid_epoch_resume(tmp_path):
    phases = {
        "warmup": {"scheduler": "linear", "steps": 2, "scheduler_params": {"start_factor": 0.5}},
        "stable": {"scheduler": "constant", "steps": 3},
        "decay": {"scheduler": "cosine", "steps": 2, "scheduler_params": {"eta_min": 0.005}},
    }

    full_dir = tmp_path / "full"
    full_model = _fresh_model()
    full_task = _PhasedLossTask(size=14, batch_size=2)  # 7 batches/epoch
    train_runner(
        model=full_model,
        task=full_task,
        loss_fn=_loss_dict(),
        args=_args(full_dir, phases),
        run_mode="step",
        max_steps=7,
        eval_interval=10,
        save_interval=1,
        save_dir=str(full_dir),
        print_freq=100,
    )

    assert len(full_task.records) == 7
    assert [ctx.global_step for ctx, _ in full_task.records] == [0, 1, 2, 3, 4, 5, 6]
    assert [ctx.batch_index for ctx, _ in full_task.records] == [0, 1, 2, 3, 4, 5, 6]
    assert all(ctx.epoch == 0 and ctx.total_batches == 7 for ctx, _ in full_task.records)
    assert [(ctx.optim_phase.index, ctx.optim_phase.name, key) for ctx, key in full_task.records] == [
        (0, "warmup", "smooth_l1"),
        (0, "warmup", "smooth_l1"),
        (1, "stable", "smooth_l1"),
        (1, "stable", "smooth_l1"),
        (1, "stable", "smooth_l1"),
        (2, "decay", "l1"),
        (2, "decay", "l1"),
    ]

    full_final_ckp = torch.load(full_dir / "epoch0_step7.pt", map_location="cpu", weights_only=True)

    # Verify both mid-phase mid-epoch resume (step 3, step 6) and exact phase-boundary resume (step 5).
    for resume_step in (3, 5, 6):
        res_dir = tmp_path / f"resume_{resume_step}"
        res_model = _fresh_model()
        res_task = _PhasedLossTask(size=14, batch_size=2)
        train_runner(
            model=res_model,
            task=res_task,
            loss_fn=_loss_dict(),
            args=_args(res_dir, phases, ckp_file=full_dir / f"epoch0_step{resume_step}.pt"),
            run_mode="step",
            max_steps=7,
            eval_interval=10,
            save_interval=10,
            save_dir=str(res_dir),
            print_freq=100,
        )
        assert res_task.records == full_task.records[resume_step:]
        torch.testing.assert_close(res_model.state_dict(), full_model.state_dict(), rtol=0, atol=0)
        res_final_ckp = torch.load(res_dir / "epoch0_step7.pt", map_location="cpu", weights_only=True)
        torch.testing.assert_close(
            res_final_ckp["optimizer_state_dict"]["state"],
            full_final_ckp["optimizer_state_dict"]["state"],
            rtol=0,
            atol=0,
        )
        assert [g["lr"] for g in res_final_ckp["optimizer_state_dict"]["param_groups"]] == pytest.approx(
            [g["lr"] for g in full_final_ckp["optimizer_state_dict"]["param_groups"]], rel=0, abs=0
        )


def test_phased_loss_accum_grad_window_consistency_and_partial_flush(tmp_path):
    phases = {
        "warmup": {"scheduler": "constant", "steps": 1},
        "stable": {"scheduler": "constant", "steps": 1},
        "decay": {"scheduler": "constant", "steps": 2},
    }
    run_dir = tmp_path / "accum"
    task = _PhasedLossTask(size=14, batch_size=2)  # 7 batches/epoch; accum_grad=4 -> 2 updates/epoch (4 + 3 flush)
    train_runner(
        model=_fresh_model(),
        task=task,
        loss_fn=_loss_dict(),
        args=_args(run_dir, phases, accum_grad=4),
        run_mode="step",
        max_steps=4,
        accum_grad=4,
        eval_interval=10,
        save_interval=10,
        save_dir=str(run_dir),
        print_freq=100,
    )

    # Epoch 0: batches 0..3 -> step 0 (warmup); batches 4..6 (partial flush) -> step 1 (stable)
    # Epoch 1: batches 0..3 -> step 2 (decay); batches 4..6 (partial flush) -> step 3 (decay)
    expected = (
        [(0, 0, b, "warmup", "smooth_l1") for b in range(4)]
        + [(0, 1, b, "stable", "smooth_l1") for b in range(4, 7)]
        + [(1, 2, b, "decay", "l1") for b in range(4)]
        + [(1, 3, b, "decay", "l1") for b in range(4, 7)]
    )
    actual = [(ctx.epoch, ctx.global_step, ctx.batch_index, ctx.optim_phase.name, key) for ctx, key in task.records]
    assert actual == expected


def test_checkpoint_fork_enters_decay_on_first_child_batch(tmp_path):
    parent_phases = {
        "warmup": {"scheduler": "constant", "steps": 2},
        "stable": {"scheduler": "constant", "steps": 4},
    }
    parent_dir = tmp_path / "parent"
    parent_task = _PhasedLossTask(size=14, batch_size=2)
    train_runner(
        model=_fresh_model(),
        task=parent_task,
        loss_fn=_loss_dict(),
        args=_args(parent_dir, parent_phases),
        run_mode="step",
        max_steps=6,
        eval_interval=10,
        save_interval=3,
        save_dir=str(parent_dir),
        print_freq=100,
    )
    assert all(key == "smooth_l1" for _, key in parent_task.records)

    child_phases = {
        "warmup": {"scheduler": "constant", "steps": 2},
        "stable": {"scheduler": "constant", "steps": 1},
        "decay": {"scheduler": "cosine", "steps": 2, "scheduler_params": {"eta_min": 0.01}},
    }
    child_dir = tmp_path / "child"
    child_task = _PhasedLossTask(size=14, batch_size=2)
    train_runner(
        model=_fresh_model(),
        task=child_task,
        loss_fn=_loss_dict(),
        args=_args(child_dir, child_phases, ckp_file=parent_dir / "epoch0_step3.pt", resume_mode="fork"),
        run_mode="step",
        max_steps=5,
        eval_interval=10,
        save_interval=10,
        save_dir=str(child_dir),
        print_freq=100,
    )
    assert [(ctx.global_step, ctx.optim_phase, key) for ctx, key in child_task.records] == [
        (3, OptimPhaseInfo(index=2, name="decay"), "l1"),
        (4, OptimPhaseInfo(index=2, name="decay"), "l1"),
    ]


def test_standard_mode_passes_none_optim_phase(tmp_path):
    run_dir = tmp_path / "standard"
    task = _PhasedLossTask(size=6, batch_size=2)
    train_runner(
        model=_fresh_model(),
        task=task,
        loss_fn=_loss_dict(),
        args=_args(run_dir, phases=None),
        run_mode="step",
        max_steps=3,
        eval_interval=10,
        save_interval=10,
        save_dir=str(run_dir),
        print_freq=100,
    )
    assert [(ctx.epoch, ctx.global_step, ctx.batch_index, ctx.optim_phase) for ctx, _ in task.records] == [
        (0, 0, 0, None),
        (0, 1, 1, None),
        (0, 2, 2, None),
    ]


def test_direct_running_agent_with_controller_fresh_restored_and_step_mismatch():
    phases = {
        "warmup": {"scheduler": "constant", "steps": 2},
        "decay": {"scheduler": "constant", "steps": 2},
    }
    plan = compile_optim_phase_plan(
        {"optimizer": "adamw", "optimizer_params": {"lr": 0.05}, "phases": phases},
        effective_budget=4,
    )

    # Fresh direct RunningAgent gets accurate optim_phase without train_runner.
    model = _fresh_model()
    groups = ParamGroupLayout.from_model(model)
    controller = OptimPhaseController.from_fresh(plan, groups)
    task = _PhasedLossTask(size=8, batch_size=2)
    agent = RunningAgent(
        model=model,
        task=task,
        loss_fn=_loss_dict(),
        optim_updates=controller,
        config=RunConfig(run_mode=RunMode.STEP, max_steps=4, eval_interval=10, device=torch.device("cpu")),
        device=torch.device("cpu"),
    )
    agent.run()
    assert [(ctx.global_step, ctx.optim_phase.name, key) for ctx, key in task.records] == [
        (0, "warmup", "smooth_l1"),
        (1, "warmup", "smooth_l1"),
        (2, "decay", "l1"),
        (3, "decay", "l1"),
    ]

    # Restored controller at step 2 with matching RunningState starts directly in decay.
    model2 = _fresh_model()
    groups2 = ParamGroupLayout.from_model(model2)
    fresh2 = OptimPhaseController.from_fresh(plan, groups2)
    for _ in range(2):
        fresh2.zero_grad()
        model2(torch.ones(2, 4, dtype=torch.double)).sum().backward()
        fresh2.step()
        fresh2.after_update()
    restored = OptimPhaseController.from_checkpoint(
        plan,
        groups2,
        optimizer_state=copy.deepcopy(fresh2.optimizer.state_dict()),
        phase_state=fresh2.phase_state_dict(),
        global_step=2,
    )

    # Mismatched state.global_step=0 vs controller.completed_steps=2 fails fast.
    with pytest.raises(ValueError, match="completed_steps must match RunningState.global_step"):
        RunningAgent(
            model=model2,
            task=_PhasedLossTask(size=8, batch_size=2),
            loss_fn=_loss_dict(),
            optim_updates=restored,
            state=RunningState(epoch=0, global_step=0, batch_idx_in_epoch=0),
            config=RunConfig(run_mode=RunMode.STEP, max_steps=4, eval_interval=10, device=torch.device("cpu")),
            device=torch.device("cpu"),
        )

    task2 = _PhasedLossTask(size=8, batch_size=2)
    agent2 = RunningAgent(
        model=model2,
        task=task2,
        loss_fn=_loss_dict(),
        optim_updates=restored,
        state=RunningState(epoch=0, global_step=2, batch_idx_in_epoch=2),
        config=RunConfig(run_mode=RunMode.STEP, max_steps=4, eval_interval=10, device=torch.device("cpu")),
        device=torch.device("cpu"),
    )
    agent2.run()
    assert [(ctx.global_step, ctx.optim_phase.name, key) for ctx, key in task2.records] == [
        (2, "decay", "l1"),
        (3, "decay", "l1"),
    ]


def test_non_opt_in_task_avoids_context_allocation_allows_post_init_monkeypatch_and_ignores_var_kwargs():
    class MetaTask(qTaskBase):
        def __init__(self):
            super().__init__()
            ds = _make_dataset(4)
            self.train_loader = DataLoader(ds, batch_size=2, shuffle=False)
            self.val_loader = None
            self.test_loader = None
            self.meta_keys: list[set[str]] = []

        def batch_forward(self, model, batch_data):
            x, _ = batch_data
            return {"pred": model(x).squeeze(-1)}

        def batch_metric(self, out, batch_data):
            _, y = batch_data
            return {"mae": (torch.nn.functional.l1_loss(out["pred"].detach(), y), y.shape[0])}

        def batch_loss(self, out, batch_data, loss_fn, **meta):
            _, y = batch_data
            self.meta_keys.append(set(meta))
            return {"loss": (loss_fn(out["pred"], y), y.shape[0])}

        def post_metrics_to_value(self, result, *, stage):
            return result["mae"]

    model = _fresh_model()
    plan = compile_optim_phase_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 0.05},
            "phases": {"warmup": {"scheduler": "constant", "steps": 2}},
        },
        effective_budget=2,
    )
    controller = OptimPhaseController.from_fresh(plan, ParamGroupLayout.from_model(model))
    task = MetaTask()
    agent = RunningAgent(
        model=model,
        task=task,
        loss_fn=nn.MSELoss(),
        optim_updates=controller,
        config=RunConfig(run_mode=RunMode.STEP, max_steps=2, eval_interval=10, device=torch.device("cpu")),
        device=torch.device("cpu"),
    )
    assert agent._optim_updates is controller

    # Post-init compatible monkeypatch remains effective because only the opt-in boolean is cached.
    patched_calls = 0
    original_loss = task.batch_loss

    def wrapped_loss(out, batch_data, loss_fn, **meta):
        nonlocal patched_calls
        patched_calls += 1
        return original_loss(out, batch_data, loss_fn, **meta)

    task.batch_loss = wrapped_loss

    with patch(
        "qqtools.plugins.qpipeline.runner.agent.TrainBatchContext", side_effect=AssertionError("must not build")
    ):
        agent.run()

    assert patched_calls == 2
    assert task.meta_keys == [set(), set()]


def test_user_type_error_inside_batch_loss_propagates_without_retry():
    class TypeErrorTask(_PhasedLossTask):
        def batch_loss(self, out, batch_data, loss_fn, *, ctx: TrainBatchContext):
            raise TypeError("user batch_loss type error")

    model = _fresh_model()
    agent = RunningAgent(
        model=model,
        task=TypeErrorTask(size=4, batch_size=2),
        loss_fn=_loss_dict(),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        config=RunConfig(run_mode=RunMode.STEP, max_steps=1, eval_interval=10, device=torch.device("cpu")),
        device=torch.device("cpu"),
    )
    with pytest.raises(TypeError, match="user batch_loss type error"):
        agent.run()


def test_same_digest_renamed_phase_resume_uses_requested_plan_name(tmp_path):
    original_phases = {
        "warmup": {"scheduler": "constant", "steps": 2},
        "decay": {"scheduler": "cosine", "steps": 2, "scheduler_params": {"eta_min": 0.01}},
    }
    renamed_phases = {
        "warmup": {"scheduler": "constant", "steps": 2},
        "cooldown": {"scheduler": "cosine", "steps": 2, "scheduler_params": {"eta_min": 0.01}},
    }

    base_dir = tmp_path / "base"
    train_runner(
        model=_fresh_model(),
        task=_PhasedLossTask(size=8, batch_size=2),
        loss_fn=_loss_dict(),
        args=_args(base_dir, original_phases),
        run_mode="step",
        max_steps=4,
        eval_interval=10,
        save_interval=2,
        save_dir=str(base_dir),
        print_freq=100,
    )

    class RenamedTask(_PhasedLossTask):
        LOSS_BY_PHASE = {"warmup": "smooth_l1", "cooldown": "l1"}

    res_dir = tmp_path / "renamed"
    res_task = RenamedTask(size=8, batch_size=2)
    train_runner(
        model=_fresh_model(),
        task=res_task,
        loss_fn=_loss_dict(),
        args=_args(res_dir, renamed_phases, ckp_file=base_dir / "epoch0_step2.pt"),
        run_mode="step",
        max_steps=4,
        eval_interval=10,
        save_interval=10,
        save_dir=str(res_dir),
        print_freq=100,
    )
    assert [(ctx.global_step, ctx.optim_phase, key) for ctx, key in res_task.records] == [
        (2, OptimPhaseInfo(index=1, name="cooldown"), "l1"),
        (3, OptimPhaseInfo(index=1, name="cooldown"), "l1"),
    ]


def test_single_rank_train_runner_inspects_batch_loss_signature_once(tmp_path, monkeypatch):
    import qqtools.plugins.qpipeline.runner.runner_utils.hook_binding as hook_binding

    original_signature = hook_binding.inspect.signature
    batch_loss_calls = 0

    def counted_signature(fn):
        nonlocal batch_loss_calls
        if getattr(fn, "__name__", None) == "batch_loss":
            batch_loss_calls += 1
        return original_signature(fn)

    monkeypatch.setattr(hook_binding.inspect, "signature", counted_signature)
    run_dir = tmp_path / "single"
    train_runner(
        model=_fresh_model(),
        task=_PhasedLossTask(size=6, batch_size=2),
        loss_fn=_loss_dict(),
        args=_args(run_dir, {"warmup": {"scheduler": "constant", "steps": 2}}),
        run_mode="step",
        max_steps=2,
        eval_interval=10,
        save_interval=10,
        save_dir=str(run_dir),
        print_freq=100,
    )
    assert batch_loss_calls == 1
